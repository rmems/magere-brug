"""Load available routing and SNN telemetry from a run directory or file."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Never

from benchmarks.corinth_canal_csv import (
    LATENT_CSV_HEADER,
    LatentTelemetrySeries,
    TickTelemetrySeries,
    parse_latent_telemetry_csv,
    parse_tick_telemetry,
)
from benchmarks.corinth_canal_values import (
    _as_float,
    _as_int,
    _as_str,
    _first_str,
)

TELEMETRY_ARTIFACT_VERSION = "magere-brug.telemetry.v1"

__all__ = (
    "LATENT_CSV_HEADER",
    "LatentTelemetrySeries",
    "TickTelemetrySeries",
    "parse_latent_telemetry_csv",
    "parse_tick_telemetry",
    "CorinthCanalRun",
    "try_load_corinth_canal",
    "load_corinth_canal",
    "load_run_directory",
    "load_json_artifact",
    "classify_json_artifact",
    "parse_summary",
    "parse_run_manifest",
    "TELEMETRY_ARTIFACT_VERSION",
)

CANONICAL_LATENT_CSV = "latent_telemetry.csv"
CANONICAL_SUMMARY = "summary.json"
CANONICAL_MANIFEST = "run_manifest.json"
CANONICAL_TICKS = "tick_telemetry.txt"

ArtifactKind = Literal["summary", "manifest", "legacy"]


@dataclass(frozen=True)
class CorinthCanalRun:
    """Observed routing and spike telemetry for an evaluation run."""

    experiment_id: str
    artifact_version: str = TELEMETRY_ARTIFACT_VERSION
    routing_entropy: float | None = None
    spike_density: float | None = None
    event_rate: float | None = None
    latent_stability: float | None = None
    dv_dt_reductions: float | None = None
    firing_rate: float | None = None
    membrane_dv_dt: float | None = None
    model_family: str | None = None
    model_slug: str | None = None
    projection_mode: str | None = None
    ticks_completed: int | None = None
    latent_rows: int | None = None
    raw_path: str | None = None
    summary: dict[str, Any] | None = None
    run_manifest: dict[str, Any] | None = None
    skipped: tuple[str, ...] = ()
    telemetry_source: str | None = None


_LOAD_ERRORS = (OSError, csv.Error, ValueError)


def try_load_corinth_canal(path: Path) -> CorinthCanalRun | None:
    """Load a run directory or file; return None when absent or unreadable."""

    if not path.exists():
        return None
    try:
        return load_corinth_canal(path)
    except _LOAD_ERRORS:
        return None


def load_corinth_canal(path: Path) -> CorinthCanalRun:
    """Load a corinth-canal artifact path (run directory, CSV, or JSON)."""

    resolved = path.expanduser().resolve()

    if resolved.is_dir():
        return load_run_directory(resolved)
    if _is_run_member(resolved):
        return load_run_directory(resolved.parent)
    suffix = resolved.suffix.lower()
    if suffix == ".csv":
        return _run_from_series(
            parse_latent_telemetry_csv(resolved), resolved.stem, str(resolved)
        )
    if suffix == ".json":
        return load_json_artifact(resolved)
    raise ValueError(f"unsupported corinth-canal artifact: {resolved}")


def load_run_directory(path: Path) -> CorinthCanalRun:
    """Load canonical filenames from a corinth-canal run directory."""

    skipped: list[str] = []
    csv_path = path / CANONICAL_LATENT_CSV
    summary_path = path / CANONICAL_SUMMARY
    manifest_path = path / CANONICAL_MANIFEST
    tick_path = path / CANONICAL_TICKS

    series = _optional_parse(csv_path, parse_latent_telemetry_csv, skipped)
    summary = _optional_json(summary_path, skipped)
    manifest = _optional_json(manifest_path, skipped)
    ticks = _optional_parse(tick_path, parse_tick_telemetry, skipped)

    return _merge_run(
        _MergeInputs(
            series=series,
            summary=summary,
            manifest=manifest,
            ticks=ticks,
            experiment_id_fallback=path.name,
            raw_path=str(path),
            skipped=tuple(skipped),
        )
    )


def load_json_artifact(path: Path) -> CorinthCanalRun:
    raw = _read_json_object(path)
    kind = classify_json_artifact(raw)
    if kind == "summary":
        return _run_from_summary(raw, raw_path=str(path))
    if kind == "manifest":
        return _run_from_manifest(raw, raw_path=str(path))
    if kind == "legacy":
        return _run_from_legacy(raw, raw_path=str(path))
    unreachable: Never = kind
    raise TypeError(f"unhandled corinth-canal JSON kind: {unreachable}")


def classify_json_artifact(raw: dict[str, Any]) -> ArtifactKind:
    if "metrics" in raw and "latent_telemetry_path" in raw:
        return "summary"
    if "generated_files" in raw and "run_id" in raw:
        return "manifest"
    return "legacy"


def parse_summary(path: Path) -> dict[str, Any]:
    return _read_json_object(path)


def parse_run_manifest(path: Path) -> dict[str, Any]:
    return _read_json_object(path)


# ---------------------------------------------------------------------------
# Internal assembly
# ---------------------------------------------------------------------------

def _is_run_member(path: Path) -> bool:
    if path.name == CANONICAL_LATENT_CSV:
        siblings = (CANONICAL_SUMMARY, CANONICAL_MANIFEST)
    elif path.name in (CANONICAL_SUMMARY, CANONICAL_MANIFEST):
        siblings = (CANONICAL_LATENT_CSV, CANONICAL_SUMMARY)
    else:
        return False
    return any((path.parent / name).is_file() for name in siblings)


@dataclass(frozen=True)
class _MergeInputs:
    series: LatentTelemetrySeries | None = None
    summary: dict[str, Any] | None = None
    manifest: dict[str, Any] | None = None
    ticks: TickTelemetrySeries | None = None
    experiment_id_fallback: str = ""
    raw_path: str = ""
    skipped: tuple[str, ...] = ()


def _optional_json(path: Path, skipped: list[str]) -> dict[str, Any] | None:
    if not path.exists():
        skipped.append(path.name)
        return None
    try:
        return _read_json_object(path)
    except _LOAD_ERRORS:
        skipped.append(path.name)
        return None


def _optional_parse(path: Path, parser: Any, skipped: list[str]) -> Any:
    if not path.exists():
        skipped.append(path.name)
        return None
    try:
        return parser(path)
    except _LOAD_ERRORS:
        skipped.append(path.name)
        return None


def _run_from_series(
    series: LatentTelemetrySeries, experiment_id: str, raw_path: str
) -> CorinthCanalRun:
    return _merge_run(
        _MergeInputs(series=series, experiment_id_fallback=experiment_id, raw_path=raw_path)
    )


def _run_from_summary(raw: dict[str, Any], *, raw_path: str) -> CorinthCanalRun:
    return _merge_run(
        _MergeInputs(
            summary=raw,
            experiment_id_fallback=str(raw.get("run_id") or Path(raw_path).stem),
            raw_path=raw_path,
        )
    )


def _run_from_manifest(raw: dict[str, Any], *, raw_path: str) -> CorinthCanalRun:
    return _merge_run(
        _MergeInputs(
            manifest=raw,
            experiment_id_fallback=str(raw.get("run_id") or Path(raw_path).stem),
            raw_path=raw_path,
        )
    )


def _run_from_legacy(raw: dict[str, Any], *, raw_path: str) -> CorinthCanalRun:
    return CorinthCanalRun(
        experiment_id=str(raw.get("experiment_id") or raw.get("run_id") or ""),
        telemetry_source=_as_str(raw.get("telemetry_source")),
        artifact_version=str(raw.get("artifact_version") or TELEMETRY_ARTIFACT_VERSION),
        routing_entropy=_as_float(raw.get("routing_entropy")),
        spike_density=_as_float(raw.get("spike_density")),
        event_rate=_as_float(raw.get("event_rate")),
        latent_stability=_as_float(raw.get("latent_stability")),
        dv_dt_reductions=_as_float(raw.get("dv_dt_reductions")),
        firing_rate=_as_float(raw.get("firing_rate")),
        membrane_dv_dt=_as_float(raw.get("membrane_dv_dt")),
        model_family=_as_str(raw.get("model_family")),
        model_slug=_as_str(raw.get("model_slug")),
        ticks_completed=_as_int(raw.get("ticks_completed")),
        latent_rows=_as_int(raw.get("latent_rows")),
        raw_path=str(raw.get("raw_path") or raw_path),
        skipped=(),
    )


def _overlay_from_series(series: LatentTelemetrySeries | None) -> LatentTelemetrySeries:
    if series is not None:
        return series
    return LatentTelemetrySeries(row_count=0)


def _run_identity(
    summary: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
    fallback: str,
) -> tuple[str, str | None, str | None, str | None]:
    summary = summary or {}
    manifest = manifest or {}
    if summary.get("run_id") and manifest.get("run_id") and summary["run_id"] != manifest["run_id"]:
        raise ValueError("summary and run manifest have different run IDs")
    experiment_id = _first_str(summary.get("run_id"), manifest.get("run_id")) or fallback
    return (
        experiment_id,
        _first_str(summary.get("model_family"), manifest.get("model_family")),
        _first_str(summary.get("model_slug"), manifest.get("model_slug")),
        _first_str(summary.get("projection_mode"), manifest.get("projection_mode")),
    )


def _run_counts(
    summary: dict[str, Any] | None,
    series: LatentTelemetrySeries | None,
    ticks: TickTelemetrySeries | None,
) -> tuple[int | None, int | None]:
    metrics = _summary_metrics(summary)
    ticks_completed = _as_int(metrics.get("ticks_completed"))
    if ticks_completed is None and ticks is not None:
        ticks_completed = ticks.tick_count
    latent_rows = _as_int(metrics.get("latent_rows"))
    if latent_rows is None and series is not None:
        latent_rows = series.row_count
    return ticks_completed, latent_rows


def _merge_run(parts: _MergeInputs) -> CorinthCanalRun:
    overlay = _overlay_from_series(parts.series)
    experiment_id, family, slug, projection = _run_identity(
        parts.summary, parts.manifest, parts.experiment_id_fallback
    )
    ticks_completed, latent_rows = _run_counts(parts.summary, parts.series, parts.ticks)
    return CorinthCanalRun(
        experiment_id=experiment_id,
        telemetry_source=_first_str(
            (parts.summary or {}).get("telemetry_source"), (parts.manifest or {}).get("telemetry_source")
        ),
        artifact_version=TELEMETRY_ARTIFACT_VERSION,
        routing_entropy=overlay.routing_entropy_mean,
        spike_density=None,
        event_rate=None,
        firing_rate=overlay.firing_rate_mean,
        membrane_dv_dt=overlay.membrane_dv_dt_mean,
        model_family=family,
        model_slug=slug,
        projection_mode=projection,
        ticks_completed=ticks_completed,
        latent_rows=latent_rows,
        raw_path=parts.raw_path,
        summary=parts.summary,
        run_manifest=parts.manifest,
        skipped=parts.skipped,
    )


def _summary_metrics(summary: dict[str, Any] | None) -> dict[str, Any]:
    if not summary:
        return {}
    metrics = summary.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _read_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"expected JSON object in {path}")
    return raw
