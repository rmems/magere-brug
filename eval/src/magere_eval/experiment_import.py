"""Normalize multiblock fidelity and routing results for comparison.

Supports:
- Multiblock residual fidelity ``metrics.json`` (chain.per_block)
- Single-block route-preservation reports (pilot + summary)

The importer preserves reported observations without running inference.
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from magere_eval.report_id import validate_run_id


SCHEMA_MULTIBLOCK_V1 = "magere_eval.multiblock_metrics.v1"
SCHEMA_ROUTE_PRESERVATION_V1 = "magere_eval.route_preservation.v1"

#: Arm name of the unquantized control that every treatment is compared against.
FP_CONTROL_ARM = "fp16_control"

#: Row fields whose values describe the quantized pack an arm was built from.
#: An FP16 control arm is never built from a pack, so these must stay ``None``
#: for it, or downstream consumers read pack provenance as baseline provenance.
PACK_PROVENANCE_FIELDS = ("scale_source", "artifact_version", "sparsity", "pack_basename")


class ExperimentKind(str, Enum):
    MULTIBLOCK = "multiblock"
    ROUTE_PRESERVATION = "route_preservation"


class ExperimentImportError(ValueError):
    """Raised when an experiment artifact cannot be imported."""


@dataclass(frozen=True)
class ImportedExperimentRow:
    """One normalized experiment row (JSON/CSV friendly)."""

    schema: str
    experiment_kind: str
    source_path: str
    model_family: str | None
    arm: str
    block_index: int | None
    route_top1_agreement: float | None
    route_top2_agreement: float | None
    block_output_cosine: float | None
    resid_in_drift: float | None
    expert_load_js: float | None
    scale_source: str | None
    artifact_version: int | None
    sparsity: float | None
    tokens: int | None
    seed: int | None
    label: str | None
    seconds: float | None
    pack_basename: str | None
    status: str | None = None
    accuracy: float | None = None
    perplexity: float | None = None
    throughput: float | None = None
    latency_ms: float | None = None
    vram_gb: float | None = None
    routing_entropy: float | None = None
    spike_density: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_report_row(self) -> dict[str, Any]:
        row = asdict(self)
        extra = row.pop("extra", {}) or {}
        # Flatten a few high-value extras without dumping huge arrays.
        for key in (
            "moe_output_cosine",
            "residual_stream_cosine",
            "block_output_drift_relative_norm",
            "mode",
            "decision",
            "experiment_id",
        ):
            if key in extra:
                row[f"extra_{key}"] = extra[key]
        return row


@dataclass(frozen=True)
class ExperimentImportResult:
    kind: ExperimentKind
    schema: str
    source_path: str
    rows: list[ImportedExperimentRow]
    provenance: dict[str, Any] = field(default_factory=dict)
    decision: dict[str, Any] | None = None

    def _route_metadata(self) -> dict[str, Any]:
        if self.kind is not ExperimentKind.ROUTE_PRESERVATION:
            return {}
        extra = self.rows[0].extra
        return {
            "certification": extra.get("certification"),
            "summary": [
                {"name": name, "status": status}
                for name, status in extra["summary_status"].items()
            ],
        }

    def to_payload(self, *, run_id: str | None = None) -> dict[str, Any]:
        rid = _default_run_id() if run_id is None else validate_run_id(run_id, ExperimentImportError)
        return {
            "run": {
                "run_id": rid,
                "run_name": f"experiment-import-{self.kind.value}",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source_path": self.source_path,
                "schema": self.schema,
                "experiment_kind": self.kind.value,
            },
            **self._route_metadata(),
            "provenance": self.provenance,
            "decision": self.decision,
            "benchmark_linkage": {
                "peira_run_id": rid,
                "report_path": self.source_path,
                "experiment_id": (
                    (self.provenance or {}).get("issue")
                    or (self.provenance or {}).get("experiment_id")
                ),
            },
            "results": [row.to_report_row() for row in self.rows],
        }


def _default_run_id() -> str:
    now = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
    millis = int(now % 1 * 1000)
    return f"{stamp}.{millis:03d}Z-{secrets.token_hex(4)}-experiment-import"


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: a JSON integer too large for a C double (e.g. 10**400).
        return None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: an infinite float has no integer value.
        return None


# Tuple (not a set): membership must not raise TypeError when a JSON
# object or array is supplied under a version key.
_SUPPORTED_SCHEMA_VERSIONS = (1, "1", "v1", "1.0")
_SUPPORTED_REPORT_FORMATS = frozenset({"json", "csv"})

#: Canonical keys that select the import schema version, in precedence order.
#: The pre-rename spelling ``combine_import_schema`` is not a selector (it
#: must not override ``schema_version``) and is probed only so a declared
#: unsupported or null version is rejected instead of silently read as v1.
SCHEMA_VERSION_KEYS = ("peira_import_schema", "schema_version")
_PRERENAME_SCHEMA_VERSION_KEY = "combine_import_schema"


def is_supported_schema_version(version: object) -> bool:
    """JSON booleans are not version numbers, even though True equals 1."""
    return not isinstance(version, bool) and version in _SUPPORTED_SCHEMA_VERSIONS


def declared_schema_version(raw: dict[str, Any]) -> Any:
    """Return the first non-null declared version under ``SCHEMA_VERSION_KEYS``.

    Returns ``1`` only when no canonical version key is present at all
    (unversioned legacy input). A canonical key that is present but ``None``
    yields ``None`` so an explicit null is rejected instead of silently
    treated as v1.

    If the pre-rename key is present and is not a supported version (including
    an explicit ``None``), that value is returned so callers reject it. A
    supported value under the pre-rename key is ignored for selection.
    """
    if _PRERENAME_SCHEMA_VERSION_KEY in raw:
        prerename = raw[_PRERENAME_SCHEMA_VERSION_KEY]
        if not is_supported_schema_version(prerename):
            return prerename
    return next(
        (raw[key] for key in SCHEMA_VERSION_KEYS if raw.get(key) is not None),
        None if any(key in raw for key in SCHEMA_VERSION_KEYS) else 1,
    )


def _require_schema_version(raw: dict[str, Any]) -> None:
    """Accept missing version as v1; reject unknown or null declared versions."""
    ver = declared_schema_version(raw)
    if not is_supported_schema_version(ver):
        raise ExperimentImportError(f"unsupported peira_import_schema version: {ver!r}")


def detect_experiment_kind(raw: dict[str, Any]) -> ExperimentKind:
    _require_schema_version(raw)
    if isinstance(raw.get("chain"), dict) and isinstance(
        (raw.get("chain") or {}).get("per_block"), list
    ):
        return ExperimentKind.MULTIBLOCK
    if isinstance(raw.get("pilot"), dict) and isinstance(raw.get("summary"), list):
        return ExperimentKind.ROUTE_PRESERVATION
    raise ExperimentImportError(
        "unknown quantization experiment shape: expected multiblock "
        "(chain.per_block) or route-preservation (pilot + summary)"
    )


def load_experiment_json(path: Path) -> dict[str, Any]:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ExperimentImportError(f"cannot read experiment file: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentImportError(f"invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ExperimentImportError("experiment root must be a JSON object")
    return raw


def _summary_map(summary: list[Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in summary:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not name:
            continue
        observed = _as_float(item.get("observed"))
        if observed is not None:
            out[str(name)] = observed
    return out


def _scale_source_from_pack(pack: dict[str, Any] | None) -> str | None:
    if not pack:
        return None
    sources = pack.get("scale_sources")
    if not isinstance(sources, dict):
        return None
    labels = {s for s in sources.values() if isinstance(s, str) and s}
    if len(labels) > 1:
        return "mixed"
    return next(iter(labels), None)


def _artifact_version_from_pack(pack: dict[str, Any] | None) -> int | None:
    if not pack:
        return None
    versions = pack.get("container_versions")
    if isinstance(versions, list) and versions:
        return _as_int(versions[0])
    meta = pack.get("pack_metadata")
    if isinstance(meta, dict):
        return _as_int(meta.get("artifact_version"))
    return None


def _sparsity_values(scales: dict[str, Any]) -> list[float]:
    vals: list[float] = []
    for entry in scales.values():
        if not isinstance(entry, dict):
            continue
        s = _as_float(entry.get("sparsity"))
        if s is not None:
            vals.append(s)
    return vals


def _mean_sparsity(pack: dict[str, Any] | None) -> float | None:
    if not pack:
        return None
    scales = pack.get("ternary_scales")
    if not isinstance(scales, dict) or not scales:
        return None
    vals = _sparsity_values(scales)
    return sum(vals) / len(vals) if vals else None


def _pack_for_block(chain: dict[str, Any], block: int) -> dict[str, Any] | None:
    packs = chain.get("pack_provenance")
    if not isinstance(packs, list):
        return None
    for pack in packs:
        if isinstance(pack, dict) and pack.get("block") == block:
            return pack
    return None


def _top2_agreement(metrics: dict[str, Any], top_k: int | None) -> float | None:
    value = metrics.get("router_top2_set_agreement")
    if value is None and top_k == 2:
        value = metrics.get("router_topk_set_agreement")
    return _as_float(value)


@dataclass(frozen=True)
class _PackFields:
    scale_source: str | None
    artifact_version: int | None
    sparsity: float | None
    pack_name: str | None


@dataclass(frozen=True)
class _ImportCtx:
    source_path: str
    model_family: str | None
    tokens: int | None
    seed: int | None
    decision: dict[str, Any] | None
    provenance: dict[str, Any]
    top_k: int | None


def _pack_fields(pack: dict[str, Any] | None) -> _PackFields:
    name = pack.get("pack") if isinstance(pack, dict) else None
    return _PackFields(
        scale_source=_scale_source_from_pack(pack),
        artifact_version=_artifact_version_from_pack(pack),
        sparsity=_mean_sparsity(pack),
        pack_name=str(name) if name else None,
    )


def is_fp_control(arm: Any, label: Any = None) -> bool:
    """Return whether an arm/label pair identifies the unquantized FP16 control."""
    return arm == FP_CONTROL_ARM or label == FP_CONTROL_ARM


def _row_from_arm_metrics(
    ctx: _ImportCtx,
    pack: _PackFields,
    arm: str,
    block: int | None,
    metrics: dict[str, Any],
) -> ImportedExperimentRow:
    label = metrics.get("label")
    status = metrics.get("status")
    if status not in (None, "ok"):
        metrics = {}
    arm_pack = (
        _PackFields(None, None, None, None)
        if is_fp_control(arm, label)
        else pack
    )
    return ImportedExperimentRow(
        schema=SCHEMA_MULTIBLOCK_V1,
        experiment_kind=ExperimentKind.MULTIBLOCK.value,
        source_path=ctx.source_path,
        model_family=ctx.model_family,
        arm=arm,
        status=status,
        block_index=block,
        route_top1_agreement=_as_float(metrics.get("router_top1_agreement")),
        route_top2_agreement=_top2_agreement(metrics, ctx.top_k),
        block_output_cosine=_as_float(metrics.get("block_output_cosine")),
        resid_in_drift=_as_float(metrics.get("residual_drift_relative_norm")),
        expert_load_js=_as_float(metrics.get("expert_load_js_bits")),
        scale_source=arm_pack.scale_source,
        artifact_version=arm_pack.artifact_version,
        sparsity=arm_pack.sparsity,
        tokens=ctx.tokens,
        seed=ctx.seed,
        label=str(label) if label is not None else arm,
        seconds=_as_float(metrics.get("seconds")),
        pack_basename=arm_pack.pack_name,
        extra={
            "moe_output_cosine": _as_float(metrics.get("moe_output_cosine")),
            "residual_stream_cosine": _as_float(metrics.get("residual_stream_cosine")),
            "block_output_drift_relative_norm": _as_float(
                metrics.get("block_output_drift_relative_norm")
            ),
            "decision": (ctx.decision or {}).get("decision") if ctx.decision else None,
            "experiment_id": ctx.provenance.get("issue") or ctx.provenance.get("experiment_id"),
        },
    )


def _rows_for_block_entry(
    entry: dict[str, Any],
    *,
    chain: dict[str, Any],
    ctx: _ImportCtx,
    arms: tuple[str, ...],
) -> list[ImportedExperimentRow]:
    block = _as_int(entry.get("block"))
    pack = _pack_for_block(chain, block) if block is not None else None
    fields = _pack_fields(pack)
    rows: list[ImportedExperimentRow] = []
    for arm in arms:
        metrics = entry.get(arm)
        if isinstance(metrics, dict):
            rows.append(_row_from_arm_metrics(ctx, fields, arm, block, metrics))
    return rows


def _require_multiblock_chain(raw: dict[str, Any]) -> dict[str, Any]:
    chain = raw.get("chain")
    if not isinstance(chain, dict):
        raise ExperimentImportError("multiblock metrics missing chain object")
    per_block = chain.get("per_block")
    if not isinstance(per_block, list) or not per_block:
        raise ExperimentImportError("multiblock metrics missing chain.per_block")
    return chain


def import_multiblock_metrics(
    raw: dict[str, Any],
    *,
    source_path: str,
    arms: tuple[str, ...] = ("expert_only", "fp16_control"),
) -> ExperimentImportResult:
    chain = _require_multiblock_chain(raw)
    provenance = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}
    decision = raw.get("decision") if isinstance(raw.get("decision"), dict) else None
    ctx = _ImportCtx(
        source_path=source_path,
        model_family=raw.get("model_family"),
        tokens=_as_int(chain.get("tokens")),
        seed=_as_int(chain.get("token_seed")),
        decision=decision,
        provenance=provenance,
        top_k=_as_int(chain.get("top_k")),
    )
    rows: list[ImportedExperimentRow] = []
    for entry in chain["per_block"]:
        if isinstance(entry, dict):
            rows.extend(_rows_for_block_entry(entry, chain=chain, ctx=ctx, arms=arms))
    if not rows:
        raise ExperimentImportError(
            f"no rows imported from multiblock metrics (arms={list(arms)})"
        )
    return ExperimentImportResult(
        kind=ExperimentKind.MULTIBLOCK,
        schema=SCHEMA_MULTIBLOCK_V1,
        source_path=source_path,
        rows=rows,
        provenance=dict(provenance),
        decision=decision,
    )


def _summary_status_map(summary: list[Any]) -> dict[str, Any]:
    return {
        str(item.get("name")): item.get("status")
        for item in summary
        if isinstance(item, dict) and item.get("name")
    }


def _pilot_pack_version(pilot: dict[str, Any]) -> int | None:
    pack_meta = pilot.get("pack_metadata")
    if not isinstance(pack_meta, dict):
        return None
    return _as_int(pack_meta.get("artifact_version"))


def _route_row(
    raw: dict[str, Any],
    pilot: dict[str, Any],
    summary: list[Any],
    source_path: str,
) -> ImportedExperimentRow:
    observed = _summary_map(summary)
    mode = str(pilot.get("mode") or "unknown")
    pack = {} if is_fp_control(mode, pilot.get("label")) else pilot
    pack_basename = pack.get("pack_basename")
    return ImportedExperimentRow(
        schema=SCHEMA_ROUTE_PRESERVATION_V1,
        experiment_kind=ExperimentKind.ROUTE_PRESERVATION.value,
        source_path=source_path,
        model_family=raw.get("model_family"),
        arm=mode,
        block_index=_as_int(pilot.get("block")),
        route_top1_agreement=observed.get("router_top1_agreement"),
        route_top2_agreement=observed.get("router_top2_set_agreement"),
        block_output_cosine=observed.get("block_output_cosine"),
        resid_in_drift=observed.get("residual_stream_drift"),
        expert_load_js=observed.get("expert_load_js_divergence"),
        scale_source=pack.get("scale_source"),
        artifact_version=_pilot_pack_version(pack),
        sparsity=None,
        tokens=_as_int(pilot.get("tokens")),
        seed=_as_int(pilot.get("seed")),
        label=mode,
        seconds=None,
        pack_basename=str(pack_basename) if pack_basename is not None else None,
        extra={
            "mode": mode,
            "produced_by": raw.get("produced_by"),
            "certification": raw.get("certification"),
            "summary_status": _summary_status_map(summary),
        },
    )


def import_route_preservation(
    raw: dict[str, Any],
    *,
    source_path: str,
) -> ExperimentImportResult:
    pilot = raw.get("pilot")
    summary = raw.get("summary")
    if not isinstance(pilot, dict) or not isinstance(summary, list):
        raise ExperimentImportError("route-preservation report missing pilot/summary")
    row = _route_row(raw, pilot, summary, source_path)
    provenance = {
        "produced_by": raw.get("produced_by"),
        "model_family": raw.get("model_family"),
        "experiment_id": f"route-preservation-block{pilot.get('block')}-{row.arm}",
    }
    return ExperimentImportResult(
        kind=ExperimentKind.ROUTE_PRESERVATION,
        schema=SCHEMA_ROUTE_PRESERVATION_V1,
        source_path=source_path,
        rows=[row],
        provenance=provenance,
        decision=None,
    )


def import_experiment(
    path: Path,
    *,
    arms: tuple[str, ...] = ("expert_only", "fp16_control"),
) -> ExperimentImportResult:
    """Load a quantization experiment JSON and normalize it to report rows."""
    path = Path(path)
    raw = load_experiment_json(path)
    kind = detect_experiment_kind(raw)
    source = str(path)
    if kind is ExperimentKind.MULTIBLOCK:
        return import_multiblock_metrics(raw, source_path=source, arms=arms)
    return import_route_preservation(raw, source_path=source)


def _validate_formats(formats: list[str]) -> None:
    unknown = [f for f in formats if f not in _SUPPORTED_REPORT_FORMATS]
    if unknown:
        raise ExperimentImportError(
            f"unsupported report formats: {unknown}; "
            f"allowed={sorted(_SUPPORTED_REPORT_FORMATS)}"
        )


def _write_json_report(output_dir: Path, rid: str, payload: dict[str, Any]) -> Path:
    from benchmarks.reporting import write_json

    jpath = output_dir / "json" / f"{rid}.experiment-import.json"
    write_json(jpath, payload)
    return jpath


def _write_csv_report(output_dir: Path, rid: str, rows: list[dict[str, Any]]) -> Path:
    from benchmarks.reporting import write_csv

    if not rows:
        raise ExperimentImportError("no result rows to write")
    cpath = output_dir / "csv" / f"{rid}.experiment-import.csv"
    write_csv(cpath, rows)
    return cpath


def write_import_reports(
    result: ExperimentImportResult,
    output_dir: Path,
    *,
    formats: list[str] | None = None,
    run_id: str | None = None,
) -> dict[str, Path]:
    """Write JSON/CSV reports under output_dir; return written paths."""
    if formats is None:
        formats = ["json", "csv"]
    _validate_formats(formats)
    payload = result.to_payload(run_id=run_id)
    rid = payload["run"]["run_id"]
    output_dir = Path(output_dir)
    written: dict[str, Path] = {}
    if "json" in formats:
        written["json"] = _write_json_report(output_dir, rid, payload)
    if "csv" in formats:
        written["csv"] = _write_csv_report(output_dir, rid, payload["results"])
    if not written:
        raise ExperimentImportError("no report formats selected")
    return written


__all__ = [
    "FP_CONTROL_ARM",
    "PACK_PROVENANCE_FIELDS",
    "SCHEMA_MULTIBLOCK_V1",
    "SCHEMA_ROUTE_PRESERVATION_V1",
    "SCHEMA_VERSION_KEYS",
    "ExperimentKind",
    "ExperimentImportError",
    "ImportedExperimentRow",
    "ExperimentImportResult",
    "declared_schema_version",
    "detect_experiment_kind",
    "load_experiment_json",
    "import_multiblock_metrics",
    "import_route_preservation",
    "import_experiment",
    "is_fp_control",
    "write_import_reports",
]
