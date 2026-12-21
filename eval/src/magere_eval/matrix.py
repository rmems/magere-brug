"""Experiment matrix cell expansion, comparison metrics, and progress.

Orchestrates models × quantization methods × datasets without coupling to a
quantization backend. The runner (see ``matrix_runner``) invokes the existing
benchmark harness for each cell.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from benchmarks.datasets import DatasetSpec
from benchmarks.models import QuantizationRegistry, default_quantization_registry
from magere_eval import matrix_config
from magere_eval.matrix_config import (
    ExperimentMatrix,
    MatrixCell,
    MatrixDatasetConfig,
    MatrixError,
    MatrixExclude,
    MatrixFileConfig,
    MatrixModelConfig,
    MatrixModelSpec,
    MatrixSelection,
    load_matrix_config,
    merge_selections,
    selection_from_config,
)

# Preserve the original import paths for callers of the matrix API.
CORINTH_CANAL_FAMILIES = matrix_config.CORINTH_CANAL_FAMILIES
MATRIX_VERSION = matrix_config.MATRIX_VERSION
MatrixSelect = matrix_config.MatrixSelect
slugify = matrix_config.slugify

PROGRESS_VERSION = 2
PROGRESS_FILENAME = "matrix-progress.json"


class CellStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class ComparisonMetrics:
    relative_accuracy_drop: float | None
    compression_ratio: float | None
    throughput_gain: float | None
    vram_savings: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "relative_accuracy_drop": self.relative_accuracy_drop,
            "compression_ratio": self.compression_ratio,
            "throughput_gain": self.throughput_gain,
            "vram_savings": self.vram_savings,
        }


@dataclass(frozen=True)
class CellOutcome:
    cell: MatrixCell
    status: CellStatus
    run_id: str | None
    accuracy: float | None
    perplexity: float | None
    throughput: float | None
    latency_ms: float | None
    vram_gb: float | None
    bits: int | None
    error: str | None = None
    execution_kind: str | None = None
    report_checksums: dict[str, str] | None = None

    @staticmethod
    def failed(cell: MatrixCell, error: str) -> CellOutcome:
        return CellOutcome(
            cell=cell,
            status=CellStatus.FAILED,
            run_id=None,
            accuracy=None,
            perplexity=None,
            throughput=None,
            latency_ms=None,
            vram_gb=None,
            bits=None,
            error=error,
        )

    @staticmethod
    def skipped(cell: MatrixCell) -> CellOutcome:
        return CellOutcome(
            cell=cell,
            status=CellStatus.SKIPPED,
            run_id=None,
            accuracy=None,
            perplexity=None,
            throughput=None,
            latency_ms=None,
            vram_gb=None,
            bits=None,
        )


def expand_matrix(
    config: MatrixFileConfig,
    *,
    config_path: Path | None = None,
    extra_select: MatrixSelection | None = None,
) -> ExperimentMatrix:
    registry = default_quantization_registry()
    default_quants = _validate_quants(config.quantization, registry)
    _require_known_quant(config.baseline_quantization, registry)
    base_path = config_path.parent if config_path is not None else Path(".")
    select = merge_selections(
        selection_from_config(config.select),
        extra_select or MatrixSelection(),
    )
    selected = _apply_selection(
        _cartesian_cells(config, base_path, registry, default_quants),
        select,
        config.exclude,
    )
    _warn_missing_baselines(selected, config.baseline_quantization)
    return ExperimentMatrix(
        name=config.matrix_name,
        seed=config.seed,
        baseline_quantization=config.baseline_quantization,
        cells=selected,
        config_path=config_path,
        select=select,
        exclude=tuple(config.exclude),
    )


def _require_known_quant(name: str, registry: QuantizationRegistry) -> None:
    if name not in set(registry.supported_names()):
        raise MatrixError(f"unknown baseline quantization '{name}'")


def _cartesian_cells(
    config: MatrixFileConfig,
    base_path: Path,
    registry: QuantizationRegistry,
    default_quants: tuple[str, ...],
) -> list[MatrixCell]:
    datasets = tuple(_resolve_dataset(raw, base_path) for raw in config.datasets)
    cells: list[MatrixCell] = []
    for model_cfg in config.models:
        cells.extend(_cells_for_model(model_cfg, datasets, registry, default_quants))
    return cells


def _cells_for_model(
    model_cfg: MatrixModelConfig,
    datasets: tuple[DatasetSpec, ...],
    registry: QuantizationRegistry,
    default_quants: tuple[str, ...],
) -> list[MatrixCell]:
    quants = (
        _validate_quants(model_cfg.quantization, registry)
        if model_cfg.quantization is not None
        else default_quants
    )
    model = MatrixModelSpec(
        name=model_cfg.name,
        family=model_cfg.family,
        backend=model_cfg.backend,
        revision=model_cfg.revision,
        quantization=quants,
    )
    return [
        MatrixCell(model=model, quantization=quant, dataset=dataset)
        for quant in quants
        for dataset in datasets
    ]


def _apply_selection(
    cells: list[MatrixCell],
    select: MatrixSelection,
    exclude: list[MatrixExclude],
) -> tuple[MatrixCell, ...]:
    selected = tuple(cell for cell in cells if _keep_cell(cell, select, exclude))
    if not selected:
        raise MatrixError("matrix selection matched no cells")
    cell_ids = [cell.cell_id for cell in selected]
    if len(cell_ids) != len(set(cell_ids)):
        raise MatrixError("duplicate cell ids in expanded matrix")
    return selected


def _keep_cell(
    cell: MatrixCell, select: MatrixSelection, exclude: list[MatrixExclude]
) -> bool:
    if not select.allows(cell):
        return False
    return not _excluded(cell, exclude)


def load_experiment_matrix(
    path: Path,
    *,
    extra_select: MatrixSelection | None = None,
) -> ExperimentMatrix:
    path = Path(path)
    return expand_matrix(
        load_matrix_config(path),
        config_path=path,
        extra_select=extra_select,
    )


def matrix_execution_fingerprint(
    matrix: ExperimentMatrix, *, seed: int, checksums: Mapping[str, str] | None = None
) -> str:
    """Stable id for the selected cell set, run settings, and local dataset bytes."""
    if checksums is None:
        checksums = local_dataset_checksums(matrix)
    payload = "\n".join(
        (
            matrix.name,
            str(seed),
            matrix.baseline_quantization,
            *sorted(cell.cell_id for cell in matrix.cells),
            *(json.dumps([name, digest]) for name, digest in sorted(checksums.items())),
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _dataset_checksum(matrix: ExperimentMatrix, location: str) -> str:
    base = matrix.config_path.parent if matrix.config_path is not None else Path(".")
    try:
        with (base / location).open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except FileNotFoundError:
        return "missing"


def local_dataset_checksums(matrix: ExperimentMatrix) -> dict[str, str]:
    paths = {
        cell.dataset.config_relative_path or cell.dataset.path: cell.dataset.path
        for cell in matrix.cells if cell.dataset.path
    }
    return {name: _dataset_checksum(matrix, path) for name, path in paths.items()}


def verify_cell_input(
    matrix: ExperimentMatrix, cell: MatrixCell, checksums: Mapping[str, str]
) -> None:
    path = cell.dataset.path
    if not path:
        return
    expected = checksums[cell.dataset.config_relative_path or path]
    if _dataset_checksum(matrix, path) != expected:
        raise MatrixError(f"dataset changed during evaluation: {cell.dataset.name}")


def cell_progress_spec(cell: MatrixCell) -> dict[str, Any]:
    dataset = cell.dataset
    return {
        "model": cell.model.name,
        "family": cell.model.family,
        "backend": cell.model.backend,
        "revision": cell.model.revision,
        "quantization": cell.quantization,
        "dataset": dataset.name,
        "dataset_split": dataset.split,
        "dataset_source": dataset.source,
        "dataset_path": dataset.config_relative_path or dataset.path,
        "dataset_hf_id": dataset.hf_id,
        "dataset_revision": dataset.revision,
        "dataset_hf_subset": dataset.hf_subset,
        "dataset_max_samples": dataset.max_samples,
    }


def validate_cell_progress(cell: MatrixCell, stored: Mapping[str, Any]) -> None:
    spec = stored.get("cell_spec")
    if not isinstance(spec, dict):
        raise MatrixError(
            f"progress for cell {cell.cell_id} is missing cell_spec; rerun with --fresh"
        )
    if spec != cell_progress_spec(cell):
        raise MatrixError(
            f"progress for cell {cell.cell_id} does not match the current matrix cell"
        )


def relative_drop(baseline: float | None, treatment: float | None) -> float | None:
    """(baseline - treatment) / baseline, or None when undefined."""
    if baseline is None or treatment is None or baseline == 0:
        return None
    return (baseline - treatment) / baseline


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def comparison_metrics(
    treatment: CellOutcome,
    baseline: CellOutcome | None,
) -> ComparisonMetrics:
    """Compare a cell against the same model+dataset at the baseline quantization."""
    if baseline is None or baseline.status is not CellStatus.COMPLETED:
        return ComparisonMetrics(None, None, None, None)
    if treatment.status is not CellStatus.COMPLETED or treatment.execution_kind != baseline.execution_kind:
        return ComparisonMetrics(None, None, None, None)
    if treatment.cell.quantization == baseline.cell.quantization:
        return _baseline_metrics(baseline)
    return ComparisonMetrics(
        relative_accuracy_drop=relative_drop(baseline.accuracy, treatment.accuracy),
        compression_ratio=ratio(_as_float(baseline.bits), _as_float(treatment.bits)),
        throughput_gain=ratio(treatment.throughput, baseline.throughput),
        vram_savings=relative_drop(baseline.vram_gb, treatment.vram_gb),
    )


def _baseline_metrics(baseline: CellOutcome) -> ComparisonMetrics:
    return ComparisonMetrics(
        relative_accuracy_drop=0.0 if baseline.accuracy is not None else None,
        compression_ratio=1.0,
        throughput_gain=1.0 if baseline.throughput is not None else None,
        vram_savings=0.0 if baseline.vram_gb is not None else None,
    )


BaselineKey = tuple[str, str, str, str | None, DatasetSpec]


def baseline_key(cell: MatrixCell) -> BaselineKey:
    model = cell.model
    return model.name, model.family, model.backend, model.revision, cell.dataset


def _warn_missing_baselines(cells: tuple[MatrixCell, ...], baseline: str) -> None:
    available = {baseline_key(cell) for cell in cells if cell.quantization == baseline}
    missing = {
        (cell.model.name, cell.dataset.name) for cell in cells if baseline_key(cell) not in available
    }
    for model, dataset in sorted(missing):
        warnings.warn(
            f"{model} has no {baseline} baseline for {dataset}. Comparison metrics will be unavailable.",
            stacklevel=3,
        )


def index_baselines(
    outcomes: Iterable[CellOutcome],
    baseline_quantization: str,
) -> dict[BaselineKey, CellOutcome]:
    indexed: dict[BaselineKey, CellOutcome] = {}
    for outcome in outcomes:
        if outcome.status is not CellStatus.COMPLETED:
            continue
        if outcome.cell.quantization != baseline_quantization:
            continue
        key = baseline_key(outcome.cell)
        indexed[key] = outcome
    return indexed


def family_aggregates(
    rows: list[dict[str, Any]],
    *,
    baseline_quantization: str,
) -> list[dict[str, Any]]:
    groups = _group_completed_rows(rows)
    return [
        _family_summary(family, items, baseline_quantization)
        for family, items in sorted(groups.items())
    ]


def _group_completed_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") != CellStatus.COMPLETED.value:
            continue
        family = str(row.get("family") or "unknown")
        groups.setdefault(family, []).append(row)
    return groups


def _family_summary(
    family: str,
    items: list[dict[str, Any]],
    baseline_quantization: str,
) -> dict[str, Any]:
    kinds = {
        row.get("execution_kind") or ("mock" if row.get("backend") == "mock" else "unknown")
        for row in items
    }
    pooled = items if len(kinds) == 1 else []
    compared = _non_baseline_rows(pooled, baseline_quantization)
    return {
        "family": family,
        "execution_kinds": sorted(kinds),
        "cell_count": len(items),
        "model_count": len({row["model"] for row in items}),
        "mean_accuracy": _column_mean(pooled, "accuracy"),
        "mean_throughput": _column_mean(pooled, "throughput"),
        "mean_vram_gb": _column_mean(pooled, "vram_gb"),
        "mean_relative_accuracy_drop": _column_mean(compared, "relative_accuracy_drop"),
        "mean_compression_ratio": _column_mean(compared, "compression_ratio"),
        "mean_throughput_gain": _column_mean(compared, "throughput_gain"),
        "mean_vram_savings": _column_mean(compared, "vram_savings"),
    }


def _non_baseline_rows(
    items: list[dict[str, Any]], baseline_quantization: str
) -> list[dict[str, Any]]:
    return [row for row in items if row.get("quantization") != baseline_quantization]


def _column_mean(rows: list[dict[str, Any]], key: str) -> float | None:
    return _mean(row.get(key) for row in rows)


def outcome_to_progress(outcome: CellOutcome) -> dict[str, Any]:
    return {
        "cell_id": outcome.cell.cell_id,
        "cell_spec": cell_progress_spec(outcome.cell),
        "status": outcome.status.value,
        "run_id": outcome.run_id,
        "execution_kind": outcome.execution_kind,
        "report_checksums": outcome.report_checksums,
        "accuracy": outcome.accuracy,
        "perplexity": outcome.perplexity,
        "throughput": outcome.throughput,
        "latency_ms": outcome.latency_ms,
        "vram_gb": outcome.vram_gb,
        "bits": outcome.bits,
        "error": outcome.error,
    }


def outcome_from_progress(cell: MatrixCell, stored: dict[str, Any]) -> CellOutcome:
    status = _parse_status(stored.get("status"))
    return CellOutcome(
        cell=cell,
        status=status,
        run_id=_optional_str(stored.get("run_id")),
        execution_kind=_optional_str(stored.get("execution_kind")),
        report_checksums=stored.get("report_checksums"),
        accuracy=_as_float(stored.get("accuracy")),
        perplexity=_as_float(stored.get("perplexity")),
        throughput=_as_float(stored.get("throughput")),
        latency_ms=_as_float(stored.get("latency_ms")),
        vram_gb=_as_float(stored.get("vram_gb")),
        bits=_as_int(stored.get("bits")),
        error=_optional_str(stored.get("error")),
    )


def dataset_payload(spec: DatasetSpec) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": spec.name,
        "split": spec.split,
        "source": spec.source,
    }
    if spec.path is not None:
        payload["path"] = spec.path
    if spec.revision is not None:
        payload["revision"] = spec.revision
    if spec.hf_id is not None:
        payload["hf_id"] = spec.hf_id
    if spec.hf_subset is not None:
        payload["hf_subset"] = spec.hf_subset
    if spec.max_samples is not None:
        payload["max_samples"] = spec.max_samples
    return payload


def _constraint_matches(expected: str | None, actual: str) -> bool:
    return expected is None or expected == actual


def _validate_quants(names: list[str], registry: QuantizationRegistry) -> tuple[str, ...]:
    if not names:
        raise MatrixError("quantization list must not be empty")
    validated: list[str] = []
    known = set(registry.supported_names())
    seen: set[str] = set()
    for name in names:
        if name not in known:
            raise MatrixError(f"unknown quantization '{name}'")
        if name in seen:
            continue
        seen.add(name)
        validated.append(name)
    return tuple(validated)


def _resolve_dataset(entry: MatrixDatasetConfig, base_path: Path) -> DatasetSpec:
    raw = entry.model_dump(exclude_none=True)
    try:
        spec = DatasetSpec.from_dict(raw)
    except KeyError as exc:
        raise MatrixError(f"invalid dataset entry: missing {exc}") from exc
    return spec.for_matrix(base_path)


def _excluded(cell: MatrixCell, rules: list[MatrixExclude]) -> bool:
    return any(_exclude_matches(rule, cell) for rule in rules)


def _exclude_matches(rule: MatrixExclude, cell: MatrixCell) -> bool:
    return all(
        (
            _constraint_matches(rule.model, cell.model.name),
            _constraint_matches(rule.family, cell.model.family),
            _constraint_matches(rule.quantization, cell.quantization),
            _constraint_matches(rule.dataset, cell.dataset.name),
        )
    )


def _parse_status(raw: Any) -> CellStatus:
    try:
        return CellStatus(str(raw))
    except ValueError as exc:
        raise MatrixError(f"invalid cell status {raw!r}") from exc


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        return None
    if isinstance(value, float) and float(numeric) != value:
        return None
    return numeric


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _mean(values: Iterable[Any]) -> float | None:
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)
