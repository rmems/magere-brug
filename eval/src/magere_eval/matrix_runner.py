"""Cross-model experiment matrix runner (RM-105)."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, assert_never

from benchmarks.datasets import DatasetSpec, LoadedDataset
from benchmarks.jsonio import ensure_dir, write_json
from benchmarks.runner import run_benchmarks_from_config
from magere_eval import matrix_reports
from magere_eval.report_id import validate_run_id
from magere_eval.matrix import (
    PROGRESS_FILENAME,
    PROGRESS_VERSION,
    CellOutcome,
    CellStatus,
    ComparisonMetrics,
    ExperimentMatrix,
    MatrixCell,
    MatrixError,
    baseline_key,
    comparison_metrics,
    dataset_payload,
    family_aggregates,
    index_baselines,
    local_dataset_checksums,
    matrix_execution_fingerprint,
    outcome_from_progress,
    outcome_to_progress,
    validate_cell_progress,
    verify_cell_input,
)
from magere_eval.matrix_reports import (
    MatrixReport,
    validate_formats,
    write_matrix_reports,
)

SUPPORTED_REPORT_FORMATS = matrix_reports.SUPPORTED_REPORT_FORMATS


class CellExecutor(Protocol):
    def run_cell(
        self,
        cell: MatrixCell,
        *,
        output_dir: Path,
        formats: list[str],
        seed: int,
    ) -> CellOutcome:
        ...


def _report_digest(folder: Path, fmt: str, run_id: str) -> str:
    path = folder / fmt / f"{run_id}.{fmt}"
    if not path.is_file(follow_symlinks=False):
        raise OSError(f"missing or invalid cell report {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class BenchmarkCellExecutor:
    """Invoke the existing benchmark runner for one matrix cell."""

    def __init__(self, config_base_path: Path) -> None:
        self._base = Path(config_base_path)
        self._snapshots: dict[DatasetSpec, LoadedDataset] = {}

    def clear_snapshots(self) -> None:
        self._snapshots.clear()

    def run_cell(
        self,
        cell: MatrixCell,
        *,
        output_dir: Path,
        formats: list[str],
        seed: int,
    ) -> CellOutcome:
        config = {
            "run_name": cell.cell_id,
            "seed": seed,
            "model": {
                "backend": cell.model.backend,
                "name": cell.model.name,
                "revision": cell.model.revision,
            },
            "quantization": [cell.quantization],
            "datasets": [dataset_payload(cell.dataset)],
        }
        metadata, results = run_benchmarks_from_config(
            config,
            output_dir,
            formats,
            seed,
            config_base_path=self._base,
            dataset_snapshots=self._snapshots,
        )
        if not results:
            return CellOutcome.failed(cell, "benchmark runner produced no results")
        result = results[0]
        metrics = result.metrics
        return CellOutcome(
            cell=cell,
            status=CellStatus.COMPLETED,
            run_id=metadata.run_id,
            report_checksums={fmt: _report_digest(output_dir, fmt, metadata.run_id) for fmt in formats},
            execution_kind=result.execution_kind,
            accuracy=metrics.accuracy,
            perplexity=metrics.perplexity,
            throughput=metrics.throughput,
            latency_ms=metrics.latency_ms,
            vram_gb=metrics.vram_gb,
            bits=result.quantization.bits,
        )


@dataclass(frozen=True)
class MatrixRunOptions:
    formats: list[str] | None = None
    resume: bool = True
    fail_fast: bool = False
    run_id: str | None = None
    seed: int | None = None


class MatrixRunner:
    """Iterate a model × quant × dataset matrix and aggregate comparison reports."""

    def __init__(
        self,
        matrix: ExperimentMatrix,
        output_dir: Path,
        *,
        executor: CellExecutor | None = None,
        options: MatrixRunOptions | None = None,
    ) -> None:
        settings = options or MatrixRunOptions()
        self.matrix = matrix
        self.output_dir = Path(output_dir)
        self.formats = validate_formats(settings.formats or ["json", "csv", "markdown"])
        self.resume = settings.resume
        self.fail_fast = settings.fail_fast
        self.run_id = (
            default_matrix_run_id() if settings.run_id is None
            else validate_run_id(settings.run_id, MatrixError)
        )
        self.seed = matrix.seed if settings.seed is None else settings.seed
        base = matrix.config_path.parent if matrix.config_path is not None else Path(".")
        self.executor = executor or BenchmarkCellExecutor(base)

    @property
    def progress_path(self) -> Path:
        return self.output_dir / PROGRESS_FILENAME

    def run(self) -> MatrixReport:
        try:
            return self._run()
        finally:
            if isinstance(self.executor, BenchmarkCellExecutor):
                self.executor.clear_snapshots()

    def _run(self) -> MatrixReport:
        checksums = local_dataset_checksums(self.matrix)
        fingerprint = matrix_execution_fingerprint(self.matrix, seed=self.seed, checksums=checksums)
        ensure_dir(self.output_dir)
        progress = self._load_progress(fingerprint) if self.resume else {"cells": {}}
        stored_cells = progress.get("cells")
        if not isinstance(stored_cells, dict):
            stored_cells = {}

        outcomes: list[CellOutcome] = []
        for cell in self.matrix.cells:
            verify_cell_input(self.matrix, cell, checksums)
            outcome = self._run_or_resume(cell, stored_cells, fingerprint)
            verify_cell_input(self.matrix, cell, checksums)
            outcomes.append(outcome)
            stored_cells[cell.cell_id] = outcome_to_progress(outcome)
            self._write_progress(stored_cells, fingerprint)
            if outcome.status is CellStatus.FAILED and self.fail_fast:
                break

        if self.fail_fast and len(outcomes) < len(self.matrix.cells):
            self._append_fail_fast_skipped(outcomes, stored_cells, checksums)
            self._write_progress(stored_cells, fingerprint)

        report = build_matrix_report(
            self.matrix,
            outcomes,
            run_id=self.run_id,
        )
        write_matrix_reports(report, self.output_dir, self.formats)
        return report

    def _can_reuse(self, outcome: CellOutcome) -> bool:
        if not outcome.cell.dataset.has_local_input:
            return False
        if not isinstance(self.executor, BenchmarkCellExecutor):
            return True
        if not outcome.run_id:
            return False
        run_id = validate_run_id(outcome.run_id, MatrixError)
        folder = self.output_dir / "cells" / outcome.cell.cell_id
        checksums = outcome.report_checksums
        if not isinstance(checksums, dict):
            return False
        try:
            return all(_report_digest(folder, fmt, run_id) == checksums.get(fmt) for fmt in self._cell_formats())
        except OSError:
            return False

    def _cell_formats(self) -> list[str]:
        return [fmt for fmt in self.formats if fmt != "markdown"] or ["json"]

    def _run_or_resume(
        self,
        cell: MatrixCell,
        stored_cells: dict[str, Any],
        fingerprint: str,
    ) -> CellOutcome:
        stored = stored_cells.get(cell.cell_id)
        previous = _stored_status(stored)
        if not _should_execute(previous, resume=self.resume):
            if stored is None:
                raise MatrixError(f"missing stored progress for cell {cell.cell_id}")
            validate_cell_progress(cell, stored)
            outcome = outcome_from_progress(cell, stored)
            if self._can_reuse(outcome):
                return outcome

        stored_cells[cell.cell_id] = outcome_to_progress(
            CellOutcome(
                cell=cell,
                status=CellStatus.RUNNING,
                run_id=None,
                accuracy=None,
                perplexity=None,
                throughput=None,
                latency_ms=None,
                vram_gb=None,
                bits=None,
            )
        )
        self._write_progress(stored_cells, fingerprint)

        cell_dir = self.output_dir / "cells" / cell.cell_id
        # Individual cell reports stay JSON/CSV; markdown is matrix-level only.
        cell_formats = self._cell_formats()
        try:
            return self.executor.run_cell(
                cell,
                output_dir=cell_dir,
                formats=cell_formats,
                seed=self.seed,
            )
        except Exception as exc:
            return CellOutcome.failed(cell, str(exc))

    def _load_progress(self, fingerprint: str) -> dict[str, Any]:
        path = self.progress_path
        if not path.exists():
            return {"cells": {}}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MatrixError(f"cannot read progress file {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise MatrixError(f"progress file root must be an object: {path}")
        cells = payload.get("cells")
        if cells is None:
            return {"cells": {}}
        if not isinstance(cells, dict):
            raise MatrixError(f"progress file cells must be an object: {path}")
        _validate_progress_header(payload, self.matrix, seed=self.seed, fingerprint=fingerprint)
        return {"cells": cells}

    def _write_progress(self, cells: dict[str, Any], fingerprint: str) -> None:
        payload = {
            "version": PROGRESS_VERSION,
            "matrix_name": self.matrix.name,
            "matrix_run_id": self.run_id,
            "matrix_fingerprint": fingerprint,
            "effective_seed": self.seed,
            "baseline_quantization": self.matrix.baseline_quantization,
            "cells": cells,
        }
        write_json(self.progress_path, payload)

    def _append_fail_fast_skipped(
        self,
        outcomes: list[CellOutcome],
        stored_cells: dict[str, Any],
        checksums: dict[str, str],
    ) -> None:
        for cell in self.matrix.cells[len(outcomes) :]:
            stored = stored_cells.get(cell.cell_id)
            if (
                self.resume
                and stored is not None
                and _stored_status(stored) is CellStatus.COMPLETED
            ):
                validate_cell_progress(cell, stored)
                outcome = outcome_from_progress(cell, stored)
                if self._can_reuse(outcome):
                    verify_cell_input(self.matrix, cell, checksums)
                    outcomes.append(outcome)
                    continue
            skipped = CellOutcome.skipped(cell)
            outcomes.append(skipped)
            stored_cells[cell.cell_id] = outcome_to_progress(skipped)


def default_matrix_run_id() -> str:
    now = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
    millis = int((now % 1) * 1000)
    return f"{stamp}.{millis:03d}Z-{secrets.token_hex(4)}-matrix"


def _validate_progress_header(
    payload: dict[str, Any], matrix: ExperimentMatrix, *, seed: int, fingerprint: str
) -> None:
    if payload.get("version") != PROGRESS_VERSION:
        raise MatrixError("unsupported matrix progress version; rerun with --fresh")
    if payload.get("matrix_name") != matrix.name:
        raise MatrixError(
            "progress file belongs to a different matrix_name; rerun with --fresh"
        )
    if payload.get("effective_seed") != seed:
        raise MatrixError(
            "progress file effective_seed differs; rerun with --fresh"
        )
    stored = payload.get("matrix_fingerprint")
    if stored != fingerprint:
        raise MatrixError(
            "progress file does not match this matrix selection or dataset contents; rerun with --fresh"
        )
    if payload.get("baseline_quantization") != matrix.baseline_quantization:
        raise MatrixError(
            "progress file baseline_quantization differs; rerun with --fresh"
        )


def build_matrix_report(
    matrix: ExperimentMatrix,
    outcomes: list[CellOutcome],
    *,
    run_id: str,
) -> MatrixReport:
    baselines = index_baselines(outcomes, matrix.baseline_quantization)
    rows: list[dict[str, Any]] = []
    completed = 0
    failed = 0
    skipped = 0
    for outcome in outcomes:
        match outcome.status:
            case CellStatus.COMPLETED:
                completed += 1
            case CellStatus.FAILED:
                failed += 1
            case CellStatus.SKIPPED:
                skipped += 1
            case CellStatus.PENDING | CellStatus.RUNNING:
                skipped += 1
            case _:
                assert_never(outcome.status)
        baseline = baselines.get(baseline_key(outcome.cell))
        compared = comparison_metrics(outcome, baseline)
        rows.append(_cell_row(outcome, compared))

    return MatrixReport(
        matrix_name=matrix.name,
        run_id=run_id,
        baseline_quantization=matrix.baseline_quantization,
        cells=rows,
        by_family=family_aggregates(
            rows, baseline_quantization=matrix.baseline_quantization
        ),
        completed=completed,
        failed=failed,
        skipped=skipped,
    )


def _should_execute(status: CellStatus | None, *, resume: bool) -> bool:
    if status is None:
        return True
    match status:
        case CellStatus.COMPLETED:
            return not resume
        case CellStatus.SKIPPED:
            return True
        case CellStatus.PENDING | CellStatus.RUNNING | CellStatus.FAILED:
            return True
        case _:
            assert_never(status)


def _stored_status(stored: Any) -> CellStatus | None:
    if not isinstance(stored, dict):
        return None
    raw = stored.get("status")
    if raw is None:
        return None
    try:
        return CellStatus(str(raw))
    except ValueError as exc:
        raise MatrixError(f"invalid progress status {raw!r}") from exc


def _cell_row(outcome: CellOutcome, compared: ComparisonMetrics) -> dict[str, Any]:
    cell = outcome.cell
    metrics = compared.to_dict()
    return {
        "cell_id": cell.cell_id,
        "status": outcome.status.value,
        "model": cell.model.name,
        "family": cell.model.family,
        "backend": cell.model.backend,
        "execution_kind": outcome.execution_kind,
        "quantization": cell.quantization,
        "dataset": cell.dataset.name,
        "run_id": outcome.run_id,
        "accuracy": outcome.accuracy,
        "perplexity": outcome.perplexity,
        "throughput": outcome.throughput,
        "latency_ms": outcome.latency_ms,
        "vram_gb": outcome.vram_gb,
        "bits": outcome.bits,
        **metrics,
        "error": outcome.error,
    }
