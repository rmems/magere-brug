"""Cell comparisons, family aggregates and matrix reports."""

from __future__ import annotations

import csv
import html
import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.datasets import DatasetSpec
from magere_eval.matrix import (
    CellOutcome,
    CellStatus,
    MatrixCell,
    MatrixError,
    MatrixModelSpec,
    comparison_metrics,
    family_aggregates,
    load_experiment_matrix,
    ratio,
    relative_drop,
)
from magere_eval.matrix_reports import write_matrix_reports
from magere_eval.matrix_runner import build_matrix_report
from tests.matrix_fixtures import RecordingExecutor, make_runner, mini_config


def test_comparison_metric_formulas() -> None:
    assert relative_drop(0.90, 0.81) == pytest.approx(0.1)
    assert ratio(16.0, 4.0) == pytest.approx(4.0)
    assert relative_drop(14.0, 10.5) == pytest.approx((14.0 - 10.5) / 14.0)
    assert ratio(150.0, 100.0) == pytest.approx(1.5)
    assert relative_drop(0.0, 0.1) is None
    assert ratio(1.0, 0.0) is None


def test_comparison_metrics_against_baseline(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16", "awq"],
    )
    matrix = load_experiment_matrix(path)
    report = make_runner(
        matrix,
        tmp_path / "out",
        executor=RecordingExecutor(),
        formats=["json"],
        resume=False,
        run_id="cmp",
    ).run()
    by_quant = {row["quantization"]: row for row in report.cells}
    fp16 = by_quant["fp16"]
    awq = by_quant["awq"]
    assert fp16["relative_accuracy_drop"] == pytest.approx(0.0)
    assert fp16["compression_ratio"] == pytest.approx(1.0)
    assert fp16["throughput_gain"] == pytest.approx(1.0)
    assert fp16["vram_savings"] == pytest.approx(0.0)
    assert awq["relative_accuracy_drop"] == pytest.approx((0.90 - 0.85) / 0.90)
    assert awq["compression_ratio"] == pytest.approx(16 / 4)
    assert awq["throughput_gain"] == pytest.approx(150 / 100)
    assert awq["vram_savings"] == pytest.approx((14.0 - 10.5) / 14.0)


def test_family_level_aggregation(tmp_path: Path) -> None:
    path = mini_config(tmp_path)
    matrix = load_experiment_matrix(path)
    report = make_runner(
        matrix,
        tmp_path / "out",
        executor=RecordingExecutor(),
        formats=["json"],
        resume=False,
        run_id="fam",
    ).run()
    families = {row["family"]: row for row in report.by_family}
    assert set(families) == {"olmoe", "zaya"}
    assert families["olmoe"]["cell_count"] == 2
    assert families["olmoe"]["model_count"] == 1
    assert families["olmoe"]["mean_relative_accuracy_drop"] == pytest.approx(
        (0.90 - 0.85) / 0.90
    )


def test_reports_include_individual_and_aggregate(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16", "ternary"],
        extra={"matrix_name": "**bold** _italic_ ~~deleted~~"},
    )
    matrix = load_experiment_matrix(path)
    output = tmp_path / "out"
    report = make_runner(
        matrix,
        output,
        executor=RecordingExecutor(),
        formats=["json", "csv", "markdown"],
        resume=False,
        run_id="side-by-side",
    ).run()
    json_path = output / "json" / "side-by-side.matrix.json"
    csv_path = output / "csv" / "side-by-side.matrix.csv"
    family_csv = output / "csv" / "side-by-side.matrix-family.csv"
    md_path = output / "markdown" / "side-by-side.matrix.md"
    assert json_path.exists()
    assert csv_path.exists()
    assert family_csv.exists()
    assert md_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["matrix"]["cell_count"] == 2
    assert payload["by_family"][0]["execution_kinds"] == ["mock"]
    with family_csv.open(newline="") as handle:
        assert next(csv.DictReader(handle))["execution_kinds"] == "mock"
    assert {row["quantization"] for row in payload["cells"]} == {"fp16", "ternary"}
    markdown = md_path.read_text(encoding="utf-8")
    header = markdown.splitlines()[0]
    assert html.unescape(header) == f"# Matrix comparison: {matrix.name}"
    assert not set("*_~").intersection(header)
    assert "Mock results" in markdown
    assert "fixture results only" in markdown
    assert "| mock | completed |" in markdown
    assert "Side-by-side cells" in markdown
    assert "Family aggregates" in markdown
    assert "olmoe" in markdown
    assert report.completed == 2


def test_family_reports_preserve_mixed_execution_kinds_on_resume(tmp_path: Path) -> None:
    matrix = load_experiment_matrix(mini_config(tmp_path, models=[{"name": "m", "family": "f"}]))

    class MixedExecutor(RecordingExecutor):
        def run_cell(self, cell, **kwargs):
            kind = "mock" if cell.quantization == "fp16" else "measured"
            return replace(super().run_cell(cell, **kwargs), execution_kind=kind)

    executor = MixedExecutor()
    for run_id in ("first", "resumed"):
        make_runner(matrix, tmp_path, executor=executor, run_id=run_id).run()
        payload = json.loads((tmp_path / "json" / f"{run_id}.matrix.json").read_bytes())
        family = payload["by_family"][0]
        assert family["execution_kinds"] == ["measured", "mock"]
        assert all(value is None for key, value in family.items() if key.startswith("mean_"))
        measured = next(row for row in payload["cells"] if row["execution_kind"] == "measured")
        comparisons = ("relative_accuracy_drop", "throughput_gain", "vram_savings", "compression_ratio")
        assert all(measured[key] is None for key in comparisons)
        with (tmp_path / "csv" / f"{run_id}.matrix-family.csv").open(newline="") as handle:
            assert next(csv.DictReader(handle))["execution_kinds"] == "measured,mock"
    assert len(executor.calls) == 2


def test_comparison_without_baseline_is_null() -> None:
    cell = MatrixCell(
        model=MatrixModelSpec(
            name="m",
            family="olmoe",
            backend="mock",
            revision="local",
            quantization=("ternary",),
        ),
        quantization="ternary",
        dataset=DatasetSpec(name="lambada", source="jsonl"),
    )
    treatment = CellOutcome(
        cell=cell,
        status=CellStatus.COMPLETED,
        run_id="t",
        accuracy=0.8,
        perplexity=1.0,
        throughput=200.0,
        latency_ms=1.0,
        vram_gb=5.5,
        bits=2,
    )
    metrics = comparison_metrics(treatment, None)
    assert metrics.relative_accuracy_drop is None
    assert metrics.compression_ratio is None


def test_family_accuracy_excludes_unscored_datasets_but_counts_real_zeroes() -> None:
    shared = {"family": "olmoe", "model": "a", "status": "completed", "quantization": "fp16"}
    rows = [{**shared, "accuracy": value} for value in (None, 0.0, 0.8)]
    grouped = family_aggregates(rows, baseline_quantization="fp16")
    assert grouped[0]["mean_accuracy"] == pytest.approx(0.4)


def test_family_aggregates_ignore_failed_rows() -> None:
    rows = [
        {
            "family": "olmoe",
            "model": "a",
            "status": "completed",
            "quantization": "ternary",
            "accuracy": 0.8,
            "throughput": 10.0,
            "vram_gb": 5.0,
            "relative_accuracy_drop": 0.1,
            "compression_ratio": 4.0,
            "throughput_gain": 1.5,
            "vram_savings": 0.2,
        },
        {
            "family": "olmoe",
            "model": "a",
            "status": "failed",
            "quantization": "awq",
            "accuracy": None,
        },
    ]
    grouped = family_aggregates(rows, baseline_quantization="fp16")
    assert len(grouped) == 1
    assert grouped[0]["cell_count"] == 1
    assert grouped[0]["mean_relative_accuracy_drop"] == pytest.approx(0.1)


def test_empty_matrix_csv_request_leaves_no_partial_json(tmp_path: Path) -> None:
    matrix = load_experiment_matrix(mini_config(tmp_path))
    report = build_matrix_report(matrix, [], run_id="empty")
    output = tmp_path / "reports"
    with pytest.raises(MatrixError, match="no matrix cells"):
        write_matrix_reports(report, output, ["json", "csv"])
    assert not output.exists()


def test_build_matrix_report_counts_failed_cells(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16"],
    )
    matrix = load_experiment_matrix(path)
    failed = CellOutcome.failed(matrix.cells[0], "boom")
    report = build_matrix_report(matrix, [failed], run_id="fail")
    assert report.failed == 1
    assert report.completed == 0
    assert report.cells[0]["status"] == "failed"
