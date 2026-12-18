"""Serialize matrix results as JSON, CSV and Markdown."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.jsonio import ensure_dir, write_json
from benchmarks.reporting import write_csv
from magere_eval.markdown import markdown_text
from magere_eval.matrix_config import MatrixError
from magere_eval.report_id import validate_run_id

SUPPORTED_REPORT_FORMATS = frozenset({"json", "csv", "markdown"})

_CELL_COLUMNS = (
    "cell_id",
    "status",
    "model",
    "family",
    "backend",
    "execution_kind",
    "quantization",
    "dataset",
    "run_id",
    "accuracy",
    "perplexity",
    "throughput",
    "latency_ms",
    "vram_gb",
    "bits",
    "relative_accuracy_drop",
    "compression_ratio",
    "throughput_gain",
    "vram_savings",
    "error",
)

_FAMILY_COLUMNS = (
    "family",
    "execution_kinds",
    "cell_count",
    "model_count",
    "mean_accuracy",
    "mean_throughput",
    "mean_vram_gb",
    "mean_relative_accuracy_drop",
    "mean_compression_ratio",
    "mean_throughput_gain",
    "mean_vram_savings",
)


@dataclass(frozen=True)
class MatrixReport:
    matrix_name: str
    run_id: str
    baseline_quantization: str
    cells: list[dict[str, Any]]
    by_family: list[dict[str, Any]]
    completed: int
    failed: int
    skipped: int

    def to_payload(self) -> dict[str, Any]:
        return {
            "matrix": {
                "name": self.matrix_name,
                "run_id": self.run_id,
                "baseline_quantization": self.baseline_quantization,
                "cell_count": len(self.cells),
                "completed": self.completed,
                "failed": self.failed,
                "skipped": self.skipped,
            },
            "cells": self.cells,
            "by_family": self.by_family,
        }


def write_matrix_reports(
    report: MatrixReport,
    output_dir: Path,
    formats: list[str],
) -> dict[str, Path]:
    formats = validate_formats(formats)
    if "csv" in formats and not report.cells:
        raise MatrixError("no matrix cells to write to csv")
    validate_run_id(report.run_id, MatrixError)
    written: dict[str, Path] = {}
    _write_json_report(report, output_dir, formats, written)
    _write_csv_reports(report, output_dir, formats, written)
    _write_markdown_report(report, output_dir, formats, written)
    if not written:
        raise MatrixError("no report formats selected")
    return written


def _write_json_report(
    report: MatrixReport,
    output_dir: Path,
    formats: list[str],
    written: dict[str, Path],
) -> None:
    if "json" not in formats:
        return
    path = output_dir / "json" / f"{report.run_id}.matrix.json"
    write_json(path, report.to_payload())
    written["json"] = path


def _write_csv_reports(
    report: MatrixReport,
    output_dir: Path,
    formats: list[str],
    written: dict[str, Path],
) -> None:
    if "csv" not in formats:
        return
    path = output_dir / "csv" / f"{report.run_id}.matrix.csv"
    write_csv(path, [_ordered_row(row, _CELL_COLUMNS) for row in report.cells])
    written["csv"] = path
    family_path = output_dir / "csv" / f"{report.run_id}.matrix-family.csv"
    if not report.by_family:
        family_path.unlink(missing_ok=True)
        return
    families = [_ordered_row(row, _FAMILY_COLUMNS) for row in report.by_family]
    for family in families:
        family["execution_kinds"] = ",".join(family["execution_kinds"])
    write_csv(family_path, families)
    written["csv_family"] = family_path


def _write_markdown_report(
    report: MatrixReport,
    output_dir: Path,
    formats: list[str],
    written: dict[str, Path],
) -> None:
    if "markdown" not in formats:
        return
    path = output_dir / "markdown" / f"{report.run_id}.matrix.md"
    ensure_dir(path.parent)
    path.write_text(_render_markdown(report), encoding="utf-8")
    written["markdown"] = path


def validate_formats(formats: list[str]) -> list[str]:
    if not formats:
        raise MatrixError("no report formats selected")
    unknown = [fmt for fmt in formats if fmt not in SUPPORTED_REPORT_FORMATS]
    if unknown:
        raise MatrixError(
            f"unsupported report formats: {unknown}; "
            f"allowed={sorted(SUPPORTED_REPORT_FORMATS)}"
        )
    return formats


def _ordered_row(row: dict[str, Any], columns: tuple[str, ...]) -> dict[str, Any]:
    return {key: row.get(key) for key in columns}


def _render_markdown(report: MatrixReport) -> str:
    lines = _markdown_header(report)
    if any(row.get("backend") == "mock" for row in report.cells):
        lines.extend([
            "> **Mock results.** Mock rows use simulated predictions and performance presets. "
            "Family aggregates that include them are fixture results only.",
            "",
        ])
    lines.extend(_markdown_cell_table(report.cells))
    lines.extend(_markdown_family_table(report.by_family))
    return "\n".join(lines)


def _markdown_header(report: MatrixReport) -> list[str]:
    return [
        f"# Matrix comparison: {markdown_text(report.matrix_name)}",
        "",
        f"- run_id: {markdown_text(report.run_id)}",
        f"- baseline: {markdown_text(report.baseline_quantization)}",
        f"- cells: {len(report.cells)} "
        f"(completed={report.completed}, failed={report.failed}, skipped={report.skipped})",
        "",
    ]


def _markdown_cell_table(cells: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Side-by-side cells",
        "",
        "| model | family | backend | status | quant | dataset | acc | rel_drop | compress | tput_gain | vram_save |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    keys = (
        "model",
        "family",
        "backend",
        "status",
        "quantization",
        "dataset",
        "accuracy",
        "relative_accuracy_drop",
        "compression_ratio",
        "throughput_gain",
        "vram_savings",
    )
    for row in cells:
        lines.append(_markdown_row(row, keys))
    return lines


def _markdown_family_table(families: list[dict[str, Any]]) -> list[str]:
    lines = ["", "## Family aggregates", ""]
    if not families:
        lines.extend(["No completed cells to aggregate.", ""])
        return lines
    lines.extend(
        [
            "| family | cells | models | mean_acc | mean_drop | mean_compress | mean_tput_gain | mean_vram_save |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    keys = (
        "family",
        "cell_count",
        "model_count",
        "mean_accuracy",
        "mean_relative_accuracy_drop",
        "mean_compression_ratio",
        "mean_throughput_gain",
        "mean_vram_savings",
    )
    for row in families:
        lines.append(_markdown_row(row, keys))
    lines.append("")
    return lines


def _markdown_row(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    values: list[str] = []
    identity = {"model", "family", "backend", "status", "quantization", "dataset", "cell_count", "model_count"}
    for key in keys:
        value = row.get(key)
        if key in identity:
            values.append(markdown_text(str(value)))
        else:
            values.append(_md_num(value))
    return "| " + " | ".join(values) + " |"


def _md_num(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
