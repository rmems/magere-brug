"""Deterministic cells and configs for classic matrix tests."""

from __future__ import annotations

import json
from pathlib import Path

from magere_eval.matrix import CellOutcome, CellStatus, MatrixCell
from magere_eval.matrix_runner import MatrixRunner, MatrixRunOptions

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "configs" / "matrix" / "corinth_canal.sample.json"
SAMPLE_TOML = REPO_ROOT / "configs" / "matrix" / "corinth_canal.sample.toml"


class RecordingExecutor:
    """Mock adapter stand-in: records cells and returns deterministic metrics."""

    def __init__(self, fail_on: frozenset[str] | None = None) -> None:
        self.calls: list[str] = []
        self.fail_on = fail_on or frozenset()

    def run_cell(self, cell: MatrixCell, **kwargs: object) -> CellOutcome:
        self.calls.append(cell.cell_id)
        if cell.cell_id in self.fail_on and self.calls.count(cell.cell_id) == 1:
            raise RuntimeError(f"injected failure for {cell.cell_id}")
        bits = {"fp16": 16, "awq": 4, "gptq": 4, "ternary": 2}[cell.quantization]
        accuracy = {
            "fp16": 0.90,
            "awq": 0.85,
            "gptq": 0.84,
            "ternary": 0.80,
        }[cell.quantization]
        throughput = {
            "fp16": 100.0,
            "awq": 150.0,
            "gptq": 140.0,
            "ternary": 180.0,
        }[cell.quantization]
        vram = {
            "fp16": 14.0,
            "awq": 10.5,
            "gptq": 11.0,
            "ternary": 6.0,
        }[cell.quantization]
        return CellOutcome(
            cell=cell,
            status=CellStatus.COMPLETED,
            run_id=f"run-{cell.cell_id}",
            accuracy=accuracy,
            perplexity=10.0,
            throughput=throughput,
            latency_ms=5.0,
            vram_gb=vram,
            bits=bits,
        )


def make_runner(
    matrix,
    output_dir: Path,
    executor: RecordingExecutor | None = None,
    **options: object,
) -> MatrixRunner:
    return MatrixRunner(
        matrix,
        output_dir,
        executor=executor,
        options=MatrixRunOptions(**options),
    )


def write_jsonl(path: Path) -> None:
    path.write_text(
        json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
        encoding="utf-8",
    )


def mini_config(
    tmp_path: Path,
    *,
    models: list[dict[str, object]] | None = None,
    quantization: list[str] | None = None,
    extra: dict[str, object] | None = None,
) -> Path:
    dataset = tmp_path / "data.jsonl"
    write_jsonl(dataset)
    payload: dict[str, object] = {
        "matrix_version": "1.0.0",
        "matrix_name": "mini",
        "seed": 7,
        "baseline_quantization": "fp16",
        "quantization": quantization or ["fp16", "awq"],
        "models": models
        or [
            {"name": "olmoe-1b-7b", "family": "olmoe", "backend": "mock"},
            {"name": "zaya-1", "family": "zaya", "backend": "mock"},
        ],
        "datasets": [
            {
                "name": "lambada",
                "source": "jsonl",
                "path": str(dataset),
                "split": "validation",
                "max_samples": 1,
            }
        ],
    }
    if extra:
        payload.update(extra)
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
