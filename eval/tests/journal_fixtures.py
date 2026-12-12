"""Temporary dataset and configuration for journal-backed runs."""

from __future__ import annotations

import json
from pathlib import Path


def _write_dataset(path: Path) -> None:
    path.write_text(
        json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
        encoding="utf-8",
    )


def write_matrix_config(
    tmp_path: Path,
    *,
    name: str = "fixture-resume",
    revision: str = "rev1",
    models: list[dict] | None = None,
    quantization: list[str] | None = None,
    extra_datasets: int = 0,
) -> Path:
    dataset_path = tmp_path / "data.jsonl"
    _write_dataset(dataset_path)
    datasets = [
        {
            "name": "smoke",
            "source": "jsonl",
            "path": str(dataset_path),
            "split": "validation",
            "max_samples": 1,
        }
    ]
    for index in range(extra_datasets):
        extra = tmp_path / f"data-{index}.jsonl"
        _write_dataset(extra)
        datasets.append(
            {
                "name": f"smoke-{index}",
                "source": "jsonl",
                "path": str(extra),
                "split": "validation",
                "max_samples": 1,
            }
        )
    config = {
        "matrix_name": name,
        "config_revision": revision,
        "seed": 7,
        "retry": {"retry_failed": False, "max_attempts": 1},
        "models": models
        or [{"backend": "mock", "name": "toy-alpha", "revision": "r1"}],
        "quantization": quantization or ["fp16", "awq"],
        "datasets": datasets,
    }
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path
