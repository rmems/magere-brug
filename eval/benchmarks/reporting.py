from __future__ import annotations

from dataclasses import asdict
from typing import Any

from benchmarks.jsonio import ensure_dir, json_safe, write_json
from benchmarks.metrics import MetricsSummary
from benchmarks.telemetry import SystemSnapshot, TelemetrySnapshot, telemetry_to_dict
from magere_eval.csvio import write_csv


_TELEMETRY_SCALAR_KEYS = (
    "routing_entropy",
    "spike_density",
    "latent_stability",
    "dv_dt_reductions",
    "event_rate",
    "firing_rate",
    "membrane_dv_dt",
    "kernel_occupancy",
    "vram_bandwidth_gbps",
    "notes",
    "run_id",
    "myelin_benchmark_id",
    "source",
    "model_family",
)


def metrics_to_row(metrics: MetricsSummary) -> dict[str, Any]:
    row = asdict(metrics)
    return row


def telemetry_to_row(telemetry: TelemetrySnapshot | None) -> dict[str, Any]:
    """Flatten telemetry into prefixed CSV/JSON-safe fields."""
    if telemetry is None:
        return _empty_telemetry_row()
    row: dict[str, Any] = {}
    for key, value in telemetry_to_dict(telemetry).items():
        if key == "gpu_metrics":
            continue
        if key.startswith("telemetry_"):
            row[key] = value
            continue
        row[f"telemetry_{key}"] = value
    return row


def _empty_telemetry_row() -> dict[str, Any]:
    row = {f"telemetry_sys_{key}": None for key in SystemSnapshot.__dataclass_fields__}
    for key in _TELEMETRY_SCALAR_KEYS:
        row[f"telemetry_{key}"] = None
    return row


__all__ = [
    "ensure_dir",
    "json_safe",
    "write_json",
    "write_csv",
    "metrics_to_row",
    "telemetry_to_row",
]
