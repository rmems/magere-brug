"""CSV and tick parsers for corinth-canal telemetry artifacts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.corinth_canal_values import _cell, _mean, _parse_float, _parse_int

LATENT_CSV_HEADER = (
    "timestamp_ms,avg_pop_firing_rate_hz,membrane_dv_dt,routing_entropy,"
    "gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w"
)


@dataclass(frozen=True)
class LatentTelemetrySeries:
    """Aggregated SNN activity parsed from ``latent_telemetry.csv``."""

    row_count: int
    firing_rate_mean: float | None = None
    membrane_dv_dt_mean: float | None = None
    routing_entropy_mean: float | None = None
    timestamps_ms: tuple[int, ...] = ()


@dataclass(frozen=True)
class TickTelemetrySeries:
    """Lightweight parse of ``tick_telemetry.txt`` key=value lines."""

    tick_count: int
    mean_elapsed_us: float | None = None
    last_best_walker: int | None = None


@dataclass
class _LatentCsvColumns:
    firing_rates: list[float]
    membrane_dv_dts: list[float]
    routing_entropies: list[float]
    timestamps: list[int]


def parse_latent_telemetry_csv(path: Path) -> LatentTelemetrySeries:
    """Parse ``latent_telemetry.csv``. Missing columns are ignored."""
    columns = _LatentCsvColumns(
        firing_rates=[],
        membrane_dv_dts=[],
        routing_entropies=[],
        timestamps=[],
    )
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            _ingest_csv_row(columns, row)
            row_count += 1
    return LatentTelemetrySeries(
        row_count=row_count,
        firing_rate_mean=_mean(columns.firing_rates),
        membrane_dv_dt_mean=_mean(columns.membrane_dv_dts),
        routing_entropy_mean=_mean(columns.routing_entropies),
        timestamps_ms=tuple(columns.timestamps),
    )


def parse_tick_telemetry(path: Path) -> TickTelemetrySeries:
    """Parse ``tick=… best_walker=… elapsed_us=…`` lines. Bad lines are skipped."""

    ticks = 0
    elapsed: list[float] = []
    last_walker: int | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parsed = _parse_tick_line(line)
            if parsed is None:
                continue
            ticks += 1
            walker, elapsed_us = parsed
            if walker is not None:
                last_walker = walker
            if elapsed_us is not None:
                elapsed.append(elapsed_us)
    return TickTelemetrySeries(
        tick_count=ticks,
        mean_elapsed_us=_mean(elapsed),
        last_best_walker=last_walker,
    )


def _append_if(values: list[Any], parsed: Any) -> None:
    if parsed is not None:
        values.append(parsed)


def _ingest_csv_row(
    columns: _LatentCsvColumns, row: dict[str, str | None]
) -> None:
    _append_if(columns.timestamps, _parse_int(_cell(row, "timestamp_ms")))
    rate = _parse_float(_cell(row, "avg_pop_firing_rate_hz"))
    _append_if(columns.firing_rates, rate)
    dv_dt = _parse_float(_cell(row, "membrane_dv_dt"))
    _append_if(columns.membrane_dv_dts, dv_dt)
    _append_if(columns.routing_entropies, _parse_float(_cell(row, "routing_entropy")))


def _parse_tick_line(line: str) -> tuple[int | None, float | None] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    fields: dict[str, str] = {}
    for token in stripped.split():
        if "=" not in token:
            continue
        key, _, value = token.partition("=")
        fields[key] = value
    if _parse_int(fields.get("tick")) is None:
        return None
    return _parse_int(fields.get("best_walker")), _parse_float(fields.get("elapsed_us"))
