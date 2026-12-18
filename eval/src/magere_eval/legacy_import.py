"""Import raw quantization archives without treating malformed numbers as missing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from magere_eval.experiment_import import (
    ExperimentKind,
    detect_experiment_kind,
    import_multiblock_metrics,
    import_route_preservation,
)
from magere_eval.legacy_schema import ARMS, RAW_METRIC_KEYS
from magere_eval.legacy_values import multiblock_layout, require_finite_metric


def imported_rows(raw: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    if detect_experiment_kind(raw) is ExperimentKind.MULTIBLOCK:
        return _multiblock_rows(raw, path)
    return _route_rows(raw, path)


def _route_rows(raw: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    _validate_route_observations(raw.get("summary"))
    # `path` is the archive the caller already opened, stored as provenance.
    imported = import_route_preservation(raw, source_path=str(path))
    return [row.to_report_row() for row in imported.rows]


def _validate_route_observations(summary: Any) -> None:
    if not isinstance(summary, list):
        return
    for item in summary:
        _validate_observed(item)


def _validate_observed(item: Any) -> None:
    if not isinstance(item, dict) or "observed" not in item or item["observed"] is None:
        return
    require_finite_metric(item["observed"], str(item.get("name") or "summary"))


def _multiblock_rows(raw: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    chain = raw["chain"]
    blocks, by_block = multiblock_layout(chain)
    padded = _padded_blocks(blocks, by_block)
    if not padded:
        return []
    imported = import_multiblock_metrics(
        {**raw, "chain": {**chain, "per_block": padded}},
        source_path=str(path),
    )
    rows = [row.to_report_row() for row in imported.rows]
    _apply_declared_statuses(rows, by_block)
    return rows


def _padded_blocks(
    blocks: list[Any], by_block: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    order = dict.fromkeys([*blocks, *by_block])
    return [_padded_entry(block, by_block.get(block)) for block in order]


def _padded_entry(block: int, entry: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(entry or {"block": block})
    for key, value in merged.items():
        if key not in ARMS and isinstance(value, dict) and not value.keys().isdisjoint(RAW_METRIC_KEYS):
            raise ValueError(f"custom arm {key!r}: import with --arms and plot the normalized report")
    for arm in ARMS:
        _ensure_arm_object(merged, arm)
    return merged


def _ensure_arm_object(entry: dict[str, Any], arm: str) -> None:
    metrics = entry.get(arm)
    if metrics is None:
        entry[arm] = {}
        return
    if not isinstance(metrics, dict):
        raise ValueError(f"chain.per_block {arm} must be an object or null")
    _reject_bad_arm_metrics(metrics, arm)


def _reject_bad_arm_metrics(metrics: dict[str, Any], arm: str) -> None:
    for key in RAW_METRIC_KEYS:
        if key in metrics and metrics[key] is not None:
            require_finite_metric(metrics[key], f"{arm}.{key}")


def _apply_declared_statuses(
    rows: list[dict[str, Any]], by_block: dict[int, dict[str, Any]]
) -> None:
    for row in rows:
        declared = by_block.get(row["block_index"], {}).get(row["arm"], {})
        if isinstance(declared, dict) and "status" in declared:
            row["status"] = declared["status"]
