"""Validate normalized quantization result arrays before they become records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from magere_eval.legacy_schema import (
    EXPERIMENT_METRICS, EXPERIMENT_SCHEMAS, SCHEMA_MULTIBLOCK_V1,
    declared_schema_version, is_supported_schema_version, restore_identity,
)
from magere_eval.report_models import CONTEXT_KEYS
from magere_eval.legacy_values import is_nonnegative_int, require_finite_metric, sample_selection


def normalized_rows(raw: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    _require_normalized_schema(raw, path)
    rows = raw["results"]
    if not isinstance(rows, list):
        raise ValueError(f"{path}: results must be an array of objects")
    checked = []
    for index, row in enumerate(rows):
        _require_result_row(row, path, index)
        if row.get("schema", raw["run"]["schema"]) != raw["run"]["schema"]:
            raise ValueError(f"{path}: results[{index}] schema differs from run schema")
        normalized = {"schema": raw["run"]["schema"], **row}
        normalized.update(sample_selection(ValueError, raw, raw["run"], row))
        if isinstance(raw.get("provenance"), dict):
            restore_identity(normalized, raw["provenance"])
        checked.append(normalized)
    _require_one_trial(checked)
    return _with_declared_gaps(raw["run"], checked)


def _require_one_trial(rows: list[dict[str, Any]]) -> None:
    """Reject conflicting identities before constructing a single series with gaps."""
    for key in ("extra_experiment_id", "extra_issue"):
        declared = None
        for row in rows:
            value = row.get(key)
            if value is None:
                continue
            if declared is not None and value != declared:
                raise ValueError(f"conflicting {key} in normalized report")
            declared = value


def _with_declared_gaps(run: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if run["schema"] != SCHEMA_MULTIBLOCK_V1 or "blocks" not in run or not rows:
        return rows
    blocks, arms = run["blocks"], run.get("arms")
    if not isinstance(blocks, list) or not all(is_nonnegative_int(b) for b in blocks):
        raise ValueError("run.blocks must contain nonnegative integers")
    _require_arms(arms)
    return _pad_rows(rows, blocks, arms)


def _require_arms(arms: Any) -> None:
    if not isinstance(arms, list) or not all(isinstance(a, str) and a.strip() for a in arms):
        raise ValueError("run.arms must contain nonempty names")


def _pad_rows(rows: list[dict[str, Any]], blocks: list[int], arms: list[str]) -> list[dict[str, Any]]:
    present = {(r.get("block_index"), r["arm"]) for r in rows}
    padded = list(rows)
    for arm in dict.fromkeys(arms):
        missing = [block for block in dict.fromkeys(blocks) if (block, arm) not in present]
        if missing:
            context = _gap_context(rows, arm)
            padded.extend({**context, "block_index": block, "arm": arm} for block in missing)
    return padded


def _gap_context(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    candidates = [row for row in rows if row["arm"] == arm] or rows
    keys = {"model_family", "tokens", "seed", "source_path", "context", *CONTEXT_KEYS}
    contexts = [{k: row[k] for k in keys.intersection(row)} for row in candidates]
    if any(context != contexts[0] for context in contexts[1:]):
        raise ValueError(f"ambiguous context for missing blocks of {arm}")
    return contexts[0]


def require_legacy_metadata(raw: dict[str, Any]) -> None:
    certification = raw.get("certification") or {}
    summary = raw.get("summary") or []
    if not isinstance(certification, dict) or not isinstance(summary, list):
        raise ValueError("legacy certification/summary must be an object/array")


def _require_normalized_schema(raw: dict[str, Any], path: Path) -> None:
    version = declared_schema_version(raw)
    if not is_supported_schema_version(version):
        raise ValueError(f"{path}: unsupported legacy schema_version {version!r}")
    run = raw.get("run") or {}
    schema = run.get("schema") if isinstance(run, dict) else None
    if not isinstance(schema, str) or schema not in EXPERIMENT_SCHEMAS:
        raise ValueError(
            f"{path}: legacy report lacks a supported quantization schema; "
            "prepare peira.plot-evidence.v1 summaries (do not promote mock presets)"
        )


def _require_result_row(row: Any, path: Path, index: int) -> None:
    if not isinstance(row, dict):
        raise ValueError(f"{path}: results must be an array of objects")
    _require_arm(row, path, index)
    _require_block_index(row, path, index)
    _require_present_metrics(row, f"results[{index}]")


def _require_arm(row: dict[str, Any], path: Path, index: int) -> None:
    arm = row.get("arm")
    if not isinstance(arm, str) or not arm.strip():
        raise ValueError(f"{path}: results[{index}] requires a non-empty arm")


def _require_block_index(row: dict[str, Any], path: Path, index: int) -> None:
    if "block_index" not in row or row["block_index"] is None:
        return
    if not is_nonnegative_int(row["block_index"]):
        raise ValueError(
            f"{path}: results[{index}] block_index must be a nonnegative integer"
        )


def _require_present_metrics(row: dict[str, Any], label: str) -> None:
    for name in EXPERIMENT_METRICS:
        if name in row and row[name] is not None:
            require_finite_metric(row[name], f"{label}.{name}")
