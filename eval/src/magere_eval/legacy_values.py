"""Validate block identities and numeric measurements in experiment archives."""

from __future__ import annotations

import math
from typing import Any


def is_nonnegative_int(value: object) -> bool:
    # bool is an int subclass; JSON true must not become block index 1.
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def multiblock_layout(chain: dict[str, Any]) -> tuple[list[int], dict[int, dict[str, Any]]]:
    entries = _block_entries(chain)
    by_block = _entries_by_block(entries)
    return _declared_blocks(chain, entries), by_block


def _block_entries(chain: dict[str, Any]) -> list[dict[str, Any]]:
    entries = chain["per_block"]
    if any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("chain.per_block must contain only objects")
    return entries


def _declared_blocks(chain: dict[str, Any], entries: list[dict[str, Any]]) -> list[Any]:
    blocks = chain.get("blocks", [entry.get("block") for entry in entries])
    if not isinstance(blocks, list) or any(not is_nonnegative_int(b) for b in blocks):
        raise ValueError("chain.blocks must be nonnegative integers")
    if len(blocks) != len(set(blocks)):
        raise ValueError("duplicate chain.blocks")
    return blocks


def _entries_by_block(entries: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    by_block: dict[int, dict[str, Any]] = {}
    for entry in entries:
        block = entry.get("block")
        if not is_nonnegative_int(block) or block in by_block:
            raise ValueError("chain.per_block requires unique nonnegative block indices")
        by_block[block] = entry
    return by_block


def require_finite_metric(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"malformed metric {label}")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"malformed metric {label}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite metric {label}")
    return number
