"""Standard-JSON writing for packaged peira report writers."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> None:
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise OSError(f"output directory contains a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)


@contextmanager
def staged_file(directory: Path, *, binary: bool = False) -> Iterator[Any]:
    """Write through an exclusive handle in the destination directory."""
    ensure_dir(directory)
    handle = tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", encoding=None if binary else "utf-8",
        newline=None if binary else "", dir=directory, delete=False,
    )
    try:
        with handle:
            yield handle
    finally:
        Path(handle.name).unlink(missing_ok=True)


@contextmanager
def atomic_writer(path: Path, *, binary: bool = False) -> Iterator[Any]:
    """Publish complete reports without opening a pre-existing destination for writing."""
    with staged_file(path.parent, binary=binary) as handle:
        yield handle
        handle.close()
        os.replace(handle.name, path)


def write_text(path: Path, content: str) -> None:
    with atomic_writer(path) as handle:
        handle.write(content)


def json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None``."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a report as standard JSON that any conforming parser can read."""
    with atomic_writer(path) as handle:
        json.dump(
            json_safe(payload), handle, indent=2, sort_keys=True, allow_nan=False
        )


__all__ = ["atomic_writer", "ensure_dir", "json_safe", "staged_file", "write_json", "write_text"]
