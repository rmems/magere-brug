"""Validate the filename component shared by experiment report writers."""

import re

_RUN_ID_MAX_LENGTH = 128
_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def validate_run_id(run_id: str, error: type[ValueError]) -> str:
    """Constrain a run id to one safe filename component.

    Every writer builds its path as ``output_dir / <fmt> / f"{run_id}..."``, so
    an absolute run id, a path separator or a ``..`` segment would let reports
    be written or overwritten outside ``output_dir``.
    """
    if not isinstance(run_id, str):
        raise error(f"run id must be a string: {run_id!r}")
    if not run_id:
        raise error("run id must not be empty")
    if len(run_id) > _RUN_ID_MAX_LENGTH:
        raise error(
            f"run id must be at most {_RUN_ID_MAX_LENGTH} characters: {run_id!r}"
        )
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise error(
            "run id must be a bare filename of ASCII letters, digits, '.', '_' "
            f"or '-' starting with a letter or digit: {run_id!r}"
        )
    return run_id
