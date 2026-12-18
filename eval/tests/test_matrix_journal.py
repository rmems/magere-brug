"""Journal integrity, locking, compatibility and CLI retry behavior."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.journal import (
    CellState,
    JournalError,
    ResumeJournal,
    encode_record,
    recover_journal_file,
    replay_journal,
)
from benchmarks.matrix import (
    IncompatibleMatrixError,
    MatrixDefinition,
    MatrixError,
    RetryPolicy,
)
from benchmarks.matrix_runner import (
    MatrixHooks,
    load_matrix_config,
    run_matrix,
)
from scripts.run_matrix import main as run_matrix_main
from tests.journal_fixtures import write_matrix_config


def _rewrite_header_schema(journal_path: Path, schema: str) -> None:
    records = [
        {**record, "schema": schema} if record.get("kind") == "header" else record
        for record in replay_journal(journal_path).records
    ]
    journal_path.write_bytes(b"".join(encode_record(record) for record in records))


def test_prerename_journal_is_rejected_with_fresh_hint(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    result = run_matrix(config_path, output)
    _rewrite_header_schema(result.journal_path, "combine.matrix.journal.v1")

    with pytest.raises(IncompatibleMatrixError, match="--fresh"):
        run_matrix(config_path, output)

    fresh = run_matrix(config_path, output, fresh=True)
    assert all(status.state is CellState.SUCCEEDED for status in fresh.statuses.values())


def test_cli_fresh_discards_prerename_journal(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    result = run_matrix(config_path, output)
    _rewrite_header_schema(result.journal_path, "combine.matrix.journal.v1")

    rc = run_matrix_main(
        ["--config", str(config_path), "--output-dir", str(output), "--fresh"]
    )
    assert rc == 0


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "unrelated"])
def test_recovery_preserves_unrelated_file(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "other"
    journal = tmp_path / "journal.jsonl"
    data = b"unrelated data\n"
    target.write_bytes(data)
    if kind == "symlink":
        journal.symlink_to(target)
    elif kind == "hardlink":
        journal.hardlink_to(target)
    else:
        journal.write_bytes(data)
    with pytest.raises(JournalError):
        recover_journal_file(journal)
    with pytest.raises(JournalError), ResumeJournal(journal):
        pytest.fail("unexpectedly opened journal")
    assert journal.read_bytes() == target.read_bytes() == data


@pytest.mark.parametrize("level", ["campaign", "cells", "cell"])
def test_restored_directories_cannot_redirect_writes(tmp_path: Path, level: str) -> None:
    config = write_matrix_config(tmp_path, quantization=["fp16"])
    definition = load_matrix_config(config)
    output = tmp_path / "out"
    campaign = output / definition.name
    cells = campaign / "cells"
    redirect = {"campaign": campaign, "cells": cells, "cell": cells / definition.cells[0].cell_id()}[level]
    redirect.parent.mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    redirect.symlink_to(other, target_is_directory=True)
    with pytest.raises(MatrixError, match="symlink"):
        run_matrix(config, output, fresh=True)
    assert not list(other.iterdir())


def test_append_uses_recovered_descriptor(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    original = tmp_path / "original"
    first = {"kind": "header"}
    path.write_bytes(encode_record(first) + b"torn")
    with ResumeJournal(path) as journal:
        path.rename(original)
        path.write_bytes(b"unrelated")
        journal.append({"kind": "transition"})
    assert path.read_bytes() == b"unrelated"
    assert replay_journal(original).records == (first, {"kind": "transition"})


@pytest.mark.parametrize("name", ["aggregate.json", "result.json"])
def test_atomic_json_does_not_follow_old_temp_name(tmp_path: Path, name: str) -> None:
    from benchmarks.matrix_session import _atomic_write_json

    target = tmp_path / "other"
    target.write_bytes(b"preserve")
    (tmp_path / f"{name}.tmp").symlink_to(target)
    path = tmp_path / name
    _atomic_write_json(path, {"value": float("nan")})
    assert target.read_bytes() == b"preserve"
    assert not path.is_symlink()
    assert json.loads(path.read_bytes()) == {"value": None}


def test_corrupt_tail_keeps_earlier_records(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    first = {"kind": "header", "schema": "peira.matrix.journal.v1"}
    second = {"kind": "transition", "cell_id": "abc", "state": "succeeded", "attempt": 1}
    path.write_bytes(encode_record(first) + encode_record(second) + b'{"v":1,"crc32":"deadbeef","body":')
    replay = recover_journal_file(path)
    assert replay.truncated_tail is True
    assert len(replay.records) == 2
    assert replay.records[1]["state"] == "succeeded"
    assert path.read_bytes() == encode_record(first) + encode_record(second)
    # A second replay must not drop the recovered prefix.
    again = replay_journal(path)
    assert again.truncated_tail is False
    assert len(again.records) == 2


def test_crc_mismatch_at_tail_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    body = {"kind": "header", "schema": "peira.matrix.journal.v1"}
    bad = (
        json.dumps(
            {"body": {"kind": "transition", "state": "running"}, "crc32": "00000000", "v": 1},
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    path.write_bytes(encode_record(body) + bad.encode("utf-8"))
    replay = recover_journal_file(path)
    assert replay.truncated_tail is True
    assert [record["kind"] for record in replay.records] == ["header"]


def test_cli_rejects_zero_max_attempts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    # The journal CLI catches MatrixError so the message reaches stderr
    # without a traceback (see _run_journal_cli).
    code = run_matrix_main(
        [
            "--config",
            str(config_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--max-attempts",
            "0",
        ]
    )
    assert code == 1
    assert "max_attempts" in capsys.readouterr().err


def test_matrix_name_rejects_dot_and_dotdot_path_components() -> None:
    raw = {
        "config_revision": "rev1",
        "seed": 1,
        "models": [{"backend": "mock", "name": "toy", "revision": "r1"}],
        "quantization": ["fp16"],
        "datasets": [
            {"name": "smoke", "source": "jsonl", "path": "unused.jsonl", "split": "validation"}
        ],
    }
    for name in (".", ".."):
        with pytest.raises(MatrixError, match="invalid matrix_name"):
            MatrixDefinition.from_dict({**raw, "matrix_name": name})
    accepted = MatrixDefinition.from_dict({**raw, "matrix_name": "v1.2"})
    assert accepted.name == "v1.2"


def test_cli_retry_failed_retries_without_max_attempts(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    definition = load_matrix_config(config_path)
    cell_id = definition.cells[0].cell_id()
    output = tmp_path / "out"
    first = run_matrix(
        config_path,
        output,
        retry=RetryPolicy(retry_failed=False, max_attempts=1),
        hooks=MatrixHooks(fail_on_attempt={cell_id: 1}),
    )
    assert first.statuses[cell_id].state is CellState.FAILED

    run_matrix_main(
        ["--config", str(config_path), "--output-dir", str(output), "--retry-failed"]
    )
    aggregate = json.loads((output / definition.name / "aggregate.json").read_text())
    assert aggregate["cells"][0]["state"] == "succeeded"
    assert aggregate["cells"][0]["retry_count"] == 1


def test_cli_retry_failed_preserves_config_max_attempts(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["retry"] = {"retry_failed": False, "max_attempts": 3}
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    definition = load_matrix_config(config_path)
    cell_id = definition.cells[0].cell_id()
    output = tmp_path / "out"
    first = run_matrix(
        config_path,
        output,
        retry=RetryPolicy(retry_failed=False, max_attempts=1),
        hooks=MatrixHooks(fail_on_attempt={cell_id: 1}),
    )
    assert first.statuses[cell_id].state is CellState.FAILED
    second = run_matrix(
        config_path,
        output,
        retry=RetryPolicy(retry_failed=True, max_attempts=2),
        hooks=MatrixHooks(fail_on_attempt={cell_id: 2}),
    )
    assert second.statuses[cell_id].state is CellState.FAILED
    assert second.statuses[cell_id].attempt == 2

    run_matrix_main(
        ["--config", str(config_path), "--output-dir", str(output), "--retry-failed"]
    )
    aggregate = json.loads((output / definition.name / "aggregate.json").read_text())
    assert aggregate["cells"][0]["state"] == "succeeded"
    assert aggregate["cells"][0]["attempt"] == 3


def test_malformed_transition_is_journal_error(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    result = run_matrix(config_path, output)
    result.journal_path.write_bytes(
        result.journal_path.read_bytes()
        + encode_record({"kind": "transition", "state": "running", "attempt": 1})
    )
    with pytest.raises(JournalError, match="malformed"):
        run_matrix(config_path, output)


def test_journal_lock_rejects_a_second_writer(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    held = ResumeJournal(path)
    held.open()
    try:
        with pytest.raises(JournalError, match="locked"):
            ResumeJournal(path).open()
    finally:
        held.close()
    released = ResumeJournal(path)
    released.open()
    released.close()


def test_fresh_open_leaves_journal_intact_when_locked(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(encode_record({"kind": "header", "schema": "peira.matrix.journal.v1"}))
    original = path.read_bytes()
    held = ResumeJournal(path)
    held.open()
    try:
        with pytest.raises(JournalError, match="locked"):
            ResumeJournal(path).open(reset=True)
        assert path.read_bytes() == original
    finally:
        held.close()


def test_open_reset_clears_journal_after_lock(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(encode_record({"kind": "header", "schema": "peira.matrix.journal.v1"}))
    journal = ResumeJournal(path)
    replay = journal.open(reset=True)
    try:
        assert replay.records == ()
        assert not path.exists() or path.stat().st_size == 0
    finally:
        journal.close()


def test_cli_exits_nonzero_when_journal_cells_fail(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    definition = load_matrix_config(config_path)
    cell_id = definition.cells[0].cell_id()
    output = tmp_path / "out"
    run_matrix(
        config_path,
        output,
        retry=RetryPolicy(retry_failed=False, max_attempts=1),
        hooks=MatrixHooks(fail_on_attempt={cell_id: 1}),
    )
    code = run_matrix_main(
        ["--config", str(config_path), "--output-dir", str(output)]
    )
    assert code == 1
