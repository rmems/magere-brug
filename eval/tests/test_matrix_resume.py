"""Resume journal, stale-cell recovery, and crash-point tests (RM-1319)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.dataset_types import DatasetRecord, DatasetSpec, LoadedDataset
from benchmarks.journal import (
    CellState,
    CommitPoint,
    encode_record,
    replay_journal,
)
from benchmarks.matrix import (
    CellIdentity,
    DuplicateCellIdError,
    IncompatibleMatrixError,
    MatrixDefinition,
    RetryPolicy,
    sha256_hex,
)
from benchmarks.matrix_runner import (
    CrashPlan,
    MatrixHooks,
    SimulatedInterrupt,
    load_matrix_config,
    run_matrix,
)
from benchmarks.matrix_session import execute_cell
from benchmarks.models import ModelSpec
from tests.journal_fixtures import write_matrix_config


def test_cell_id_is_stable_and_sensitive_to_identity(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, revision="rev1")
    definition = load_matrix_config(config_path)
    again = load_matrix_config(config_path)
    assert [cell.cell_id() for cell in definition.cells] == [
        cell.cell_id() for cell in again.cells
    ]
    assert len({cell.cell_id() for cell in definition.cells}) == 2
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["config_revision"] = "rev2"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    changed = load_matrix_config(config_path)
    assert {cell.cell_id() for cell in definition.cells}.isdisjoint(
        {cell.cell_id() for cell in changed.cells}
    )


def test_duplicate_cell_ids_are_rejected_before_execution() -> None:
    raw = {
        "matrix_name": "dupes",
        "config_revision": "rev1",
        "seed": 1,
        "models": [
            {"backend": "mock", "name": "toy", "revision": "r1"},
            {"backend": "mock", "name": "toy", "revision": "r1"},
        ],
        "quantization": ["fp16"],
        "datasets": [
            {"name": "smoke", "source": "jsonl", "path": "unused.jsonl", "split": "validation"}
        ],
    }
    with pytest.raises(DuplicateCellIdError, match="duplicate cell id"):
        MatrixDefinition.from_dict(raw)


def test_journal_cell_uses_language_model_corpus_scoring(monkeypatch) -> None:
    from magere_eval.evidence import ExecutionKind

    class RecordingAdapter:
        execution_kind = ExecutionKind.MOCK

        def __init__(self) -> None:
            self.spec = ModelSpec(backend="mock", name="toy", revision="r1")
            self.calls: list[str] = []

        def predict(self, record, rng):
            raise AssertionError("language-modeling cells must not generate predictions")

        def token_logprobs(self, text):
            self.calls.append(text)
            return (-1.0, -1.0)

    adapter = RecordingAdapter()
    monkeypatch.setattr(
        "benchmarks.matrix_session.build_model_adapter",
        lambda model, profile: adapter,
    )
    spec = DatasetSpec(name="wiki_eval", source="wikitext2", split="validation")
    identity = CellIdentity(
        model=adapter.spec,
        quantization="fp16",
        dataset=spec,
        seed=7,
        config_revision="rev1",
    )
    records = [DatasetRecord(prompt="first"), DatasetRecord(prompt=" \nsecond")]

    payload = execute_cell(
        identity,
        LoadedDataset(
            spec=spec,
            records=records,
            metadata={"task": "language_modeling"},
        ),
    )

    assert adapter.calls == ["first \nsecond"]
    metrics = payload["metrics"]
    assert metrics["latency_ms"] == pytest.approx(1000 / metrics["throughput"])
    assert payload["metrics"]["accuracy"] is None
    assert payload["metrics"]["perplexity"] == pytest.approx(2.718281828459045)


def test_incompatible_matrix_definition_is_rejected(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, revision="rev1")
    output = tmp_path / "out"
    run_matrix(config_path, output)
    write_matrix_config(tmp_path, revision="rev2")
    with pytest.raises(IncompatibleMatrixError, match="does not match the journal"):
        run_matrix(config_path, output)


def _transition_ids(records, states: set[str]) -> list[str]:
    return [
        record["cell_id"]
        for record in records
        if record.get("kind") == "transition" and record.get("state") in states
    ]


def test_kill_and_restart_does_not_lose_or_duplicate_results(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path)
    definition = load_matrix_config(config_path)
    first_id, second_id = [cell.cell_id() for cell in definition.cells]
    output = tmp_path / "out"

    with pytest.raises(SimulatedInterrupt):
        run_matrix(
            config_path,
            output,
            hooks=MatrixHooks(
                crash=CrashPlan(
                    point=CommitPoint.JOURNAL_WRITE,
                    cell_id=second_id,
                    state=CellState.RUNNING,
                )
            ),
        )

    before = replay_journal(output / definition.name / "journal.jsonl")
    assert _transition_ids(before.records, {"succeeded"}) == [first_id]
    first_artifact = json.loads(
        (output / definition.name / "cells" / first_id / "result.json").read_text()
    )

    resumed = run_matrix(config_path, output)
    cell_ids = [cell["cell_id"] for cell in resumed.aggregate["cells"]]
    assert cell_ids == [first_id, second_id]
    assert cell_ids == list(dict.fromkeys(cell_ids))
    by_id = {cell["cell_id"]: cell for cell in resumed.aggregate["cells"]}
    assert by_id[first_id]["disposition"] == "skipped"
    assert by_id[second_id]["disposition"] == "succeeded"
    assert json.loads(
        (output / definition.name / "cells" / first_id / "result.json").read_text()
    ) == first_artifact
    after = replay_journal(resumed.journal_path)
    # First cell: one succeeded + one skipped. Second cell: one succeeded.
    assert _transition_ids(after.records, {"succeeded", "skipped"}) == [
        first_id,
        first_id,
        second_id,
    ]


def test_success_is_skipped_only_after_checksum_and_fingerprint_match(
    tmp_path: Path,
) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    first = run_matrix(config_path, output)
    cell_id = first.definition.cells[0].cell_id()
    artifact = output / first.definition.name / "cells" / cell_id / "result.json"
    original = artifact.read_bytes()

    second = run_matrix(config_path, output)
    assert second.statuses[cell_id].state is CellState.SKIPPED
    assert second.aggregate["cells"][0]["disposition"] == "skipped"

    artifact.write_bytes(original + b"\n")
    stale = run_matrix(config_path, output)
    assert stale.statuses[cell_id].state is CellState.SUCCEEDED
    assert stale.statuses[cell_id].retry_count >= 1
    assert stale.statuses[cell_id].artifact_checksum == sha256_hex(artifact.read_bytes())


def test_fingerprint_mismatch_requeues_successful_cell(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    result = run_matrix(config_path, output)
    journal_path = result.journal_path
    replay = replay_journal(journal_path)
    rewritten: list[dict] = []
    for record in replay.records:
        if record.get("kind") == "transition" and record.get("state") == "succeeded":
            record = dict(record)
            record["fingerprint"] = "0" * 64
        rewritten.append(record)
    journal_path.write_bytes(b"".join(encode_record(record) for record in rewritten))

    resumed = run_matrix(config_path, output)
    cell_id = result.definition.cells[0].cell_id()
    assert resumed.statuses[cell_id].state is CellState.SUCCEEDED
    assert resumed.statuses[cell_id].fingerprint == result.definition.cells[0].fingerprint()


@pytest.mark.parametrize(
    "point,state",
    [
        (CommitPoint.JOURNAL_WRITE, CellState.RUNNING),
        (CommitPoint.RESULT_COMMIT, None),
        (CommitPoint.JOURNAL_WRITE, CellState.SUCCEEDED),
        (CommitPoint.AGGREGATE_UPDATE, None),
    ],
)
def test_interrupt_at_documented_commit_points(
    tmp_path: Path,
    point: CommitPoint,
    state: CellState | None,
) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    definition = load_matrix_config(config_path)
    cell_id = definition.cells[0].cell_id()
    output = tmp_path / "out"
    crash_cell = None if point is CommitPoint.AGGREGATE_UPDATE else cell_id
    with pytest.raises(SimulatedInterrupt) as info:
        run_matrix(
            config_path,
            output,
            hooks=MatrixHooks(
                crash=CrashPlan(point=point, cell_id=crash_cell, state=state)
            ),
        )
    assert info.value.point is point
    current = output / definition.name / "cells" / cell_id / "result.json"
    if point is CommitPoint.RESULT_COMMIT:
        assert not current.exists()
        assert not list(current.parent.iterdir())
    if state is CellState.SUCCEEDED:
        assert current.is_file()

    resumed = run_matrix(config_path, output)
    assert len(resumed.aggregate["cells"]) == 1
    cell = resumed.aggregate["cells"][0]
    assert cell["cell_id"] == cell_id
    assert cell["disposition"] in {"succeeded", "skipped"}
    artifact = output / definition.name / "cells" / cell_id / "result.json"
    assert artifact.is_file()
    if point is CommitPoint.AGGREGATE_UPDATE:
        assert cell["disposition"] == "skipped"
        assert cell["retry_count"] == 0
    else:
        # Interrupted before a durable succeeded record: requeued, then completed.
        assert cell["attempt"] >= 1


def test_failed_cells_follow_retry_policy(tmp_path: Path) -> None:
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
    assert first.aggregate["cells"][0]["retry_count"] == 0
    assert first.aggregate["cells"][0]["disposition"] == "failed"

    kept = run_matrix(
        config_path,
        output,
        retry=RetryPolicy(retry_failed=False, max_attempts=1),
    )
    assert kept.statuses[cell_id].state is CellState.FAILED

    retried = run_matrix(
        config_path,
        output,
        retry=RetryPolicy(retry_failed=True, max_attempts=2),
    )
    assert retried.statuses[cell_id].state is CellState.SUCCEEDED
    assert retried.aggregate["cells"][0]["retry_count"] == 1
    assert retried.aggregate["cells"][0]["disposition"] == "succeeded"


def test_sample_matrix_resume_round_trip(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    config_path = repo / "configs" / "matrix.sample.json"
    output = tmp_path / "reports"
    first = run_matrix(config_path, output)
    assert len(first.definition.cells) == 4
    assert all(status.state is CellState.SUCCEEDED for status in first.statuses.values())
    second = run_matrix(config_path, output)
    assert all(status.state is CellState.SKIPPED for status in second.statuses.values())
    assert second.aggregate["counts"]["skipped"] == 4
    ids = [cell["cell_id"] for cell in second.aggregate["cells"]]
    assert len(ids) == len(set(ids))
    for cell in second.aggregate["cells"]:
        assert cell["retry_count"] == 0
        assert cell["disposition"] == "skipped"


def test_aggregate_exposes_retry_count_and_disposition(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path)
    definition = load_matrix_config(config_path)
    second_id = definition.cells[1].cell_id()
    output = tmp_path / "out"
    with pytest.raises(SimulatedInterrupt):
        run_matrix(
            config_path,
            output,
            hooks=MatrixHooks(
                crash=CrashPlan(
                    point=CommitPoint.RESULT_COMMIT,
                    cell_id=second_id,
                )
            ),
        )
    resumed = run_matrix(config_path, output)
    by_id = {cell["cell_id"]: cell for cell in resumed.aggregate["cells"]}
    assert by_id[definition.cells[0].cell_id()]["disposition"] == "skipped"
    assert by_id[second_id]["disposition"] == "succeeded"
    assert by_id[second_id]["retry_count"] == 1
    assert "retry_count" in resumed.aggregate["cells"][0]
    assert "disposition" in resumed.aggregate["cells"][0]


def test_distinct_dataset_identity_fields_load_separately(tmp_path: Path) -> None:
    dataset_path = tmp_path / "data.jsonl"
    dataset_path.write_text(
        json.dumps({"prompt": "one", "reference": "a"})
        + "\n"
        + json.dumps({"prompt": "two", "reference": "b"})
        + "\n",
        encoding="utf-8",
    )
    config = {
        "matrix_name": "caps",
        "config_revision": "rev1",
        "seed": 7,
        "retry": {"retry_failed": False, "max_attempts": 1},
        "models": [{"backend": "mock", "name": "toy-alpha", "revision": "r1"}],
        "quantization": ["fp16"],
        "datasets": [
            {
                "name": "smoke",
                "source": "jsonl",
                "path": str(dataset_path),
                "split": "validation",
                "max_samples": 1,
            },
            {
                "name": "smoke",
                "source": "jsonl",
                "path": str(dataset_path),
                "split": "validation",
                "max_samples": 2,
            },
        ],
    }
    config_path = tmp_path / "matrix.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "out"
    result = run_matrix(config_path, output)
    counts = []
    for cell in result.definition.cells:
        artifact = json.loads(
            (output / result.definition.name / "cells" / cell.cell_id() / "result.json").read_text(
                encoding="utf-8"
            )
        )
        counts.append(artifact["sample_count"])
    assert sorted(counts) == [1, 2]


def test_moved_matrix_reuses_only_unchanged_relative_dataset(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "data.jsonl").write_text(
        json.dumps({"prompt": "L", "reference": "one"}) + "\n", encoding="utf-8"
    )
    (right / "data.jsonl").write_text(
        json.dumps({"prompt": "R", "reference": "two"}) + "\n", encoding="utf-8"
    )
    raw = {
        "matrix_name": "resolved",
        "config_revision": "rev1",
        "seed": 1,
        "models": [{"backend": "mock", "name": "toy", "revision": "r1"}],
        "quantization": ["fp16"],
        "datasets": [
            {
                "name": "smoke",
                "source": "jsonl",
                "path": "data.jsonl",
                "split": "validation",
                "max_samples": 1,
            }
        ],
    }
    left_cfg = left / "matrix.json"
    right_cfg = right / "matrix.json"
    left_cfg.write_text(json.dumps(raw), encoding="utf-8")
    right_cfg.write_text(json.dumps(raw), encoding="utf-8")
    left_id = load_matrix_config(left_cfg).cells[0].cell_id()
    right_id = load_matrix_config(right_cfg).cells[0].cell_id()
    assert left_id == right_id
    output = tmp_path / "out"
    run_matrix(left_cfg, output)
    # Same relative name but different bytes must execute again.
    changed = run_matrix(right_cfg, output)
    assert changed.statuses[right_id].state is CellState.SUCCEEDED
    assert changed.statuses[right_id].retry_count == 1
    (left / "data.jsonl").write_bytes((right / "data.jsonl").read_bytes())
    moved = run_matrix(left_cfg, output)
    assert moved.statuses[left_id].state is CellState.SKIPPED


def test_changed_dataset_bytes_requeue_successful_cell(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    first = run_matrix(config_path, output)
    cell_id = first.definition.cells[0].cell_id()
    dataset = Path(first.definition.cells[0].dataset.path or "")
    dataset.write_text(
        json.dumps({"prompt": "changed", "reference": "now"}) + "\n", encoding="utf-8"
    )
    resumed = run_matrix(config_path, output)
    assert resumed.statuses[cell_id].state is CellState.SUCCEEDED
    assert resumed.statuses[cell_id].retry_count >= 1


def test_skip_does_not_load_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    run_matrix(config_path, output)

    def boom(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("dataset loader must not run when cells are skipped")

    monkeypatch.setattr("benchmarks.matrix_session.default_dataset_registry", boom)
    second = run_matrix(config_path, output)
    assert all(status.state is CellState.SKIPPED for status in second.statuses.values())


def test_unreadable_result_retries_only_that_cell(tmp_path: Path, monkeypatch) -> None:
    from benchmarks import matrix_session

    config = write_matrix_config(tmp_path)
    output = tmp_path / "out"
    first = run_matrix(config, output)
    affected, other = (cell.cell_id() for cell in first.definition.cells)
    original = matrix_session._file_checksum

    def unreadable(path):
        if path == Path(first.statuses[affected].artifact_path):
            raise PermissionError
        return original(path)

    monkeypatch.setattr(matrix_session, "_file_checksum", unreadable)
    resumed = run_matrix(config, output)
    assert resumed.statuses[affected].state is CellState.SUCCEEDED
    assert resumed.statuses[other].state is CellState.SKIPPED


def test_invalidation_error_fails_only_the_affected_cell(tmp_path: Path) -> None:
    config = write_matrix_config(tmp_path)
    output = tmp_path / "out"
    first = run_matrix(config, output)
    damaged, other = (cell.cell_id() for cell in first.definition.cells)
    artifact = Path(first.statuses[damaged].artifact_path)
    artifact.unlink()
    artifact.mkdir()
    resumed = run_matrix(config, output)
    assert artifact.is_dir()
    assert resumed.statuses[damaged].state is CellState.FAILED
    assert resumed.statuses[damaged].artifact_path is None
    assert resumed.statuses[other].state is CellState.SKIPPED
    assert json.loads(resumed.aggregate_path.read_bytes())["cells"][0]["disposition"] == "failed"


def test_failed_retry_removes_only_the_invalidated_result(tmp_path: Path) -> None:
    config = write_matrix_config(tmp_path, quantization=["fp16"], extra_datasets=1)
    output = tmp_path / "out"
    first = run_matrix(config, output)
    removed, retained = (cell.cell_id() for cell in first.definition.cells)
    previous = Path(first.statuses[removed].artifact_path)
    unaffected = Path(first.statuses[retained].artifact_path)
    saved = unaffected.read_bytes()
    (tmp_path / "data.jsonl").unlink()
    resumed = run_matrix(config, output)
    assert resumed.statuses[removed].state is CellState.FAILED
    assert not previous.exists()
    assert resumed.statuses[retained].state is CellState.SKIPPED
    assert unaffected.read_bytes() == saved


def test_failed_replay_clears_stale_checksum(tmp_path: Path) -> None:
    config_path = write_matrix_config(tmp_path, quantization=["fp16"])
    output = tmp_path / "out"
    first = run_matrix(config_path, output)
    cell_id = first.definition.cells[0].cell_id()
    artifact = output / first.definition.name / "cells" / cell_id / "result.json"
    artifact.write_bytes(artifact.read_bytes() + b"\n")
    failed = run_matrix(
        config_path,
        output,
        retry=RetryPolicy(retry_failed=False, max_attempts=1),
        hooks=MatrixHooks(fail_on_attempt={cell_id: 2}),
    )
    assert failed.statuses[cell_id].state is CellState.FAILED
    assert failed.statuses[cell_id].artifact_checksum is None
    assert not artifact.exists()
