"""Journal replay, cell execution, and aggregate writes for a matrix session."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Never

from benchmarks.dataset_support import is_language_modeling
from benchmarks.datasets import DatasetSpec, LoadedDataset, default_dataset_registry
from benchmarks.journal import CellState, CommitPoint, JOURNAL_SCHEMA, ResumeJournal
from magere_eval.jsonio import json_safe, staged_file
from benchmarks.matrix import (
    CellIdentity,
    IncompatibleMatrixError,
    MatrixDefinition,
    MatrixError,
    RetryPolicy,
    assert_compatible,
    canonical_dumps,
    inputs_checksum,
    sha256_hex,
)
from benchmarks.matrix_replay import (
    TransitionFields,
    aggregate_payload,
    apply_transition,
    journal_header,
    journaled_cell_ids,
    statuses_from_records,
    transition_record,
)
from benchmarks.matrix_types import (
    Action,
    CellStatus,
    MatrixHooks,
    SimulatedInterrupt,
)
from benchmarks.metrics import MetricsAccumulator
from benchmarks.models import (
    build_model_adapter,
    default_quantization_registry,
    scoped_seed,
)
from benchmarks.wikitext.scoring import language_model_corpus_prediction


@dataclass(frozen=True)
class SessionContext:
    definition: MatrixDefinition
    policy: RetryPolicy
    hooks: MatrixHooks
    matrix_dir: Path
    journal: ResumeJournal
    config_dir: Path
    aggregate_path: Path
    local_checksums: dict[str, str | None] = field(default_factory=dict)

    def check_input(self, spec: DatasetSpec, digest: str | None) -> None:
        if not spec.has_local_input or spec.path is None:
            return
        if self.local_checksums.setdefault(spec.path, digest) != digest:
            raise MatrixError(f"dataset changed during evaluation: {spec.name}")


def cell_artifact_path(output_dir: Path, cell_id: str) -> Path:
    directory = output_dir / "cells" / cell_id
    if directory.parent.is_symlink() or directory.is_symlink():
        raise MatrixError(f"cell output directory contains a symlink: {directory}")
    return directory / "result.json"


def _file_checksum(path: Path) -> str:
    return sha256_hex(path.read_bytes())


@contextmanager
def _staged_json(path: Path, payload: Mapping[str, Any]) -> Iterator[Path]:
    with staged_file(path.parent) as tmp:
        json.dump(json_safe(dict(payload)), tmp, indent=2, sort_keys=True, allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        yield Path(tmp.name)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with _staged_json(path, payload) as staged:
        os.replace(staged, path)


def artifact_is_valid(status: CellStatus, output_dir: Path) -> bool:
    """A success may be skipped only when checksum and fingerprint both match."""

    if status.artifact_checksum is None or status.fingerprint is None:
        return False
    if status.fingerprint != status.identity.fingerprint():
        return False
    # Only an explicit file can be revalidated without resolving a branch or a fallback.
    if not status.identity.dataset.has_local_input or status.inputs_checksum is None:
        return False
    try:
        current_checksum = inputs_checksum(status.identity.dataset)
    except OSError:
        # Let the normal cell attempt record a persistent input error.
        return False
    if status.inputs_checksum != current_checksum:
        return False
    path = cell_artifact_path(output_dir, status.identity.cell_id())
    return _matches_result(path, status.artifact_checksum)


def _matches_result(path: Path, expected: str) -> bool:
    try:
        return path.is_file(follow_symlinks=False) and _file_checksum(path) == expected
    except OSError:
        return False


def decide_action(status: CellStatus, policy: RetryPolicy, output_dir: Path) -> Action:
    state = status.state
    if state in {CellState.PENDING, CellState.RUNNING}:
        return Action.RUN
    if state is CellState.FAILED:
        return Action.RUN if policy.allows_retry(status.attempt) else Action.KEEP
    if state not in {CellState.SUCCEEDED, CellState.SKIPPED}:
        never: Never = state
        raise MatrixError(f"unhandled cell state: {never}")
    if artifact_is_valid(status, output_dir):
        return Action.SKIP if state is CellState.SUCCEEDED else Action.KEEP
    return Action.RUN


def resolve_dataset(spec: DatasetSpec, base_path: Path) -> DatasetSpec:
    if not spec.path:
        return spec
    path = Path(spec.path)
    if path.is_absolute():
        return spec
    return replace(spec, path=str((base_path / path).resolve()))


def execute_cell(
    identity: CellIdentity,
    dataset: LoadedDataset,
) -> dict[str, Any]:
    registry = default_quantization_registry()
    profile = registry.get(identity.quantization)
    adapter = build_model_adapter(identity.model, profile)
    scoped = scoped_seed(
        identity.seed,
        identity.model.name,
        identity.quantization,
        dataset.spec.name,
    )
    rng = random.Random(scoped)  # nosec B311: deterministic eval RNG, not crypto
    accumulator = MetricsAccumulator()
    language_modeling = is_language_modeling(dataset)
    if language_modeling and dataset.records:
        prediction = language_model_corpus_prediction(adapter, dataset.records)
        accumulator.add_corpus(prediction, len(dataset.records))
    else:
        for record in dataset.records:
            prediction = adapter.predict(record, rng)
            accumulator.add(record, prediction)
    metrics = accumulator.adapter_summary(profile, adapter.execution_kind)
    return {
        "cell_id": identity.cell_id(),
        "fingerprint": identity.fingerprint(),
        "identity": identity.to_canonical_dict(),
        "metrics": asdict(metrics),
        "model": {
            "backend": identity.model.backend,
            "name": identity.model.name,
            "revision": identity.model.revision,
        },
        "quantization": identity.quantization,
        "dataset": dataset.spec.name,
        "sample_count": len(dataset.records),
        "seed": identity.seed,
        "split": dataset.spec.split,
    }


def _loaded_checksum(dataset: LoadedDataset) -> str:
    """Identify the rows scored, independently of whether the Hub cache was hit."""
    meta = dataset.metadata
    origin = (
        meta.get("hf_id"),
        meta.get("hf_subset"),
        dataset.spec.split,
        meta.get("resolved_revision"),
        bool(meta.get("fallback")),
    )
    digest = hashlib.sha256(canonical_dumps(origin).encode())
    for row in dataset.records:
        digest.update(canonical_dumps(row.to_payload()).encode())
    return digest.hexdigest()


def _dataset_for(
    identity: CellIdentity,
    loaded: dict[DatasetSpec, tuple[LoadedDataset, str | None]],
    base_path: Path,
) -> tuple[LoadedDataset, str | None]:
    spec = identity.dataset
    cached = loaded.get(spec)
    if cached is not None:
        return cached
    try:
        resolved = resolve_dataset(spec, base_path)
        digest = inputs_checksum(resolved) if resolved.has_local_input else None
        dataset = default_dataset_registry().loader_for(resolved.source).load(resolved)
        if not resolved.has_local_input:
            digest = _loaded_checksum(dataset)
        loaded[spec] = dataset, digest
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise MatrixError(
            f"dataset {identity.dataset.name}/{identity.dataset.split} was not loaded"
        ) from exc
    return loaded[spec]


def _ensure_journal_header(
    ctx: SessionContext,
    replay_records: tuple[dict[str, Any], ...],
) -> None:
    header = next((record for record in replay_records if record.get("kind") == "header"), None)
    if header is None:
        if replay_records:
            raise IncompatibleMatrixError("journal has transitions but no header")
        ctx.journal.append(journal_header(ctx.definition, ctx.hooks.clock()))
        ctx.hooks.on_commit(CommitPoint.JOURNAL_WRITE, None)
        return
    if header.get("schema") != JOURNAL_SCHEMA:
        raise IncompatibleMatrixError(
            f"unsupported journal schema {header.get('schema')!r}: expected "
            f"{JOURNAL_SCHEMA!r}; the peira rename changed cell identities, so "
            "a journal written under an older schema cannot be resumed — "
            "rerun with --fresh"
        )
    assert_compatible(str(header["definition_fingerprint"]), ctx.definition)


def _journal_pending_cells(
    ctx: SessionContext,
    statuses: dict[str, CellStatus],
    replay_records: tuple[dict[str, Any], ...],
) -> None:
    already_journaled = journaled_cell_ids(replay_records)
    for identity in ctx.definition.cells:
        cell_id = identity.cell_id()
        if cell_id in already_journaled:
            continue
        ts = ctx.hooks.clock()
        ctx.journal.append(transition_record(identity, CellState.PENDING, 0, ts))
        ctx.hooks.on_commit(CommitPoint.JOURNAL_WRITE, cell_id, CellState.PENDING)
        statuses[cell_id].state = CellState.PENDING


def _record_skip(ctx: SessionContext, identity: CellIdentity, status: CellStatus) -> None:
    ts = ctx.hooks.clock()
    ctx.journal.append(
        transition_record(
            identity,
            CellState.SKIPPED,
            status.attempt,
            ts,
            TransitionFields(
                artifact_checksum=status.artifact_checksum,
                fingerprint=status.fingerprint,
                artifact_path=status.artifact_path,
                input_digest=status.inputs_checksum,
            ),
        )
    )
    ctx.hooks.on_commit(CommitPoint.JOURNAL_WRITE, identity.cell_id(), CellState.SKIPPED)
    apply_transition(
        status,
        {
            "state": CellState.SKIPPED.value,
            "attempt": status.attempt,
            "artifact_checksum": status.artifact_checksum,
            "fingerprint": status.fingerprint,
            "artifact_path": status.artifact_path,
            "inputs_checksum": status.inputs_checksum,
            "ts": ts,
        },
    )


def _fail_cell(
    ctx: SessionContext,
    identity: CellIdentity,
    status: CellStatus,
    attempt: int,
    error: str,
) -> None:
    ts = ctx.hooks.clock()
    ctx.journal.append(
        transition_record(
            identity,
            CellState.FAILED,
            attempt,
            ts,
            TransitionFields(fingerprint=identity.fingerprint(), error=error),
        )
    )
    ctx.hooks.on_commit(CommitPoint.JOURNAL_WRITE, identity.cell_id(), CellState.FAILED)
    apply_transition(
        status,
        {"state": CellState.FAILED.value, "attempt": attempt, "error": error, "ts": ts},
    )


def _succeed_cell(
    ctx: SessionContext,
    identity: CellIdentity,
    status: CellStatus,
    attempt: int,
    artifact: Path,
    digest: str | None,
    staged: Path,
) -> None:
    checksum = _file_checksum(staged)
    ts = ctx.hooks.clock()
    ctx.journal.append(
        transition_record(
            identity,
            CellState.SUCCEEDED,
            attempt,
            ts,
            TransitionFields(
                artifact_checksum=checksum,
                fingerprint=identity.fingerprint(),
                artifact_path=str(artifact),
                input_digest=digest,
            ),
        )
    )
    # Readers only see committed results. A crash before rename forces a retry on resume.
    os.replace(staged, artifact)
    ctx.hooks.on_commit(CommitPoint.JOURNAL_WRITE, identity.cell_id(), CellState.SUCCEEDED)
    apply_transition(
        status,
        {
            "state": CellState.SUCCEEDED.value,
            "attempt": attempt,
            "artifact_checksum": checksum,
            "fingerprint": identity.fingerprint(),
            "artifact_path": str(artifact),
            "inputs_checksum": digest,
            "ts": ts,
        },
    )


def _run_cell(
    ctx: SessionContext,
    identity: CellIdentity,
    status: CellStatus,
    loaded: dict[DatasetSpec, tuple[LoadedDataset, str | None]],
) -> None:
    cell_id = identity.cell_id()
    attempt = status.attempt + 1
    artifact = cell_artifact_path(ctx.matrix_dir, cell_id)
    running = transition_record(identity, CellState.RUNNING, attempt, ctx.hooks.clock())
    ctx.journal.append(running)
    apply_transition(status, running)
    try:
        artifact.unlink(missing_ok=True)
        ctx.hooks.on_commit(CommitPoint.JOURNAL_WRITE, cell_id, CellState.RUNNING)
        if cell_id in ctx.hooks.fail_cell_ids or attempt == ctx.hooks.fail_on_attempt.get(cell_id):
            raise RuntimeError("injected cell failure")
        dataset, digest = _dataset_for(identity, loaded, ctx.config_dir)
        ctx.check_input(identity.dataset, digest)
        payload = execute_cell(identity, dataset)
        if not identity.dataset.has_local_input:
            payload.update(
                dataset_load_source=dataset.metadata.get("source"),
                dataset_hf_id=dataset.metadata.get("hf_id"),
                dataset_hf_subset=dataset.metadata.get("hf_subset"),
                dataset_resolved_revision=dataset.metadata.get("resolved_revision"),
                dataset_fallback=bool(dataset.metadata.get("fallback")),
                dataset_stale=bool(dataset.metadata.get("stale")),
                inputs_checksum=digest,
            )
        elif inputs_checksum(identity.dataset) != digest:
            raise MatrixError("dataset changed during evaluation")
        with _staged_json(artifact, payload) as staged:
            ctx.hooks.on_commit(CommitPoint.RESULT_COMMIT, cell_id)
            _succeed_cell(ctx, identity, status, attempt, artifact, digest, staged)
    except SimulatedInterrupt:
        raise
    except Exception as exc:
        _fail_cell(ctx, identity, status, attempt, str(exc))


def _process_cell(
    ctx: SessionContext,
    identity: CellIdentity,
    status: CellStatus,
    loaded: dict[DatasetSpec, tuple[LoadedDataset, str | None]],
) -> None:
    action = decide_action(status, ctx.policy, ctx.matrix_dir)
    if action is not Action.RUN and status.state is not CellState.FAILED:
        ctx.check_input(identity.dataset, status.inputs_checksum)
        status.artifact_path = str(cell_artifact_path(ctx.matrix_dir, identity.cell_id()))
    if action is Action.KEEP:
        return
    if action is Action.SKIP:
        _record_skip(ctx, identity, status)
        return
    if action is Action.RUN:
        # Invalidate the shared report before committing an attempt or removing its result.
        ctx.aggregate_path.unlink(missing_ok=True)
        _run_cell(ctx, identity, status, loaded)
        return
    never: Never = action
    raise MatrixError(f"unhandled resume action: {never}")


def execute_session(
    ctx: SessionContext,
    replay_records: tuple[dict[str, Any], ...],
    truncated_tail: bool,
) -> tuple[dict[str, CellStatus], dict[str, Any]]:
    _ensure_journal_header(ctx, replay_records)
    statuses = statuses_from_records(ctx.definition, replay_records)
    loaded: dict[DatasetSpec, tuple[LoadedDataset, str | None]] = {}
    _journal_pending_cells(ctx, statuses, replay_records)
    for identity in ctx.definition.cells:
        _process_cell(ctx, identity, statuses[identity.cell_id()], loaded)
    aggregate = aggregate_payload(ctx.definition, statuses, truncated_tail)
    _atomic_write_json(ctx.aggregate_path, aggregate)
    ctx.hooks.on_commit(CommitPoint.AGGREGATE_UPDATE, None)
    return statuses, aggregate
