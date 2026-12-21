"""Input validation, portability and evidence boundaries for both matrix runners."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.dataset_types import DatasetRecord, DatasetSpec, LoadedDataset
from benchmarks.journal import CellState, JournalError, ResumeJournal, encode_record
from benchmarks.matrix import CellIdentity, MatrixError, RetryPolicy, inputs_checksum
from benchmarks.matrix_runner import MatrixHooks, run_matrix
from benchmarks.matrix_session import execute_cell
from benchmarks.models import ModelSpec, Prediction, default_quantization_registry
from benchmarks.runner import _EvalContext, _evaluate_dataset
from benchmarks.telemetry import collect_telemetry_snapshot
from magere_eval.evidence import ExecutionKind
from magere_eval.matrix import CellOutcome, load_experiment_matrix
from magere_eval.matrix_reports import _render_markdown, write_matrix_reports
from magere_eval.matrix_runner import build_matrix_report
from scripts.run_matrix import main
from tests.journal_fixtures import write_matrix_config
from tests.matrix_fixtures import RecordingExecutor, make_runner, mini_config


def test_journal_dataset_revision_identifies_inputs() -> None:
    dataset = DatasetSpec(name="wiki", source="hf", hf_id="owner/data", revision="a" * 40)
    cell = CellIdentity(ModelSpec("mock", "m"), "fp16", dataset, 42, "v1")
    other = replace(cell, dataset=replace(dataset, revision="b" * 40))
    assert cell.fingerprint() != other.fingerprint()
    assert inputs_checksum(dataset) != inputs_checksum(other.dataset)


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_retry_failed_requires_a_json_boolean(value) -> None:
    with pytest.raises(MatrixError, match="boolean"):
        RetryPolicy.from_dict({"retry_failed": value})


@pytest.mark.parametrize("content", [None, "{broken"])
def test_cli_reports_unreadable_matrix(tmp_path, capsys, content) -> None:
    config = tmp_path / "matrix.json"
    if content is not None:
        config.write_text(content, encoding="utf-8")
    assert main(["--config", str(config)]) == 1
    assert capsys.readouterr().err.startswith("matrix failed:")


def test_journal_preserves_records_after_corruption_and_releases_lock(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    later = encode_record({"kind": "transition", "state": "succeeded"})
    data = encode_record({"kind": "header"}) + b"broken\n" + later
    path.write_bytes(data)
    journal = ResumeJournal(path)
    with pytest.raises(JournalError, match="before end"):
        journal.open()
    assert path.read_bytes() == data
    other = ResumeJournal(path)
    with pytest.raises(JournalError, match="before end"):
        other.open()


def test_skipped_control_binds_journal_input(tmp_path: Path) -> None:
    path = write_matrix_config(tmp_path)
    output = tmp_path / "journal"
    first = run_matrix(path, output)
    control, trial = (cell.cell_id() for cell in first.definition.cells)
    Path(first.statuses[trial].artifact_path).unlink()

    class EditAfterSkip(MatrixHooks):
        def on_commit(self, point, cell_id=None, state=None):
            if state == CellState.SKIPPED:
                (tmp_path / "data.jsonl").write_text('{"prompt":"edited","reference":"x"}')

    resumed = run_matrix(path, output, hooks=EditAfterSkip())
    assert resumed.statuses[control].state == CellState.SKIPPED
    assert resumed.statuses[trial].state == CellState.FAILED
    assert "dataset changed" in resumed.statuses[trial].error


def test_journal_rebases_skipped_and_kept_paths(tmp_path: Path) -> None:
    config = write_matrix_config(tmp_path)
    output = tmp_path / "out"
    run_matrix(config, output)
    for name in ("moved", "moved-again"):
        output = output.rename(tmp_path / name)
        for status in run_matrix(config, output).statuses.values():
            assert status.state == CellState.SKIPPED
            assert Path(status.artifact_path).is_relative_to(output)
            assert Path(status.artifact_path).is_file()


def test_classic_resume_after_moving_config_and_dataset(tmp_path: Path) -> None:
    output = tmp_path / "out"
    for name in ("a", "b"):
        base = tmp_path / name
        base.mkdir()
        matrix = load_experiment_matrix(mini_config(base))
        executor = RecordingExecutor()
        make_runner(matrix, output, executor=executor).run()
        assert bool(executor.calls) == (name == "a")


def test_fail_fast_verifies_completed_inputs_before_reuse(tmp_path: Path) -> None:
    later = tmp_path / "later.jsonl"
    later.write_text('{"prompt":"later","reference":"x"}')
    config = mini_config(tmp_path, extra={"datasets": [
        {"name": "first", "source": "jsonl", "path": "data.jsonl"},
        {"name": "later", "source": "jsonl", "path": later.name},
    ]})
    matrix = load_experiment_matrix(config)
    output = tmp_path / "out"
    fail = frozenset({matrix.cells[0].cell_id})
    make_runner(matrix, output, RecordingExecutor(fail)).run()

    class EditLaterInput(RecordingExecutor):
        def run_cell(self, cell, **kwargs):
            later.write_bytes(b"changed")
            return super().run_cell(cell, **kwargs)

    with pytest.raises(ValueError, match="dataset changed"):
        make_runner(matrix, output, EditLaterInput(fail), fail_fast=True).run()


def test_missing_baseline_warns_and_allows_single_profile(tmp_path: Path) -> None:
    config = mini_config(tmp_path, quantization=["awq"])
    with pytest.warns(UserWarning, match="no fp16 baseline"):
        matrix = load_experiment_matrix(config)
    assert {cell.quantization for cell in matrix.cells} == {"awq"}


def test_failed_and_skipped_cells_have_csv_rows_and_escaped_headers(tmp_path: Path) -> None:
    matrix = load_experiment_matrix(mini_config(tmp_path))
    outcomes = [CellOutcome.failed(matrix.cells[0], "error"), CellOutcome.skipped(matrix.cells[1])]
    report = build_matrix_report(matrix, outcomes, run_id="failed")
    stale = tmp_path / "csv" / "failed.matrix-family.csv"
    stale.parent.mkdir()
    stale.write_text("obsolete")

    paths = write_matrix_reports(report, tmp_path, ["csv", "json", "markdown"])
    csv = paths["csv"].read_text(encoding="utf-8")
    assert "failed" in csv and "skipped" in csv
    assert not stale.exists()
    assert report.completed == 0
    text = "bad\n<script>\x60[link](url)"
    markdown = _render_markdown(replace(report, matrix_name=text, run_id=text, baseline_quantization=text))
    assert "<script>" not in markdown and "[link]" not in markdown and "\x60" not in markdown
    assert markdown.count("&lt;script&gt;") == 3


def test_non_mock_score_has_no_synthetic_timings_or_vram(monkeypatch) -> None:
    class Adapter:
        spec = ModelSpec("measured", "toy")
        execution_kind = ExecutionKind.MEASURED

        def predict(self, record, rng):
            return Prediction("answer", -1.0, 1)

    dataset = LoadedDataset(
        spec=DatasetSpec(name="toy"), records=[DatasetRecord(prompt="q", reference="answer")],
        metadata={},
    )
    adapter = Adapter()
    profile = default_quantization_registry().get("fp16")
    ctx = _EvalContext(seed=1, telemetry=collect_telemetry_snapshot())
    result = _evaluate_dataset(adapter, profile, dataset, ctx)
    assert result.metrics.accuracy == 1.0
    assert result.metrics.perplexity is None
    assert result.metrics.throughput is result.metrics.latency_ms is result.metrics.vram_gb is None

    monkeypatch.setattr("benchmarks.matrix_session.build_model_adapter", lambda *_: adapter)
    identity = CellIdentity(adapter.spec, "fp16", dataset.spec, 1, "v1")
    metrics = execute_cell(identity, dataset)["metrics"]
    assert metrics["accuracy"] == 1.0
    assert metrics["perplexity"] is None
    assert metrics["throughput"] is metrics["latency_ms"] is metrics["vram_gb"] is None


def test_classic_json_without_version_preserves_filters(tmp_path) -> None:
    path = mini_config(tmp_path, extra={"select": {"models": ["zaya-1"]}})
    config = json.loads(path.read_bytes())
    del config["matrix_version"], config["baseline_quantization"]
    path.write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / "reports"
    assert main(["--config", str(path), "--output-dir", str(out), "--run-id", "selected"]) == 0
    rows = json.loads((out / "json" / "selected.matrix.json").read_bytes())["cells"]
    assert {row["model"] for row in rows} == {"zaya-1"}


def test_different_revisions_never_share_a_baseline(tmp_path) -> None:
    models = [
        {"name": "m", "revision": "r1", "family": "f", "quantization": ["fp16"]},
        {"name": "m", "revision": "r2", "family": "f", "quantization": ["awq"]},
    ]
    with pytest.warns(UserWarning, match="no fp16 baseline"):
        matrix = load_experiment_matrix(mini_config(tmp_path, models=models))
    report = make_runner(matrix, tmp_path, executor=RecordingExecutor()).run()
    treatment = next(row for row in report.cells if row["quantization"] == "awq")
    assert treatment["relative_accuracy_drop"] is None
    assert treatment["compression_ratio"] is None


def test_resume_requires_requested_reports_and_a_safe_run_id(tmp_path) -> None:
    matrix = load_experiment_matrix(mini_config(tmp_path, quantization=["fp16"]))
    out = tmp_path / "reports"
    with pytest.raises(ValueError, match="run id"):
        make_runner(matrix, out, run_id="../unsafe").run()
    assert not out.exists()
    make_runner(matrix, out, formats=["json"]).run()
    make_runner(matrix, out, formats=["csv"]).run()
    assert len(list((out / "cells").glob("*/csv/*.csv"))) == len(matrix.cells)


@pytest.mark.parametrize("fmt", ["json", "csv"])
def test_resume_recomputes_a_truncated_cell_report(tmp_path, fmt) -> None:
    matrix = load_experiment_matrix(mini_config(tmp_path, quantization=["fp16"]))
    out = tmp_path / "reports"
    first = make_runner(matrix, out, formats=[fmt]).run().cells[0]
    folder = out / "cells" / first["cell_id"] / fmt
    (folder / f"{first['run_id']}.{fmt}").write_bytes(b"truncated")
    second = make_runner(matrix, out, formats=[fmt]).run().cells[0]
    assert second["status"] == "completed" and second["run_id"] != first["run_id"]
    assert make_runner(matrix, out, formats=[fmt]).run().cells[0]["run_id"] == second["run_id"]


def test_journal_rejects_changed_bytes_during_scoring(tmp_path, monkeypatch) -> None:
    from benchmarks.matrix_runner import run_matrix
    from tests.journal_fixtures import write_matrix_config

    config = write_matrix_config(tmp_path)

    def edit_input(identity, dataset):
        Path(identity.dataset.path).write_bytes(b"changed")
        return execute_cell(identity, dataset)

    monkeypatch.setattr("benchmarks.matrix_session.execute_cell", edit_input)
    result = run_matrix(config, tmp_path / "reports")
    assert result.aggregate["counts"]["failed"] == 2
    assert result.aggregate["counts"]["succeeded"] == 0


def test_hub_results_are_rechecked_on_resume(tmp_path, monkeypatch) -> None:
    from benchmarks.matrix_runner import run_matrix
    from tests.journal_fixtures import write_matrix_config

    snapshots = [
        ("jsonl", "local", True, "fixture"),
        ("hf", "a" * 40, False, "fixture"),
        ("hf", "b" * 40, False, "fixture"),
        ("hf_cache", "b" * 40, False, "fixture"),
        ("hf", "b" * 40, False, "changed"),
    ]
    pending = iter(snapshots)

    def load(spec, **kwargs):
        source, revision, fallback, prompt = next(pending)
        metadata = {"source": source, "resolved_revision": revision,
                    "fallback": fallback, "stale": source == "hf_cache"}
        if not fallback:
            metadata.update(hf_id="owner/toy", hf_subset="subset")
        return [DatasetRecord(prompt, "a")], metadata

    monkeypatch.setattr("benchmarks.dataset_support.load_with_fallback", load)
    config = write_matrix_config(tmp_path, quantization=["fp16"])
    raw = json.loads(config.read_bytes())
    raw["datasets"] = [{"name": "lambada", "source": "lambada", "revision": "main"}]
    config.write_text(json.dumps(raw))
    digests = []
    for source, revision, fallback, _ in snapshots:
        result = run_matrix(config, tmp_path / "reports")
        assert result.aggregate["counts"]["succeeded"] == 1
        (status,) = result.statuses.values()
        artifact = json.loads(Path(status.artifact_path).read_bytes())
        assert artifact["inputs_checksum"] == status.inputs_checksum
        assert artifact["dataset_load_source"] == source
        assert artifact["dataset_hf_id"] == (None if fallback else "owner/toy")
        assert artifact["dataset_hf_subset"] == (None if fallback else "subset")
        assert artifact["dataset_resolved_revision"] == revision
        assert artifact["dataset_fallback"] is fallback
        assert artifact["dataset_stale"] is (source == "hf_cache")
        digests.append(status.inputs_checksum)
    assert digests[2] == digests[3]  # Same snapshot via cache.
    assert len(set(digests)) == 4


def test_classic_reports_distinguish_stale_cache_from_fixture(tmp_path, monkeypatch):
    import csv

    def load(spec, **kwargs):
        return [DatasetRecord("q", "a")], {"source": "hf_cache", "stale": True}

    monkeypatch.setattr("benchmarks.dataset_support.load_with_fallback", load)
    config = mini_config(tmp_path, quantization=["fp16"],
                         extra={"datasets": [{"name": "lambada", "source": "lambada"}]})
    matrix = load_experiment_matrix(config)
    out = tmp_path / "reports"
    cell = make_runner(matrix, out, formats=["json", "csv"]).run().cells[0]
    folder = out / "cells" / cell["cell_id"]
    row = json.loads(next((folder / "json").glob("*.json")).read_bytes())["results"][0]
    assert row["dataset_stale"] is True and row["dataset_fallback"] is False
    with next((folder / "csv").glob("*.csv")).open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["dataset_stale"] == "True" and row["dataset_fallback"] == "False"


def test_journal_minimum_sample_count_changes_identity() -> None:
    spec = DatasetSpec("toy", path="sample.jsonl", min_samples=1)
    cell = CellIdentity(ModelSpec("mock", "m"), "fp16", spec, 42, "v1")
    assert cell.fingerprint() != replace(cell, dataset=replace(spec, min_samples=5)).fingerprint()
