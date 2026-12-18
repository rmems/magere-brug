"""Cross-model experiment matrix orchestration (RM-105)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.dataset_support import catalog_entry, resolve_hf_split
from benchmarks.datasets import DatasetRecord, DatasetSpec
from magere_eval.matrix import (
    CORINTH_CANAL_FAMILIES,
    CellOutcome,
    CellStatus,
    MatrixCell,
    MatrixError,
    MatrixSelection,
    load_experiment_matrix,
    load_matrix_config,
    outcome_to_progress,
)
from scripts.run_matrix import build_parser, main
from tests.matrix_fixtures import (
    REPO_ROOT,
    SAMPLE_JSON,
    SAMPLE_TOML,
    RecordingExecutor,
    make_runner,
    mini_config,
    write_jsonl,
)


def test_sample_json_expands_to_21_corinth_canal_cells() -> None:
    matrix = load_experiment_matrix(SAMPLE_JSON)
    assert len(matrix.cells) == 21
    families = {cell.model.family for cell in matrix.cells}
    assert families == set(CORINTH_CANAL_FAMILIES)
    models = {cell.model.name for cell in matrix.cells}
    assert len(models) == 6
    assert {c.quantization for c in matrix.cells if c.model.family == "zaya"} == {"fp16", "ternary"}
    assert matrix.baseline_quantization == "fp16"


def test_sample_toml_matches_json_lineup() -> None:
    json_matrix = load_experiment_matrix(SAMPLE_JSON)
    toml_matrix = load_experiment_matrix(SAMPLE_TOML)
    json_ids = {cell.cell_id for cell in json_matrix.cells}
    toml_ids = {cell.cell_id for cell in toml_matrix.cells}
    assert json_ids == toml_ids
    assert len(toml_ids) == 21


def test_cartesian_product_models_quants_datasets(tmp_path: Path) -> None:
    dataset_a = tmp_path / "a.jsonl"
    dataset_b = tmp_path / "b.jsonl"
    write_jsonl(dataset_a)
    write_jsonl(dataset_b)
    config_path = tmp_path / "matrix.json"
    payload = {
        "matrix_name": "product",
        "models": [
            {"name": "m1", "family": "olmoe"},
            {"name": "m2", "family": "zaya"},
        ],
        "quantization": ["fp16", "ternary"],
        "datasets": [
            {"name": "lambada", "source": "jsonl", "path": str(dataset_a)},
            {"name": "piqa", "source": "jsonl", "path": str(dataset_b)},
        ],
    }
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    matrix = load_experiment_matrix(config_path)
    assert len(matrix.cells) == 8
    combos = {
        (cell.model.name, cell.quantization, cell.dataset.name) for cell in matrix.cells
    }
    assert ("m1", "fp16", "lambada") in combos
    assert ("m2", "ternary", "piqa") in combos


def test_per_model_and_quant_filtering(tmp_path: Path) -> None:
    path = mini_config(tmp_path)
    selection = MatrixSelection(
        models=frozenset({"olmoe-1b-7b"}),
        quantization=frozenset({"awq"}),
    )
    with pytest.warns(UserWarning, match="olmoe-1b-7b has no fp16 baseline"):
        matrix = load_experiment_matrix(path, extra_select=selection)
    assert len(matrix.cells) == 1
    assert matrix.cells[0].model.name == "olmoe-1b-7b"
    assert matrix.cells[0].quantization == "awq"


def test_family_filter_and_exclude(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        extra={
            "select": {"families": ["olmoe"]},
            "exclude": [{"quantization": "awq"}],
        },
    )
    matrix = load_experiment_matrix(path)
    assert {cell.model.family for cell in matrix.cells} == {"olmoe"}
    assert {cell.quantization for cell in matrix.cells} == {"fp16"}


def test_baseline_warning_uses_only_selected_cells(tmp_path: Path) -> None:
    path = mini_config(tmp_path, extra={"exclude": [{"model": "zaya-1", "quantization": "fp16"}]})
    with pytest.warns(UserWarning, match="zaya-1 has no fp16 baseline for lambada") as caught:
        load_experiment_matrix(path)
    assert len(caught) == 1


def test_empty_selection_raises(tmp_path: Path) -> None:
    path = mini_config(tmp_path)
    with pytest.raises(MatrixError, match="matched no cells"):
        load_experiment_matrix(
            path, extra_select=MatrixSelection(models=frozenset({"missing"}))
        )


def test_unknown_quantization_raises(tmp_path: Path) -> None:
    path = mini_config(tmp_path, quantization=["fp16", "not-a-real-quant"])
    with pytest.raises(MatrixError, match="unknown quantization"):
        load_experiment_matrix(path)


def test_resume_skips_completed_cells(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16", "awq"],
    )
    matrix = load_experiment_matrix(path)
    fail_id = [cell.cell_id for cell in matrix.cells if cell.quantization == "awq"][0]
    output = tmp_path / "out"
    first = RecordingExecutor(fail_on=frozenset({fail_id}))
    report1 = make_runner(
        matrix,
        output,
        executor=first,
        formats=["json"],
        resume=True,
        run_id="r1",
    ).run()
    assert report1.failed == 1
    assert report1.completed == 1
    assert len(first.calls) == 2

    second = RecordingExecutor()
    report2 = make_runner(
        matrix,
        output,
        executor=second,
        formats=["json"],
        resume=True,
        run_id="r2",
    ).run()
    assert report2.completed == 2
    assert report2.failed == 0
    assert second.calls == [fail_id]


def test_classic_runner_shares_named_rows_only_within_one_run(tmp_path, monkeypatch):
    path = mini_config(
        tmp_path,
        models=[{"name": "m", "family": "f"}],
        extra={"datasets": [{"name": "piqa", "source": "piqa"}]},
    )
    output = tmp_path / "out"
    runner = make_runner(load_experiment_matrix(path), output, formats=["json"])
    loads = 0

    def load(spec, **kwargs):
        nonlocal loads
        loads += 1
        fallback = loads == 1
        row = DatasetRecord(prompt=f"question {loads}", choices=["x", "y"], answer_index=0)
        return [row], {"fallback": fallback, "resolved_revision": None if fallback else "a" * 40}

    monkeypatch.setattr("benchmarks.dataset_support.load_with_fallback", load)
    for attempt, revision in enumerate((None, "a" * 40), 1):
        report = runner.run()
        assert report.completed == 2
        assert loads == attempt
        for cell in report.cells:
            folder = output / "cells" / cell["cell_id"] / "json"
            result = json.loads((folder / f"{cell['run_id']}.json").read_text())["results"][0]
            assert result["dataset_fallback"] is (revision is None)
            assert result["dataset_resolved_revision"] == revision


def test_resume_rejects_changed_dataset_contents(tmp_path: Path) -> None:
    matrix = load_experiment_matrix(mini_config(tmp_path))
    output = tmp_path / "out"
    make_runner(matrix, output, executor=RecordingExecutor()).run()

    data = tmp_path / "data.jsonl"
    data.write_text('{"prompt":"hello","reference":"updated"}\n', encoding="utf-8")
    executor = RecordingExecutor()
    with pytest.raises(MatrixError, match="dataset contents"):
        make_runner(matrix, output, executor=executor).run()
    assert executor.calls == []
    assert make_runner(matrix, output, executor=executor, resume=False).run().completed == len(matrix.cells)


@pytest.mark.parametrize("timing", ["during", "between"])
def test_classic_progress_rejects_mid_run_edits(tmp_path: Path, monkeypatch, timing: str) -> None:
    config = mini_config(tmp_path, models=[{"name": "m", "family": "f"}])
    matrix = load_experiment_matrix(config)
    dataset = tmp_path / "data.jsonl"
    original = dataset.read_bytes()
    output = tmp_path / "reports"
    executor = RecordingExecutor()
    runner = make_runner(matrix, output, executor=executor)
    write = runner._write_progress
    first, second = matrix.cells

    def edit_after_write(cells, fingerprint):
        write(cells, fingerprint)
        trigger = "running" if timing == "during" else "completed"
        if cells[first.cell_id]["status"] == trigger:
            dataset.write_text(json.dumps({"prompt": "different", "reference": "answer"}))

    monkeypatch.setattr(runner, "_write_progress", edit_after_write)
    with pytest.raises(MatrixError, match="dataset changed"):
        runner.run()
    assert second.cell_id not in executor.calls
    assert not list((output / "json").glob("*.matrix.json"))

    dataset.write_bytes(original)
    resumed = RecordingExecutor()
    make_runner(matrix, output, executor=resumed).run()
    expected = [first.cell_id, second.cell_id] if timing == "during" else [second.cell_id]
    assert resumed.calls == expected


def test_classic_resume_refuses_progress_without_per_cell_input_checks(tmp_path: Path) -> None:
    matrix = load_experiment_matrix(mini_config(tmp_path))
    runner = make_runner(matrix, tmp_path, executor=RecordingExecutor())
    runner.run()
    old = json.loads(runner.progress_path.read_bytes())
    old["version"] = 1
    runner.progress_path.write_text(json.dumps(old))
    with pytest.raises(MatrixError, match="progress version.*--fresh"):
        runner.run()


def test_journal_mode_rejects_experiment_options(tmp_path: Path, capsys) -> None:
    output = tmp_path / "out"
    journal_config = REPO_ROOT / "configs" / "matrix.sample.json"
    assert main(["--config", str(journal_config), "--output-dir", str(output), "--seed", "0"]) == 2
    assert "journal configs do not support --seed" in capsys.readouterr().err
    assert not output.exists()


def test_fresh_reruns_completed_cells(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16"],
    )
    matrix = load_experiment_matrix(path)
    output = tmp_path / "out"
    make_runner(
        matrix,
        output,
        executor=RecordingExecutor(),
        formats=["json"],
        resume=False,
        run_id="a",
    ).run()
    rerun = RecordingExecutor()
    make_runner(
        matrix,
        output,
        executor=rerun,
        formats=["json"],
        resume=False,
        run_id="b",
    ).run()
    assert len(rerun.calls) == 1


def test_end_to_end_with_mock_model_adapter(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "toy-olmoe", "family": "olmoe", "backend": "mock"}],
        quantization=["fp16", "ternary"],
    )
    matrix = load_experiment_matrix(path)
    output = tmp_path / "out"
    report = make_runner(
        matrix,
        output,
        formats=["json", "csv"],
        resume=False,
        run_id="mock-e2e",
        seed=42,
    ).run()
    assert report.completed == 2
    assert report.failed == 0
    cell_dirs = list((output / "cells").iterdir())
    assert len(cell_dirs) == 2
    json_reports = list((output / "cells").glob("*/json/*.json"))
    assert len(json_reports) == 2
    ternary = next(row for row in report.cells if row["quantization"] == "ternary")
    fp16 = next(row for row in report.cells if row["quantization"] == "fp16")
    assert report.by_family[0]["execution_kinds"] == ["mock"]
    assert ternary["compression_ratio"] == pytest.approx(16 / 2)
    if fp16["accuracy"]:
        assert ternary["relative_accuracy_drop"] is not None


def test_sample_matrix_orchestrates_all_families(tmp_path: Path) -> None:
    matrix = load_experiment_matrix(SAMPLE_JSON)
    report = make_runner(
        matrix,
        tmp_path / "out",
        executor=RecordingExecutor(),
        formats=["json", "markdown"],
        resume=False,
        run_id="sprint",
    ).run()
    assert report.completed == 21
    assert report.failed == 0
    assert {row["family"] for row in report.by_family} == set(CORINTH_CANAL_FAMILIES)
    assert (tmp_path / "out" / "matrix-progress.json").exists()


def test_cli_help() -> None:
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(["--help"])
    assert exc_info.value.code == 0


def test_cli_filters_and_runs(tmp_path: Path) -> None:
    path = mini_config(tmp_path)
    output = tmp_path / "out"
    code = main(
        [
            "--config",
            str(path),
            "--output-dir",
            str(output),
            "--models",
            "olmoe-1b-7b",
            "--quant-methods",
            "fp16",
            "--formats",
            "json",
            "--run-id",
            "cli-filter",
            "--fresh",
        ]
    )
    assert code == 0
    payload = json.loads((output / "json" / "cli-filter.matrix.json").read_text())
    assert payload["matrix"]["cell_count"] == 1
    assert payload["cells"][0]["model"] == "olmoe-1b-7b"


def test_unsupported_suffix_raises(tmp_path: Path) -> None:
    path = tmp_path / "matrix.yaml"
    path.write_text("matrix_name: x\n", encoding="utf-8")
    with pytest.raises(MatrixError, match="unsupported matrix config suffix"):
        load_matrix_config(path)


def test_matrix_omitted_split_reaches_named_dataset_catalog(tmp_path: Path) -> None:
    path = mini_config(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["datasets"] = [{"name": "gsm8k", "source": "gsm8k"}]
    path.write_text(json.dumps(payload), encoding="utf-8")

    matrix = load_experiment_matrix(path)

    spec = matrix.cells[0].dataset
    assert spec.split is None
    assert resolve_hf_split(spec, catalog_entry(spec.source)) == "test"


def test_unsupported_matrix_version_raises(tmp_path: Path) -> None:
    path = mini_config(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["matrix_version"] = "9.9.9"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(MatrixError, match="unsupported matrix_version"):
        load_experiment_matrix(path)


def test_progress_rejects_different_matrix_selection(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16"],
    )
    matrix = load_experiment_matrix(path)
    output = tmp_path / "out"
    make_runner(matrix, output, executor=RecordingExecutor(), formats=["json"], resume=False).run()
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_path = mini_config(
        other_dir,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16", "awq"],
    )
    other = load_experiment_matrix(other_path)
    with pytest.raises(MatrixError, match="does not match this matrix selection"):
        make_runner(other, output, executor=RecordingExecutor(), formats=["json"], resume=True).run()


def test_fail_fast_skips_remaining_cells(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16", "awq", "ternary"],
    )
    matrix = load_experiment_matrix(path)
    fail_id = matrix.cells[0].cell_id
    report = make_runner(
        matrix,
        tmp_path / "out",
        executor=RecordingExecutor(fail_on=frozenset({fail_id})),
        formats=["json"],
        resume=False,
        fail_fast=True,
    ).run()
    assert report.failed == 1
    assert report.skipped == 2
    assert {row["status"] for row in report.cells} == {"failed", "skipped"}
    assert sum(1 for row in report.cells if row["status"] == "skipped") == 2


def test_cli_returns_nonzero_when_cells_fail(tmp_path: Path) -> None:
    path = mini_config(
        tmp_path,
        models=[{"name": "olmoe-1b-7b", "family": "olmoe"}],
        quantization=["fp16"],
    )
    code = main(
        [
            "--config",
            str(path),
            "--output-dir",
            str(tmp_path / "out"),
            "--formats",
            "json",
            "--fresh",
        ]
    )
    assert code == 0

    # Keep the same valid matrix and remove only its input dataset.
    (tmp_path / "data.jsonl").unlink()
    code = main(
        [
            "--config",
            str(path),
            "--output-dir",
            str(tmp_path / "out2"),
            "--formats",
            "json",
            "--fresh",
        ]
    )
    assert code == 1


def test_non_integer_bits_in_progress_are_rejected() -> None:
    from magere_eval.matrix import MatrixModelSpec, outcome_from_progress

    cell = MatrixCell(
        model=MatrixModelSpec(
            name="m",
            family="olmoe",
            backend="mock",
            revision="local",
            quantization=("fp16",),
        ),
        quantization="fp16",
        dataset=DatasetSpec(name="lambada", source="jsonl"),
    )
    stored = outcome_to_progress(
        CellOutcome(
            cell=cell,
            status=CellStatus.COMPLETED,
            run_id="r",
            accuracy=0.9,
            perplexity=1.0,
            throughput=1.0,
            latency_ms=1.0,
            vram_gb=1.0,
            bits=4,
        )
    )
    stored["bits"] = 4.9
    outcome = outcome_from_progress(cell, stored)
    assert outcome.bits is None
