"""Every JSON report must be readable by a conforming parser.

``NaN`` and ``Infinity`` are not part of JSON. Python's ``json.dump`` emits them
as bare literals by default, which strict parsers reject, so a single degenerate
metric upstream can make a whole report unreadable to its consumers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks.jsonio import json_safe, write_json


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_plot_outputs_replace_links_without_writing_through_them(tmp_path: Path) -> None:
    from magere_eval.plot_reports import _write_summaries

    target = tmp_path / "unrelated"
    target.write_bytes(b"preserve")
    names = ("json/plot-report.json", "json/plot-config.json", "csv/plot-report.csv",
             "markdown/plot-report.md")
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.symlink_to(target)
    payload = {"plot_config": {"schema_version": 1}, "plot_config_sha256": "abc",
               "sources": [], "cohorts": []}
    written = _write_summaries(tmp_path, payload, b"{}", [{"metric": "a"}])
    assert target.read_bytes() == b"preserve"
    assert all(path.is_file(follow_symlinks=False) for path in written.values())
    assert written["config"].read_bytes() == b"{}"


def test_linked_report_directory_cannot_redirect_outputs(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "json").symlink_to(other, target_is_directory=True)
    with pytest.raises(OSError, match="symlink"):
        write_json(tmp_path / "json" / "result.json", {})
    assert not list(other.iterdir())


def test_failed_serialization_preserves_last_report(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_bytes(b"{}")
    with pytest.raises(TypeError):
        write_json(path, {"value": object()})
    assert path.read_bytes() == b"{}"
    assert list(tmp_path.iterdir()) == [path]


def _strict_load(path: Path) -> object:
    """Parse like a conforming JSON parser: bare NaN/Infinity are an error."""

    def reject(constant: str) -> object:
        raise ValueError(f"not valid JSON: bare {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf")]
)
def test_non_finite_metric_is_written_as_null(tmp_path: Path, value: float) -> None:
    path = tmp_path / "report.json"
    write_json(path, {"results": [{"block_output_cosine": value}]})

    payload = _strict_load(path)
    assert payload == {"results": [{"block_output_cosine": None}]}


def test_non_finite_values_are_replaced_at_every_depth(tmp_path: Path) -> None:
    path = tmp_path / "nested.json"
    write_json(
        path,
        {
            "run": {"telemetry": {"vram_bandwidth_gbps": float("inf")}},
            "results": [
                {"metrics": {"cosine": float("nan"), "drift": 0.5}},
                {"metrics": {"cosine": 1.0, "history": [float("nan"), 2.0]}},
            ],
        },
    )

    payload = _strict_load(path)
    assert payload["run"]["telemetry"]["vram_bandwidth_gbps"] is None
    assert payload["results"][0]["metrics"]["cosine"] is None
    assert payload["results"][0]["metrics"]["drift"] == 0.5
    assert payload["results"][1]["metrics"]["history"] == [None, 2.0]


def test_finite_values_are_untouched(tmp_path: Path) -> None:
    original = {
        "run_id": "abc",
        "count": 3,
        "ratio": 0.125,
        "flag": True,
        "missing": None,
        "names": ["a", "b"],
    }
    path = tmp_path / "plain.json"
    write_json(path, original)
    assert _strict_load(path) == original


def test_json_safe_leaves_non_float_values_alone() -> None:
    assert json_safe({"a": [1, "b", None, True]}) == {"a": [1, "b", None, True]}
    assert json_safe(float("nan")) is None
    assert json_safe(0.0) == 0.0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_import_nonfinite_metric_is_unavailable_in_json_and_csv(tmp_path: Path, value: float) -> None:
    """Non-finite observations must be unavailable in both output formats."""
    from magere_eval.experiment_import import import_experiment, write_import_reports

    payload = json.loads(
        (FIXTURES / "multiblock_metrics.sample.json").read_text(encoding="utf-8")
    )
    payload["chain"]["per_block"][0]["expert_only"]["block_output_cosine"] = value
    source = tmp_path / "nan-metrics.json"
    # json.dumps writes the NaN as a bare literal, matching a real upstream file.
    source.write_text(json.dumps(payload), encoding="utf-8")

    written = write_import_reports(
        import_experiment(source), tmp_path, run_id="nan-import"
    )
    report = _strict_load(written["json"])
    cosines = [row["block_output_cosine"] for row in report["results"]]
    assert None in cosines
    with written["csv"].open(newline="") as stream:
        cells = [row["block_output_cosine"] for row in csv.DictReader(stream)]
    assert [cell == "" for cell in cells] == [cosine is None for cosine in cosines]


def test_benchmark_report_of_a_nan_metric_is_valid_json(tmp_path: Path) -> None:
    """End-to-end: the benchmark writer goes through the same guard."""
    from benchmarks.reporting import write_json as writer  # re-exported

    writer(
        tmp_path / "json" / "run.json",
        {"run": {"run_id": "r"}, "results": [{"perplexity": float("inf")}]},
    )
    report = _strict_load(tmp_path / "json" / "run.json")
    assert report["results"][0]["perplexity"] is None


def test_reporting_still_re_exports_the_writers() -> None:
    """`benchmarks.reporting` is the import site three modules already use."""
    from benchmarks import jsonio, reporting

    assert reporting.write_json is jsonio.write_json
    assert reporting.json_safe is jsonio.json_safe


def test_standalone_telemetry_artifact_is_valid_json(tmp_path: Path) -> None:
    """A benchmark run writes this file too, and it bypassed the guard.

    Hardware probes legitimately return a non-finite reading, and
    `write_telemetry_json` called `json.dump` directly, so `<run>.telemetry.json`
    could be invalid even when the main report was clean.
    """
    from benchmarks.telemetry import (
        RoutingMetrics,
        SystemSnapshot,
        TelemetrySnapshot,
        write_telemetry_json,
    )

    snapshot = TelemetrySnapshot(
        system=SystemSnapshot(
            cpu_count_logical=8,
            cpu_count_physical=4,
            memory_total_gb=float("nan"),
            memory_available_gb=16.0,
            gpu_count=0,
            gpu_names=None,
            gpu_driver_version=None,
            cuda_version=None,
            platform="linux",
            python_version="3.14",
        ),
        routing=RoutingMetrics(routing_entropy=float("inf")),
        kernel_occupancy=float("-inf"),
        vram_bandwidth_gbps=float("nan"),
    )

    path = tmp_path / "telemetry" / "run.telemetry.json"
    write_telemetry_json(path, snapshot)

    payload = _strict_load(path)
    assert payload["sys_memory_total_gb"] is None
    assert payload["sys_memory_available_gb"] == 16.0
    assert payload["routing_entropy"] is None
    assert payload["kernel_occupancy"] is None
    assert payload["vram_bandwidth_gbps"] is None


def test_git_provenance_is_independent_of_caller_directory(tmp_path: Path, monkeypatch) -> None:
    from benchmarks import runner

    monkeypatch.setattr(runner, "_EVALUATOR_ROOT", tmp_path)
    assert runner.get_git_info() == ("unknown", "unknown")
    (tmp_path / ".git").mkdir()
    with patch.object(runner.subprocess, "run") as git:
        git.return_value.stdout = "test"
        assert runner.get_git_info() == ("test", "test")
    assert [call.kwargs["cwd"] for call in git.call_args_list] == [tmp_path, tmp_path]


def test_empty_dataset_list_is_rejected_before_any_reports(tmp_path: Path) -> None:
    from benchmarks.runner import run_benchmarks_from_config

    with pytest.raises(ValueError, match="at least one dataset"):
        run_benchmarks_from_config(
            {"datasets": []}, tmp_path, ["json", "csv"], config_base_path=tmp_path
        )
    assert not list(tmp_path.iterdir())


def test_benchmark_run_writes_no_invalid_json_anywhere(tmp_path: Path) -> None:
    """Every JSON file a run produces must parse strictly, telemetry included."""
    from benchmarks.runner import run_benchmarks

    config = FIXTURES.parents[1] / "configs" / "benchmark.sample.json"
    run_benchmarks(config, tmp_path, ["json", "csv"], 42)

    written = sorted(tmp_path.rglob("*.json"))
    assert written, "the run produced no JSON at all"
    for path in written:
        _strict_load(path)  # raises if the file contains a bare constant
