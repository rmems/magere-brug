"""Public archived-report contract: no fabricated values or unsafe comparisons."""

import copy
import hashlib
import html
import json
import math

import pytest

from magere_eval.plot_reports import generate_reports
from tests.plot_fixtures import CONFIG, FIXTURES, archive, fixture_records, report


def test_prepared_values_intervals_counts_and_source_hash_survive(tmp_path):
    source = FIXTURES / "plot_evidence.sample.json"
    written, payload = report(source, tmp_path)
    assert written["config"].read_bytes() == CONFIG.read_bytes()
    assert (
        payload["sources"][0]["sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert payload["sources"][0]["run"]["url"] == "https://example.org/runs/fixture"
    assert payload["plot_config"]["schema_version"] == "peira.plot-config.v1"
    language = next(c for c in payload["cohorts"] if c["workload_track"] == "language")
    accuracy = next(m for m in language["metrics"] if m["name"] == "accuracy")
    observation = accuracy["observations"][0]
    assert math.isclose(observation["value"], 0.75)
    assert math.isclose(observation["interval"]["low"], 0.31)
    assert math.isclose(observation["interval"]["high"], 0.91)
    assert accuracy["observations"][0]["counts"] == {"ok": 3, "failed": 1}
    text = written["markdown"].read_text()
    for expected in (
        "fixture",
        "mock",
        "failed",
        "unsupported",
        "0.31",
        "0.91",
        "paired seed",
        "scipy",
        "MiB",
        "calculated-proxy",
    ):
        assert expected in text
    assert not list((tmp_path / "reports").rglob("*.png"))


@pytest.mark.parametrize(
    "key,value",
    [
        ("dataset", "other@v1"),
        ("scorer", "other@v1"),
        ("config", {"batch_size": 8}),
        ("environment", {"hardware": "different"}),
        ("seeds", [13, 17]),
    ],
)
def test_incompatible_contexts_are_separate_not_averaged(tmp_path, key, value):
    a = fixture_records()[0]
    b = copy.deepcopy(a)
    b["series"] = "model-b"
    b["context"][key] = value
    b["metrics"][0]["value"] = 0.5
    _, payload = report(archive(tmp_path, [a, b]), tmp_path)
    assert len(payload["cohorts"]) == 2
    values = [c["metrics"][0]["observations"][0]["value"] for c in payload["cohorts"]]
    assert sorted(values) == [0.5, 0.75]


def test_complete_compatible_context_can_share_a_plot_but_not_an_average(tmp_path):
    a = fixture_records()[0]
    b = copy.deepcopy(a)
    b["series"] = "model-b"
    b["metrics"][0]["value"] = 0.5
    _, payload = report(archive(tmp_path, [a, b]), tmp_path)
    assert len(payload["cohorts"]) == 1
    assert [
        o["value"] for o in payload["cohorts"][0]["metrics"][0]["observations"]
    ] == [0.75, 0.5]


def test_incomplete_context_and_distinct_sources_never_merge(tmp_path):
    a = fixture_records()[0]
    a["context"].pop("sample_ids")
    b = copy.deepcopy(a)
    b["series"] = "model-b"
    _, payload = report(archive(tmp_path, [a, b]), tmp_path)
    assert len(payload["cohorts"]) == 2
    assert all(
        c["comparison_policy"] == "isolated: incomplete context"
        for c in payload["cohorts"]
    )
    other = tmp_path / "other.json"
    other.write_bytes((tmp_path / "archive.json").read_bytes())
    result = generate_reports(
        [tmp_path / "archive.json", other], tmp_path / "two", CONFIG, plots=False
    )
    assert len(json.loads(result["json"].read_text())["cohorts"]) == 4


def test_empty_partial_and_failed_rows_remain_visible(tmp_path):
    written, payload = report(archive(tmp_path, []), tmp_path)
    assert payload["cohorts"] == []
    assert "No observations" in written["markdown"].read_text()
    record = fixture_records()[0]
    record["metrics"] = [
        {
            "name": "error",
            "unit": "fraction",
            "definition": "Task error",
            "scope": "task",
            "status": "failed",
        },
        {
            "name": "latency",
            "unit": "ms",
            "definition": "Request time",
            "scope": "request",
            "status": "missing",
        },
        {
            "name": "zero",
            "unit": "count",
            "definition": "Actual zero",
            "scope": "task",
            "status": "ok",
            "value": 0,
        },
    ]
    written, payload = report(archive(tmp_path, [record]), tmp_path)
    observations = [m["observations"][0] for m in payload["cohorts"][0]["metrics"]]
    assert [o["value"] for o in observations] == [None, None, 0]
    assert [o["status"] for o in observations] == ["failed", "missing", "ok"]
    assert "unavailable" in written["markdown"].read_text()


@pytest.mark.parametrize(
    "change",
    [
        {"metrics": []},
        {"execution_kind": "mock", "metric_provenance": "measured"},
        {"execution_kind": "metadata-only", "metric_provenance": "measured"},
        {
            "metrics": [
                {
                    "name": "latency",
                    "unit": "ms",
                    "definition": "Request time",
                    "scope": "request",
                    "status": "unsupported",
                    "value": 10,
                }
            ]
        },
    ],
)
def test_invalid_evidence_fails_closed_before_writing(tmp_path, change):
    record = fixture_records()[0]
    record.update(change)
    with pytest.raises(ValueError):
        report(archive(tmp_path, [record]), tmp_path)
    assert not (tmp_path / "reports").exists()


def test_missing_unknown_or_malformed_input_is_actionable(tmp_path):
    with pytest.raises(ValueError, match="missing.json"):
        report(tmp_path / "missing.json", tmp_path)
    path = tmp_path / "bad.json"
    path.write_text('{"schema_version": "future", "records": []}')
    with pytest.raises(ValueError, match="schema"):
        report(path, tmp_path)
    path.write_text('{"schema_version": "peira.plot-evidence.v1", "records": [null]}')
    with pytest.raises(ValueError):
        report(path, tmp_path)
    path.write_text(
        json.dumps(
            {
                "peira_import_schema": 2,
                "run": {"schema": "magere_eval.multiblock_metrics.v1"},
                "results": [],
            }
        )
    )
    with pytest.raises(ValueError, match="version"):
        report(path, tmp_path)


def test_prerename_plot_evidence_schema_is_named_in_error(tmp_path):
    path = tmp_path / "archive.json"
    path.write_text(
        json.dumps({"schema_version": "combine.plot-evidence.v1", "records": []})
    )
    with pytest.raises(ValueError, match="predates the peira rename"):
        report(path, tmp_path)


def test_csv_preserves_source_hash_and_raw_references(tmp_path):
    import csv

    record = fixture_records()[0]
    record["source_artifacts"] = [{"path": "raw.json", "sha256": "a" * 64}]
    source = archive(tmp_path, [record])
    written, payload = report(source, tmp_path)
    row = next(csv.DictReader(written["csv"].open()))
    assert row["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads(row["source_artifacts"]) == [
        {"path": "raw.json", "sha256": "a" * 64}
    ]
    assert (
        payload["cohorts"][0]["metrics"][0]["observations"][0]["source_artifacts"][0][
            "path"
        ]
        == "raw.json"
    )


def test_repeated_input_is_rejected_not_counted_as_independent_evidence(tmp_path):
    source = archive(tmp_path, fixture_records())
    with pytest.raises(ValueError, match="duplicate"):
        generate_reports(
            [source, source.parent / "." / source.name],
            tmp_path / "reports",
            CONFIG,
            plots=False,
        )


def test_duplicate_incomplete_observations_are_rejected(tmp_path):
    record = fixture_records()[0]
    record["context"].pop("sample_ids")
    repeated = copy.deepcopy(record)
    with pytest.raises(ValueError, match="duplicate"):
        report(archive(tmp_path, [record, repeated]), tmp_path)
    repeated["block_index"] = 1
    record["block_index"] = 0
    _, payload = report(archive(tmp_path, [record, repeated]), tmp_path)
    assert len(payload["cohorts"]) == 2


def test_headless_plots_and_regeneration_are_deterministic(tmp_path):
    pytest.importorskip("matplotlib")
    source = FIXTURES / "plot_evidence.sample.json"
    written, payload = report(source, tmp_path, plots=True)
    pngs = list((tmp_path / "reports" / "plots").glob("*.png"))
    assert len(pngs) == 6  # memory/energy unavailable, never plotted at zero
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in pngs)
    before = {p: p.read_bytes() for p in [*pngs, *written.values()]}
    report(source, tmp_path, plots=True)
    assert all(p.read_bytes() == data for p, data in before.items())
    assert "plots/" in written["markdown"].read_text()
    assert (
        payload["plot_config_sha256"] == hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    )


def test_markdown_interval_retains_close_endpoints(tmp_path):
    record = fixture_records()[0]
    metric = record["metrics"][0]
    metric.update(value=0.9999998)
    metric["interval"].update(low=0.9999996, high=0.9999999)
    written, _ = report(archive(tmp_path, [record]), tmp_path)
    assert "[0.9999996, 0.9999999]" in html.unescape(written["markdown"].read_text())


def test_prepared_interval_outside_estimate_preserves_confidence_precision(tmp_path):
    from importlib.util import find_spec

    record = fixture_records()[0]
    record["metrics"] = record["metrics"][:1]
    record["metrics"][0]["interval"].update(low=0.2, high=0.3, confidence_level=0.955)
    written, payload = report(
        archive(tmp_path, [record]), tmp_path, plots=find_spec("matplotlib") is not None
    )
    assert math.isclose(
        payload["cohorts"][0]["metrics"][0]["observations"][0]["value"], 0.75
    )
    assert "95.5%" in written["markdown"].read_text()


def test_unknown_extra_context_is_isolated(tmp_path):
    first = fixture_records()[0]
    second = copy.deepcopy(first)
    second["series"] = "model-b"
    first["context"]["quantization"] = {"recipe": None}
    second["context"]["quantization"] = {"recipe": None}
    _, payload = report(archive(tmp_path, [first, second]), tmp_path)
    assert len(payload["cohorts"]) == 2
    assert {c["comparison_policy"] for c in payload["cohorts"]} == {
        "isolated: incomplete context"
    }


def test_known_extra_context_can_share_a_cohort(tmp_path):
    first = fixture_records()[0]
    second = copy.deepcopy(first)
    second["series"] = "model-b"
    second["metrics"][0]["value"] = 0.5
    first["context"]["quantization"] = "nf4"
    second["context"]["quantization"] = "nf4"
    _, payload = report(archive(tmp_path, [first, second]), tmp_path)
    assert len(payload["cohorts"]) == 1
    assert payload["cohorts"][0]["comparison_policy"] == "compatible prepared summaries"


def test_markdown_archive_text_cannot_embed_links_or_images(tmp_path):
    record = fixture_records()[0]
    record["series"] = "![probe](https://evil.example/a.png)"
    record["metrics"][0]["notes"] = "[click](https://evil.example/b)"
    written, _ = report(archive(tmp_path, [record]), tmp_path)
    text = written["markdown"].read_text()
    assert "![" not in text
    assert "](" not in text
    assert "<img" not in text
    assert "https://evil.example" in text


def test_invalid_plot_config_and_evidence_fail_as_value_errors(tmp_path):
    config = tmp_path / "plots.json"
    config.write_text(json.dumps({"schema_version": "peira.plot-config.v1", "dpi": 1}))
    source = FIXTURES / "plot_evidence.sample.json"
    with pytest.raises(ValueError, match="plot config"):
        generate_reports([source], tmp_path / "out", config, plots=False)
    malformed = tmp_path / "malformed.json"
    malformed.write_text(
        json.dumps({"schema_version": "peira.plot-evidence.v1", "records": [{}]})
    )
    with pytest.raises(ValueError, match="invalid archive"):
        report(malformed, tmp_path)


def test_cli_rejects_invalid_config_without_traceback(tmp_path, capsys):
    from scripts.plot_reports import main

    config = tmp_path / "plots.json"
    config.write_text(json.dumps({"schema_version": "peira.plot-config.v1", "dpi": 1}))
    result = main([
        "-i", str(FIXTURES / "plot_evidence.sample.json"),
        "--config", str(config), "--no-plots", "-o", str(tmp_path / "out"),
    ])
    stderr = capsys.readouterr().err
    assert result == 1
    assert "report generation failed" in stderr
    assert "Traceback" not in stderr


def test_large_block_cohort_still_writes_summaries_and_plot(tmp_path):
    pytest.importorskip("matplotlib")
    base = fixture_records()[0]
    base["metrics"] = [base["metrics"][0]]
    records = []
    for block in range(60):
        row = copy.deepcopy(base)
        row["block_index"] = block
        records.append(row)
    written, payload = report(archive(tmp_path, records), tmp_path, plots=True)
    assert payload["cohorts"][0]["metrics"][0]["observations"]
    assert len(payload["cohorts"][0]["metrics"][0]["observations"]) == 60
    assert written["markdown"].is_file()
    pngs = list((tmp_path / "reports" / "plots").glob("*.png"))
    assert len(pngs) == 1
    assert pngs[0].read_bytes().startswith(b"\x89PNG")


def test_block_intervals_follow_series_color_and_dodge():
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt

    from magere_eval.plot_render import _draw_observations

    observations = [
        {
            "series": "expert_only",
            "block_index": 0,
            "value": 0.9,
            "interval": {"low": 0.8, "high": 1.0},
            "status": "ok",
        },
        {
            "series": "fp16_control",
            "block_index": 0,
            "value": 0.4,
            "interval": {"low": 0.3, "high": 0.5},
            "status": "ok",
        },
    ]
    _fig, ax = plt.subplots()
    try:
        _draw_observations(ax, observations)
        caps = [line for line in ax.lines if line.get_marker() == "_"]
        xs = [float(line.get_xdata()[0]) for line in caps]
        colors = [line.get_color() for line in caps]
    finally:
        plt.close(_fig)
    assert len(caps) == 2
    assert xs[0] != xs[1]
    assert colors[0] != colors[1]
