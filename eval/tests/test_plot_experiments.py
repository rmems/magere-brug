"""Archived quantization experiment plots and validation."""

import json
import math

import pytest

from magere_eval.experiment_import import import_experiment
from tests.plot_fixtures import FIXTURES, report


def _normalized_archive(**extra):
    return {
        "run": {"schema": "magere_eval.multiblock_metrics.v1"},
        "results": [
            {"arm": "expert_only", "block_index": 0, "route_top1_agreement": 0.5}
        ],
        "certification": {},
        "summary": [],
        **extra,
    }


def test_normalized_archive_null_or_bad_declared_versions_are_rejected(tmp_path):
    path = tmp_path / "archive.json"
    for extra in (
        {"schema_version": None},
        {"schema_version": True},
        {"combine_import_schema": True},
        {"peira_import_schema": None},
        {"combine_import_schema": 2},
        {"combine_import_schema": None},
    ):
        path.write_text(json.dumps(_normalized_archive(**extra)))
        with pytest.raises(ValueError, match="version"):
            report(path, tmp_path)


def test_normalized_archive_valid_version_fallback_is_accepted(tmp_path):
    path = tmp_path / "archive.json"
    path.write_text(
        json.dumps(
            _normalized_archive(schema_version=None, peira_import_schema=1)
        )
    )
    _, payload = report(path, tmp_path)
    assert payload["cohorts"]


def test_legacy_results_without_run_fail_without_traceback(tmp_path):
    for payload in ({"results": [{"arm": "a"}]}, {"results": []}):
        path = tmp_path / "no-run.json"
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match="schema"):
            report(path, tmp_path)


def test_legacy_quantization_raw_and_import_reports_keep_route_and_residual_views(tmp_path):
    from magere_eval.experiment_import import import_experiment, write_import_reports

    source = FIXTURES / "multiblock_metrics.sample.json"
    imported = import_experiment(source)
    legacy = write_import_reports(imported, tmp_path / "legacy", run_id="legacy")[
        "json"
    ]
    for path in (source, legacy):
        written, payload = report(path, tmp_path)
        cohort = payload["cohorts"][0]
        assert cohort["input_provenance"] == "fixture"
        assert cohort["execution_kind"] == "import"
        assert cohort["comparison_policy"] == "legacy observations: unqualified"
        route = next(
            m for m in cohort["metrics"] if m["name"] == "route_top1_agreement"
        )
        drift = next(m for m in cohort["metrics"] if m["name"] == "resid_in_drift")
        assert [o["value"] for o in route["observations"]] == [
            1.0,
            0.999,
            0.887695,
            0.999,
        ]
        assert [o["value"] for o in drift["observations"]] == [0, 0, 0.277, 0]
        assert "unqualified" in written["markdown"].read_text()


def test_legacy_route_threshold_failure_does_not_erase_observation(tmp_path):
    written, payload = report(FIXTURES / "route_preservation.sample.json", tmp_path)
    route = next(
        m
        for m in payload["cohorts"][0]["metrics"]
        if m["name"] == "route_top1_agreement"
    )
    assert math.isclose(route["observations"][0]["value"], 0.6396484375)
    assert "fail" in route["observations"][0]["notes"]
    assert "fail" in written["markdown"].read_text()
    divergence = next(
        m for m in payload["cohorts"][0]["metrics"] if m["name"] == "expert_load_js"
    )
    assert divergence["unit"] == "unknown"  # route schema does not declare a log base


def test_legacy_normalized_rows_from_different_origins_stay_separate(tmp_path):
    from magere_eval.experiment_import import import_experiment

    imported = import_experiment(FIXTURES / "multiblock_metrics.sample.json")
    raw = imported.to_payload(run_id="mixed")
    raw["results"][1]["source_path"] = "another-experiment.json"
    source = tmp_path / "mixed.json"
    source.write_text(json.dumps(raw))
    _, payload = report(source, tmp_path)
    assert len(payload["cohorts"]) == 2
    assert {c["context"]["source_path"] for c in payload["cohorts"]} == {
        str(FIXTURES / "multiblock_metrics.sample.json"),
        "another-experiment.json",
    }


@pytest.mark.parametrize("field", ["extra_experiment_id", "extra_issue"])
def test_normalized_blocks_cannot_join_conflicting_trials(tmp_path, field):
    raw = _normalized([
        {"arm": "expert_only", "block_index": i, "expert_load_js": 0.4, field: name}
        for i, name in enumerate(["one", "two"])
    ])
    raw["run"].update(blocks=[0, 1, 2], arms=["expert_only"])
    path = _write_raw(tmp_path, "different-trials.json", raw)
    with pytest.raises(ValueError, match="experiment_id|issue"):
        report(path, tmp_path)


@pytest.mark.parametrize("key", ["experiment_id", "issue"])
def test_plot_rejects_conflicting_report_provenance(tmp_path, key):
    raw = _normalized_archive(provenance={key: "report"})
    raw["results"][0]["extra_" + key] = "row"
    with pytest.raises(ValueError, match=key):
        report(_write_raw(tmp_path, "mismatch.json", raw), tmp_path)


@pytest.mark.parametrize("source_label", [None, "", " \t", "\x00\r\n", 0])
def test_declared_gap_stays_with_its_observation_context(tmp_path, source_label):
    raw = _normalized([
        {"arm": "expert_only", "block_index": block, "route_top1_agreement": 0.4,
         "context": {"mode": "legacy"}, "split": "test"}
        for block in (0, 2)
    ])
    raw["run"].update(blocks=[0, 1, 2], arms=["expert_only"])
    raw["results"][0]["seed"] = None  # Same context as the omitted seed at block 2.
    raw["results"][1]["source_path"] = source_label
    _, payload = report(_write_raw(tmp_path, "gap.json", raw), tmp_path)
    cohort, = payload["cohorts"]
    route = next(m for m in cohort["metrics"] if m["name"] == "route_top1_agreement")
    values = {o["block_index"]: o["value"] for o in route["observations"]}
    assert values == {0: 0.4, 1: None, 2: 0.4}


def _sample_gap_fixture(other_samples):
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    chain = raw["chain"]
    chain["blocks"] = [0, 1, 2]
    chain["per_block"][1]["block"] = 2
    for block in chain["per_block"]:
        for arm in ("fp16_control", "expert_only"):
            block[arm]["sample_ids"] = ["shared"]
    if other_samples:
        point = {"sample_ids": ["other"], "router_top1_agreement": 0.25}
        chain["per_block"].append({"block": 1, "expert_only": point, "fp16_control": point})
    return raw


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("other_samples", [False, True])
def test_plot_gap_is_specific_to_the_arm_and_its_samples(tmp_path, normalized, other_samples):
    path = _write_raw(tmp_path, "gap.json", _sample_gap_fixture(other_samples))
    if normalized:
        path = _write_raw(tmp_path, "import.json", import_experiment(path).to_payload())
    _, payload = report(path, tmp_path)
    by_sample = {tuple(c["context"]["sample_ids"]): c for c in payload["cohorts"]}
    assert len(payload["cohorts"]) == (2 if other_samples else 1)
    shared = {"cohorts": [by_sample[("shared",)]]}
    for arm in ("fp16_control", "expert_only"):
        points = [_block_observation(shared, "route_top1_agreement", arm, block) for block in range(3)]
        assert [point["status"] for point in points] == ["ok", "missing", "ok"]


def test_plot_rejects_conflicting_schema_before_assigning_units(tmp_path):
    raw = _normalized_archive()
    raw["results"][0]["schema"] = "magere_eval.route_preservation.v1"
    path = tmp_path / "mismatch.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="schema"):
        report(path, tmp_path)


@pytest.mark.parametrize("normalized", [False, True])
def test_legacy_explicit_v1_and_missing_arms_are_not_dropped(tmp_path, normalized):
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    raw["schema_version"] = 1
    del raw["chain"]["per_block"][1]["expert_only"]
    raw["chain"]["blocks"].append(2)  # declared block never produced results
    source = tmp_path / "partial.json"
    source.write_text(json.dumps(raw))
    if normalized:
        source.write_text(json.dumps(import_experiment(source).to_payload()))
    written, payload = report(source, tmp_path)
    route = next(
        m
        for m in payload["cohorts"][0]["metrics"]
        if m["name"] == "route_top1_agreement"
    )
    by_arm_block = {(o["series"], o["block_index"]): o for o in route["observations"]}
    assert len(by_arm_block) == 6
    assert by_arm_block[("expert_only", 0)]["value"] == 1
    for arm, block in (("expert_only", 1), ("expert_only", 2), ("fp16_control", 2)):
        assert by_arm_block[(arm, block)]["value"] is None
        assert by_arm_block[(arm, block)]["status"] == "missing"
    assert "missing=3" in written["markdown"].read_text()


def test_empty_legacy_and_regeneration_cannot_leave_stale_csv(tmp_path):
    source = tmp_path / "legacy.json"
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    source.write_text(json.dumps(raw))
    written, _ = report(source, tmp_path)
    assert written["csv"].exists()
    raw["chain"]["per_block"] = []
    raw["chain"]["blocks"] = []
    source.write_text(json.dumps(raw))
    written, payload = report(source, tmp_path)
    assert payload["cohorts"] == []
    assert "No observations" in written["markdown"].read_text()
    assert not (tmp_path / "reports" / "csv" / "plot-report.csv").exists()


def test_custom_raw_arms_require_normalization(tmp_path):
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    for block in raw["chain"]["per_block"]:
        block["control"] = block.pop("fp16_control")
        block["trial"] = block.pop("expert_only")
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="--arms"):
        report(path, tmp_path)
    path.write_text(json.dumps(import_experiment(path, arms=("control", "trial")).to_payload()))
    _, payload = report(path, tmp_path)
    assert payload["cohorts"]


def test_malformed_legacy_blocks_are_rejected_not_silently_removed(tmp_path):
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    raw["chain"]["per_block"].append(None)
    source = tmp_path / "malformed.json"
    source.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="per_block"):
        report(source, tmp_path)


def _block_observation(payload, metric, series, block):
    metrics = {m["name"]: m for m in payload["cohorts"][0]["metrics"]}
    return next(
        item for item in metrics[metric]["observations"]
        if item["series"] == series and item["block_index"] == block
    )


def test_failed_legacy_arm_never_becomes_successful_observation(tmp_path):
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    raw["chain"]["per_block"][1]["expert_only"]["status"] = "failed"
    raw["chain"]["per_block"][1]["fp16_control"]["status"] = "ok"
    del raw["chain"]["per_block"][1]["fp16_control"]["expert_load_js_bits"]
    source = tmp_path / "failed.json"
    source.write_text(json.dumps(raw))
    written, payload = report(source, tmp_path)
    failed = _block_observation(payload, "route_top1_agreement", "expert_only", 1)
    assert failed["status"] == "failed"
    assert failed["value"] is None
    assert "failed=1" in written["markdown"].read_text()
    missing = _block_observation(payload, "expert_load_js", "fp16_control", 1)
    assert missing["status"] == "missing"
    assert missing["value"] is None


def _normalized(rows):
    return {
        "peira_import_schema": 1,
        "run": {"schema": "magere_eval.multiblock_metrics.v1"},
        "results": rows,
    }


def _write_raw(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


def test_empty_legacy_result_is_rejected(tmp_path):
    path = _write_raw(tmp_path, "empty-row.json", _normalized([{}]))
    with pytest.raises(ValueError, match="non-empty arm"):
        report(path, tmp_path)


def test_malformed_legacy_metric_is_rejected_not_missing(tmp_path):
    path = _write_raw(
        tmp_path,
        "bad-metric.json",
        _normalized(
            [
                {
                    "arm": "expert_only",
                    "block_index": 0,
                    "route_top1_agreement": "bad",
                }
            ]
        ),
    )
    with pytest.raises(ValueError, match="route_top1_agreement"):
        report(path, tmp_path)
    absent = _write_raw(
        tmp_path,
        "absent-metric.json",
        _normalized([{"arm": "expert_only", "block_index": 0}]),
    )
    _, payload = report(absent, tmp_path)
    route = next(
        metric
        for metric in payload["cohorts"][0]["metrics"]
        if metric["name"] == "route_top1_agreement"
    )
    assert route["observations"][0]["value"] is None
    assert route["observations"][0]["status"] == "missing"


def test_malformed_raw_experiment_metric_and_bool_block_are_rejected(tmp_path):
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    raw["chain"]["per_block"][0]["expert_only"]["router_top1_agreement"] = "bad"
    path = _write_raw(tmp_path, "bad-raw.json", raw)
    with pytest.raises(ValueError, match="router_top1_agreement"):
        report(path, tmp_path)
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    raw["chain"]["blocks"] = [True, 1]
    path = _write_raw(tmp_path, "bool-block.json", raw)
    with pytest.raises(ValueError, match="nonnegative"):
        report(path, tmp_path)


def test_malformed_route_observation_is_rejected(tmp_path):
    raw = json.loads((FIXTURES / "route_preservation.sample.json").read_text())
    raw["summary"][0]["observed"] = "bad"
    path = _write_raw(tmp_path, "bad-route.json", raw)
    with pytest.raises(ValueError, match="router_top1_agreement"):
        report(path, tmp_path)


def test_non_finite_legacy_metric_is_rejected(tmp_path):
    path = _write_raw(
        tmp_path,
        "nan-metric.json",
        _normalized(
            [
                {
                    "arm": "expert_only",
                    "block_index": 0,
                    "route_top1_agreement": float("nan"),
                }
            ]
        ),
    )
    with pytest.raises(ValueError, match="non-finite"):
        report(path, tmp_path)


def test_source_path_label_is_not_opened(tmp_path):
    from magere_eval.experiment_import import import_experiment

    imported = import_experiment(FIXTURES / "multiblock_metrics.sample.json")
    raw = imported.to_payload(run_id="label")
    raw["results"][0]["source_path"] = "![x](https://evil.example/passwd.png)"
    path = _write_raw(tmp_path, "labeled.json", raw)
    written, payload = report(path, tmp_path)
    labels = {cohort["context"]["source_path"] for cohort in payload["cohorts"]}
    assert "![x](https://evil.example/passwd.png)" in labels
    text = written["markdown"].read_text()
    assert "![" not in text
    assert "](" not in text


@pytest.mark.parametrize("normalized", [False, True])
def test_arm_sample_ids_survive_comparison_and_plotting(tmp_path, normalized):
    from magere_eval.compare import CompareError, build_comparison, load_experiment_rows
    from magere_eval.experiment_import import write_import_reports

    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    block = raw["chain"]["per_block"][1]
    block["fp16_control"]["context"] = {"sample_ids": ["first"]}
    block["expert_only"]["sample_ids"] = ["second"]
    path = _write_raw(tmp_path, "selection.json", raw)
    if normalized:
        path = write_import_reports(import_experiment(path), tmp_path)["json"]
    with pytest.raises(CompareError, match="sample_ids"):
        build_comparison(load_experiment_rows([path]))
    _, payload = report(path, tmp_path)
    groups = {tuple(c["context"].get("sample_ids") or []) for c in payload["cohorts"]}
    assert {("first",), ("second",)} <= groups


@pytest.mark.parametrize("scope", ["report", "chain", "block"])
def test_arm_cannot_override_a_declared_split(tmp_path, scope):
    from magere_eval.experiment_import import ExperimentImportError

    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    block = raw["chain"]["per_block"][0]
    {"report": raw, "chain": raw["chain"], "block": block}[scope]["split"] = "validation"
    block["expert_only"]["context"] = {"split": "test"}
    with pytest.raises(ExperimentImportError, match="split"):
        import_experiment(_write_raw(tmp_path, "conflict.json", raw))


def test_plot_selection_inherits_run_settings_and_rejects_conflicts(tmp_path):
    raw = _normalized_archive(dataset="toy")
    raw["run"]["context"] = {"split": "validation"}
    path = _write_raw(tmp_path, "settings.json", raw)
    _, payload = report(path, tmp_path)
    context = payload["cohorts"][0]["context"]
    assert context["dataset"] == "toy" and context["split"] == "validation"
    raw["results"][0]["split"] = "test"
    with pytest.raises(ValueError, match="split"):
        report(_write_raw(tmp_path, "conflict.json", raw), tmp_path)


def test_normalized_failure_survives_import_comparison_and_plotting(tmp_path):
    from magere_eval.compare import build_comparison, load_experiment_rows
    from magere_eval.experiment_import import import_multiblock_metrics

    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    raw["chain"]["per_block"][1]["expert_only"]["status"] = "failed"
    imported = import_multiblock_metrics(raw, source_path="results.json")
    path = tmp_path / "import.json"
    path.write_text(json.dumps(imported.to_payload()), encoding="utf-8")
    rows = load_experiment_rows([path])
    assert [pair["block_index"] for pair in build_comparison(rows).by_block] == [0]
    _, payload = report(path, tmp_path)
    failed = _block_observation(payload, "route_top1_agreement", "expert_only", 1)
    assert failed["status"] == "failed"
    assert failed["value"] is None


def test_normalized_route_keeps_fixture_and_gate_status(tmp_path):
    from magere_eval.experiment_import import import_experiment

    result = import_experiment(FIXTURES / "route_preservation.sample.json")
    path = tmp_path / "route.json"
    path.write_text(json.dumps(result.to_payload()), encoding="utf-8")
    _, payload = report(path, tmp_path)
    cohort = payload["cohorts"][0]
    assert cohort["input_provenance"] == "fixture"
    observation = _block_observation(payload, "route_top1_agreement", "attention_only", 0)
    assert "gate status: fail" in observation["notes"]
