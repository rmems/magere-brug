from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from magere_eval.compare import (
    CompareError,
    build_comparison,
    load_experiment_rows,
    write_comparison_reports,
)
from magere_eval.experiment_import import import_experiment, write_import_reports


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_load_from_raw_experiment() -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    rows = load_experiment_rows([path])
    assert len(rows) == 4  # 2 blocks x 2 arms
    arms = {r["arm"] for r in rows}
    assert arms == {"expert_only", "fp16_control"}


def test_load_from_experiment_import_report(tmp_path: Path) -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    imported = import_experiment(path)
    write_import_reports(imported, tmp_path, run_id="cmp-src", formats=["json"])
    report = tmp_path / "json" / "cmp-src.experiment-import.json"
    rows = load_experiment_rows([report])
    assert len(rows) == 4


@pytest.mark.parametrize("scope", ["run", "rows", "both", "mismatch", "null", "version"])
def test_rejects_invalid_normalized_schemas(tmp_path: Path, scope: str) -> None:
    report = import_experiment(FIXTURES / "multiblock_metrics.sample.json").to_payload()
    unsupported = "magere_eval.multiblock_metrics.v99"
    if scope in ("run", "both"):
        report["run"]["schema"] = unsupported
    if scope in ("rows", "both"):
        for row in report["results"]:
            row["schema"] = unsupported
    if scope == "mismatch":
        report["results"][0]["schema"] = "magere_eval.route_preservation.v1"
    if scope == "null":
        report["results"][0]["schema"] = None
    if scope == "version":
        report["schema_version"] = 99
    path = tmp_path / "import.json"
    path.write_text(json.dumps(report))
    with pytest.raises(CompareError, match="schema"):
        load_experiment_rows([path])


@pytest.mark.parametrize("key", ["issue", "experiment_id", "both", "shared_trial"])
@pytest.mark.parametrize("normalized", [False, True])
def test_cross_file_pairs_respect_declared_experiment_ids(
    tmp_path: Path, normalized: bool, key: str
) -> None:
    paths = []
    for arm in ("expert_only", "fp16_control"):
        raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
        raw["model_family"] = "toy"
        raw["provenance"] = {
            "both": {"issue": "same", "experiment_id": arm},
            "shared_trial": {"issue": arm, "experiment_id": "same"},
        }.get(key, {key: arm})
        for entry in raw["chain"]["per_block"]:
            entry.pop("expert_only" if arm == "fp16_control" else "fp16_control")
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(raw))
        if normalized:
            report = import_experiment(path).to_payload()
            if key == "both":
                assert report["benchmark_linkage"]["experiment_id"] == arm
                assert report["results"][0]["extra_experiment_id"] == arm
            path.write_text(json.dumps(report))
        paths.append(path)
    rows = load_experiment_rows(paths)
    with pytest.raises(CompareError, match="experiment_id|issue"):
        build_comparison(rows)
    for row in rows:
        row["extra_experiment_id"] = "shared"
        row["extra_issue"] = "shared"
    assert len(build_comparison(rows).by_block) == 2


def test_build_comparison_deltas() -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    rows = load_experiment_rows([path])
    result = build_comparison(rows)
    assert "expert_only" in result.arms
    assert "fp16_control" in result.arms
    assert len(result.by_block) == 2

    b0 = next((r for r in result.by_block if r["block_index"] == 0), None)
    assert b0 is not None, "block_index=0 not found in result.by_block"
    assert b0["baseline_route_top1_agreement"] == pytest.approx(0.999)
    assert b0["treatment_route_top1_agreement"] == pytest.approx(1.0)
    assert b0["delta_route_top1_agreement"] == pytest.approx(1.0 - 0.999)
    assert b0["treatment_resid_in_drift"] == pytest.approx(0.0)
    assert b0["baseline_block_output_cosine"] == pytest.approx(0.9999)

    b1 = next((r for r in result.by_block if r["block_index"] == 1), None)
    assert b1 is not None, "block_index=1 not found in result.by_block"
    assert b1["treatment_resid_in_drift"] == pytest.approx(0.277)
    assert b1["delta_resid_in_drift"] == pytest.approx(0.277 - 0.0)


def test_duplicate_block_arm_raises() -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "route_top1_agreement": 1.0},
        {"arm": "fp16_control", "block_index": 0, "route_top1_agreement": 0.9},
        {"arm": "expert_only", "block_index": 0, "route_top1_agreement": 0.8},
    ]
    with pytest.raises(CompareError, match="duplicate row"):
        build_comparison(rows)


def test_missing_arm_raises() -> None:
    rows = [{"arm": "expert_only", "block_index": 0, "route_top1_agreement": 0.8}]
    with pytest.raises(CompareError, match="both arms"):
        build_comparison(rows)


def test_incomplete_block_pairs_are_skipped() -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0},
        {"arm": "expert_only", "block_index": 1},
        {"arm": "fp16_control", "block_index": 2, "route_top1_agreement": 1.0},
        {"arm": "expert_only", "block_index": 2, "route_top1_agreement": 0.9},
    ]
    result = build_comparison(rows)
    assert [row["block_index"] for row in result.by_block] == [2]


def test_pairs_without_comparable_metrics_raise() -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "label": "baseline"},
        {"arm": "expert_only", "block_index": 0, "label": "treatment"},
    ]
    with pytest.raises(CompareError, match="no baseline/treatment block pairs"):
        build_comparison(rows)


def test_incompatible_pairing_context_raises() -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "tokens": 128, "seed": 1},
        {"arm": "expert_only", "block_index": 0, "tokens": 256, "seed": 1},
    ]
    with pytest.raises(CompareError, match="incompatible comparison context"):
        build_comparison(rows)


def test_cross_file_pairs_require_complete_context() -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "source_path": "base.json", "model_family": "grok-1", "route_top1_agreement": 1.0},
        {"arm": "expert_only", "block_index": 0, "source_path": "treatment.json", "model_family": "grok-1", "route_top1_agreement": 0.9},
    ]
    with pytest.raises(CompareError, match="insufficient comparison context"):
        build_comparison(rows)


@pytest.mark.parametrize("invalid", [True, "NaN", "Infinity"])
def test_nonfinite_or_boolean_metrics_are_not_comparable(invalid: object) -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "route_top1_agreement": invalid},
        {"arm": "expert_only", "block_index": 0, "route_top1_agreement": invalid},
    ]
    with pytest.raises(CompareError, match="no baseline/treatment block pairs"):
        build_comparison(rows)


def test_flat_rows_sort_mixed_block_types() -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "route_top1_agreement": 1.0},
        {"arm": "expert_only", "block_index": 0, "route_top1_agreement": 0.9},
        {"arm": "fp16_control", "block_index": "1", "route_top1_agreement": 1.0},
        {"arm": "expert_only", "block_index": "1", "route_top1_agreement": 0.9},
    ]
    assert len(build_comparison(rows).rows) == 4


def test_baseline_pack_provenance_is_preserved() -> None:
    rows = [
        {"arm": "expert_only", "block_index": 0, "route_top1_agreement": 1.0, "pack_basename": "baseline.bin"},
        {"arm": "fp16_control", "block_index": 0, "route_top1_agreement": 0.9},
    ]
    result = build_comparison(rows, baseline_arm="expert_only", treatment_arm="fp16_control")
    assert result.by_block[0]["baseline_pack_basename"] == "baseline.bin"


def test_identical_comparison_arms_raise() -> None:
    with pytest.raises(CompareError, match="must be different"):
        build_comparison([], baseline_arm="fp16_control", treatment_arm="fp16_control")


def test_write_comparison_reports(tmp_path: Path) -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    rows = load_experiment_rows([path])
    result = build_comparison(rows)
    written = write_comparison_reports(
        result, tmp_path, run_id="cmp-test", formats=["json", "csv", "markdown"]
    )
    assert written["json"].is_file()
    assert written["csv"].is_file()
    assert written["markdown"].is_file()
    payload = json.loads(written["json"].read_text(encoding="utf-8"))
    assert len(payload["by_block"]) == 2
    assert payload["by_block"][0]["input_provenance"] == "fixture"
    assert "fixture" in written["csv"].read_text()
    assert "fixture" in written["markdown"].read_text()
    md = written["markdown"].read_text(encoding="utf-8")
    assert "Quantization comparison" in md
    assert "Baseline arm: fp16_control" in md
    assert "Treatment arm: expert_only" in md
    assert "d_top1" in md
    assert "top2_base" in md
    assert "0.9990" in md
    assert "Deltas: treatment - baseline" in md


def test_report_json_rows_have_no_non_finite_values(tmp_path: Path) -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "route_top1_agreement": 0.999, "seconds": float("nan")},
        {"arm": "expert_only", "block_index": 0, "route_top1_agreement": 1.0, "seconds": float("inf"),
         "extra_mode": {"ratios": [float("-inf"), 0.5]}},
    ]
    result = build_comparison(rows)
    written = write_comparison_reports(result, tmp_path, run_id="nan-rows", formats=["json"])

    def reject_constant(name: str) -> float:
        raise AssertionError(f"non-standard JSON constant in report: {name}")

    payload = json.loads(
        written["json"].read_text(encoding="utf-8"), parse_constant=reject_constant
    )
    assert [row["seconds"] for row in payload["rows"]] == [None, None]
    treatment = next(row for row in payload["rows"] if row["arm"] == "expert_only")
    assert treatment["extra_mode"] == {"ratios": [None, 0.5]}
    assert payload["by_block"][0]["delta_route_top1_agreement"] == pytest.approx(0.001)
    assert all(row["seconds"] is None for row in result.rows)


def test_overflowing_delta_is_not_serialized_as_infinity(tmp_path: Path) -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "resid_in_drift": -1.7e308},
        {"arm": "expert_only", "block_index": 0, "resid_in_drift": 1.7e308},
    ]
    result = build_comparison(rows)
    assert result.by_block[0]["delta_resid_in_drift"] is None
    written = write_comparison_reports(result, tmp_path, run_id="overflow")
    for path in written.values():
        text = path.read_text(encoding="utf-8")
        assert "Infinity" not in text
        assert "inf" not in text


@pytest.mark.parametrize(
    "run_id",
    [
        "/absolute",
        "../../traversal",
        "..",
        ".hidden",
        "nested/run",
        "nested\\run",
        "-leading-dash",
        "",
        "trailing\n",
        "nul\x00byte",
        "x" * 129,
    ],
)
def test_unsafe_run_ids_are_rejected(tmp_path: Path, run_id: str) -> None:
    rows = load_experiment_rows([FIXTURES / "multiblock_metrics.sample.json"])
    result = build_comparison(rows)
    with pytest.raises(CompareError, match="run id"):
        write_comparison_reports(result, tmp_path, run_id=run_id)
    assert list(tmp_path.iterdir()) == []


def test_traversal_run_id_cannot_escape_output_dir(tmp_path: Path) -> None:
    rows = load_experiment_rows([FIXTURES / "multiblock_metrics.sample.json"])
    result = build_comparison(rows)
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    (tmp_path / "escaped.compare.md").write_text("keep me", encoding="utf-8")
    with pytest.raises(CompareError, match="run id"):
        write_comparison_reports(
            result, output_dir, run_id="../escaped", formats=["markdown"]
        )
    assert (tmp_path / "escaped.compare.md").read_text(encoding="utf-8") == "keep me"
    assert list(output_dir.iterdir()) == []


@pytest.mark.parametrize(
    "run_id", ["cmp-test", "20260101T000000.000Z-compare", "run_1.v2"]
)
def test_safe_run_ids_are_accepted(tmp_path: Path, run_id: str) -> None:
    rows = load_experiment_rows([FIXTURES / "multiblock_metrics.sample.json"])
    result = build_comparison(rows)
    written = write_comparison_reports(result, tmp_path, run_id=run_id, formats=["json"])
    assert written["json"] == tmp_path / "json" / f"{run_id}.compare.json"
    assert written["json"].is_file()


def test_reports_validate_all_formats_before_writing(tmp_path: Path) -> None:
    rows = load_experiment_rows([FIXTURES / "multiblock_metrics.sample.json"])
    result = build_comparison(rows)
    with pytest.raises(CompareError, match="unsupported report format"):
        write_comparison_reports(result, tmp_path, run_id="partial", formats=["json", "bogus"])
    assert not (tmp_path / "json" / "partial.compare.json").exists()


def test_comparison_csv_escapes_formula_metadata(tmp_path: Path) -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "label": "=evil()", "route_top1_agreement": 1.0},
        {"arm": "expert_only", "block_index": 0, "label": "+evil()", "route_top1_agreement": 0.9},
    ]
    result = build_comparison(rows)
    written = write_comparison_reports(result, tmp_path, run_id="csv-safe", formats=["csv"])
    csv_text = written["csv"].read_text(encoding="utf-8")
    assert "'=evil()" in csv_text
    assert "'+evil()" in csv_text


def test_comparison_csv_escapes_control_formula_prefixes(tmp_path: Path) -> None:
    rows = [
        {"arm": "fp16_control", "block_index": 0, "label": "\t=evil()", "route_top1_agreement": 1.0},
        {"arm": "expert_only", "block_index": 0, "label": "\r=evil()", "route_top1_agreement": 0.9},
    ]
    result = build_comparison(rows)
    path = write_comparison_reports(result, tmp_path, run_id="csv-controls", formats=["csv"])["csv"]
    csv_bytes = path.read_bytes()
    assert b"'\t=evil()" in csv_bytes
    assert b"'\r=evil()" in csv_bytes


def test_empty_inputs_fail() -> None:
    with pytest.raises(CompareError, match="at least one"):
        load_experiment_rows([])


def test_cli_main(tmp_path: Path) -> None:
    from scripts.compare_runs import main

    src = FIXTURES / "multiblock_metrics.sample.json"
    rc = main(
        [
            "--input",
            str(src),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli-cmp",
        ]
    )
    assert rc == 0
    assert (tmp_path / "json" / "cli-cmp.compare.json").is_file()
    assert (tmp_path / "markdown" / "cli-cmp.compare.md").is_file()


def test_cli_rejects_traversal_run_id(tmp_path: Path) -> None:
    from scripts.compare_runs import main

    rc = main(
        [
            "--input",
            str(FIXTURES / "multiblock_metrics.sample.json"),
            "--output-dir",
            str(tmp_path / "nested" / "reports"),
            "--run-id",
            "../../pwned",
        ]
    )
    assert rc == 1
    assert not list(tmp_path.rglob("*pwned*"))


def test_cli_default_run_id_is_a_safe_filename(tmp_path: Path) -> None:
    from scripts.compare_runs import main

    rc = main(
        [
            "--input",
            str(FIXTURES / "multiblock_metrics.sample.json"),
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    reports = list((tmp_path / "json").iterdir())
    assert len(reports) == 1
    assert reports[0].name.endswith(".compare.json")


def test_cli_loads_custom_selected_arms(tmp_path: Path) -> None:
    from scripts.compare_runs import main

    payload = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    for block in payload["chain"]["per_block"]:
        block["z_control"] = block.pop("fp16_control")
        block["a_quant"] = block.pop("expert_only")
    source = tmp_path / "custom-arms.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    rc = main(
        [
            "--input",
            str(source),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "custom-arms",
            "--baseline-arm",
            "z_control",
            "--treatment-arm",
            "a_quant",
        ]
    )
    assert rc == 0
    markdown = (tmp_path / "markdown" / "custom-arms.compare.md").read_text()
    assert "Baseline arm: z_control" in markdown
    assert "Treatment arm: a_quant" in markdown
    rows = load_experiment_rows([source], arms=("z_control", "a_quant"))
    result = build_comparison(rows, baseline_arm="z_control", treatment_arm="a_quant")
    assert result.by_block[0]["baseline_scale_source"] is None


def test_legacy_report_fp_control_pack_provenance_is_normalized(tmp_path: Path) -> None:
    """A report written before the importer fix must not leak pack provenance.

    Such a report carries the treatment pack's metadata on its ``fp16_control``
    rows; loading it bypasses the importer, so the loader has to clear the
    fields itself or the comparison publishes them as baseline provenance.
    """
    legacy = {
        "results": [
            {
                "arm": "fp16_control",
                "block_index": 0,
                "label": "fp16_control",
                "model_family": "grok-1",
                "tokens": 8,
                "seed": 1,
                "route_top1_agreement": 1.0,
                "scale_source": "LEGACY_SCALE",
                "artifact_version": 3,
                "sparsity": 0.5,
                "pack_basename": "ternary-pack-v3",
            },
            {
                "arm": "expert_only",
                "block_index": 0,
                "label": "expert_only",
                "model_family": "grok-1",
                "tokens": 8,
                "seed": 1,
                "route_top1_agreement": 0.9,
                "scale_source": "per_tensor",
                "artifact_version": 3,
                "sparsity": 0.5,
                "pack_basename": "ternary-pack-v3",
            },
        ]
    }
    report = tmp_path / "legacy.experiment-import.json"
    report.write_text(json.dumps(legacy), encoding="utf-8")

    rows = load_experiment_rows([report])
    control = next(r for r in rows if r["arm"] == "fp16_control")
    assert control["pack_basename"] is None
    assert control["artifact_version"] is None
    assert control["scale_source"] is None
    assert control["sparsity"] is None

    entry = build_comparison(rows).by_block[0]
    assert entry["baseline_pack_basename"] is None
    assert entry["baseline_artifact_version"] is None
    assert entry["baseline_scale_source"] is None
    # The treatment arm keeps its own provenance.
    assert entry["treatment_pack_basename"] == "ternary-pack-v3"


def test_legacy_report_normalization_keeps_treatment_control_provenance(
    tmp_path: Path,
) -> None:
    """Only ``fp16_control`` rows are normalized, whichever arm role they take."""
    legacy = {
        "results": [
            {
                "arm": "expert_only",
                "block_index": 0,
                "route_top1_agreement": 1.0,
                "pack_basename": "ternary-pack-v3",
            },
            {
                "arm": "fp16_control",
                "block_index": 0,
                "route_top1_agreement": 0.9,
                "pack_basename": "leaked.bin",
            },
        ]
    }
    report = tmp_path / "legacy-swapped.experiment-import.json"
    report.write_text(json.dumps(legacy), encoding="utf-8")

    rows = load_experiment_rows([report])
    entry = build_comparison(
        rows, baseline_arm="expert_only", treatment_arm="fp16_control"
    ).by_block[0]
    assert entry["baseline_pack_basename"] == "ternary-pack-v3"
    assert entry["treatment_pack_basename"] is None


def test_metric_too_large_for_a_float_is_not_comparable() -> None:
    """A JSON integer beyond the float range must be dropped, not crash.

    ``float(10**400)`` raises ``OverflowError`` rather than returning a
    non-finite value, so it needs the same treatment as NaN and Infinity.
    """
    huge = 10**400
    rows = [
        {"arm": "fp16_control", "block_index": 0, "route_top1_agreement": huge},
        {"arm": "expert_only", "block_index": 0, "route_top1_agreement": huge},
    ]
    with pytest.raises(CompareError, match="no baseline/treatment block pairs"):
        build_comparison(rows)


def test_overflowing_metric_does_not_crash_the_cli(tmp_path: Path) -> None:
    from scripts.compare_runs import main

    payload = json.loads(
        (FIXTURES / "multiblock_metrics.sample.json").read_text(encoding="utf-8")
    )
    payload["chain"]["per_block"][0]["expert_only"]["seconds"] = 10**400
    source = tmp_path / "overflowing-metric.json"
    source.write_text(json.dumps(payload), encoding="utf-8")

    rc = main(
        [
            "--input",
            str(source),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "overflow-cli",
            "--formats",
            "json",
        ]
    )
    assert rc == 0
    report = json.loads(
        (tmp_path / "json" / "overflow-cli.compare.json").read_text(encoding="utf-8")
    )
    block0 = next(b for b in report["by_block"] if b["block_index"] == 0)
    assert block0["treatment_seconds"] is None
    assert block0["delta_seconds"] is None


def test_default_run_ids_do_not_collide_within_one_millisecond() -> None:
    """Parallel matrix jobs must not resolve to the same report paths."""
    from scripts.compare_runs import _default_run_id

    fixed = 1_767_225_600.123
    with mock.patch("scripts.compare_runs.time.time", return_value=fixed):
        ids = {_default_run_id() for _ in range(64)}
    assert len(ids) == 64, "default run ids collide when the clock does not advance"


def test_default_run_id_is_accepted_as_a_report_run_id(tmp_path: Path) -> None:
    from scripts.compare_runs import _default_run_id

    run_id = _default_run_id()
    result = build_comparison(
        load_experiment_rows([FIXTURES / "multiblock_metrics.sample.json"])
    )
    written = write_comparison_reports(
        result, tmp_path, run_id=run_id, formats=["json"]
    )
    assert written["json"] == tmp_path / "json" / f"{run_id}.compare.json"
    assert written["json"].is_file()


def test_same_source_label_does_not_merge_different_inputs(tmp_path):
    paths = []
    for arm in ("expert_only", "fp16_control"):
        path = tmp_path / f"{arm}.json"
        row = {"arm": arm, "block_index": 0, "source_path": "metrics.json", "route_top1_agreement": 1}
        path.write_text(json.dumps({"results": [row]}))
        paths.append(path)
    with pytest.raises(CompareError, match="insufficient comparison context"):
        build_comparison(load_experiment_rows(paths))
