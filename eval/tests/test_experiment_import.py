from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import pytest

from magere_eval.compare import CompareError, build_comparison, load_experiment_rows
from magere_eval.experiment_import import (
    PACK_PROVENANCE_FIELDS,
    SCHEMA_MULTIBLOCK_V1,
    SCHEMA_ROUTE_PRESERVATION_V1,
    ExperimentKind,
    ExperimentImportError,
    detect_experiment_kind,
    import_experiment,
    write_import_reports,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_detect_multiblock_kind() -> None:
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_text())
    assert detect_experiment_kind(raw) is ExperimentKind.MULTIBLOCK


def test_detect_route_preservation_kind() -> None:
    raw = json.loads((FIXTURES / "route_preservation.sample.json").read_text())
    assert detect_experiment_kind(raw) is ExperimentKind.ROUTE_PRESERVATION


@pytest.mark.parametrize("fixture", ["multiblock_metrics", "route_preservation"])
def test_import_preserves_only_reported_model_family(tmp_path: Path, fixture: str) -> None:
    raw = json.loads((FIXTURES / f"{fixture}.sample.json").read_text())
    path = tmp_path / "experiment.json"
    raw["model_family"] = "olmoe"
    path.write_text(json.dumps(raw))
    assert {row.model_family for row in import_experiment(path).rows} == {"olmoe"}
    del raw["model_family"]
    path.write_text(json.dumps(raw))
    assert {row.model_family for row in import_experiment(path).rows} == {None}


@pytest.mark.parametrize("block", [None, 1.5, True, -1, 1])
def test_reject_unidentified_or_duplicate_blocks(tmp_path: Path, block) -> None:
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    raw["chain"]["per_block"][0]["block"] = block
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ExperimentImportError, match="block indices"):
        import_experiment(path)


def test_import_multiblock_rows() -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    result = import_experiment(path)
    assert result.kind is ExperimentKind.MULTIBLOCK
    assert result.schema == SCHEMA_MULTIBLOCK_V1
    # 2 blocks x 2 arms
    assert len(result.rows) == 4

    by_arm = {(r.block_index, r.arm): r for r in result.rows}
    b0_expert = by_arm[0, "expert_only"]
    assert b0_expert.route_top1_agreement == pytest.approx(1.0)
    assert b0_expert.route_top2_agreement == pytest.approx(1.0)
    assert b0_expert.block_output_cosine == pytest.approx(0.963572)
    assert b0_expert.resid_in_drift == pytest.approx(0.0)
    assert b0_expert.expert_load_js == pytest.approx(0.0)
    assert b0_expert.scale_source == "per_tensor"
    assert b0_expert.artifact_version == 3
    assert b0_expert.sparsity == pytest.approx(0.65)
    assert b0_expert.tokens == 128
    assert b0_expert.seed == 20260806
    assert b0_expert.pack_basename == "block_000-attention_plus_expert.bin"

    b0_fp16 = by_arm[0, "fp16_control"]
    assert b0_fp16.scale_source is None
    assert b0_fp16.artifact_version is None
    assert b0_fp16.sparsity is None
    assert b0_fp16.pack_basename is None

    b1_expert = by_arm[1, "expert_only"]
    assert b1_expert.route_top1_agreement == pytest.approx(0.887695)
    assert b1_expert.resid_in_drift == pytest.approx(0.277)


def test_import_multiblock_expert_only_four_blocks() -> None:
    """Compatibility fixture shaped like #68 expert-only chain (4 blocks)."""
    path = FIXTURES / "multiblock_expert_only_4block.sample.json"
    result = import_experiment(path, arms=("expert_only",))
    assert len(result.rows) == 4
    by_block = {r.block_index: r for r in result.rows}
    assert by_block[0].route_top1_agreement == pytest.approx(1.0)
    assert by_block[0].resid_in_drift == pytest.approx(0.0)
    assert by_block[3].route_top1_agreement == pytest.approx(0.52832)
    assert by_block[3].resid_in_drift == pytest.approx(0.498)
    assert by_block[3].block_output_cosine == pytest.approx(0.839144)
    assert result.decision is not None
    assert result.decision.get("decision") == 3


def test_preserve_zero_top2_agreement() -> None:
    raw = {
        "chain": {
            "tokens": 8,
            "token_seed": 1,  # nosec B105 - numeric experiment RNG seed.
            "per_block": [
                {
                    "block": 0,
                    "expert_only": {
                        "router_top1_agreement": 0.5,
                        "router_top2_set_agreement": 0.0,
                        "router_topk_set_agreement": 0.9,
                        "block_output_cosine": 0.8,
                        "residual_drift_relative_norm": 0.1,
                    },
                }
            ],
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "z.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        row = import_experiment(path, arms=("expert_only",)).rows[0]
        assert row.route_top2_agreement == pytest.approx(0.0)


@pytest.mark.parametrize("version", ["v99", True])
def test_reject_unsupported_schema_version(version: object) -> None:
    raw = {
        "peira_import_schema": version,
        "chain": {"per_block": [{"block": 0, "expert_only": {}}]},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad-ver.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ExperimentImportError, match="unsupported peira_import_schema"):
            import_experiment(path)


def _write_experiment(tmp: str, raw: dict) -> Path:
    path = Path(tmp) / "experiment.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_reject_unsupported_version_under_prerename_key() -> None:
    """combine_import_schema is probed only to reject declared bad versions."""
    raw = {
        "combine_import_schema": 2,
        "chain": {"per_block": [{"block": 0, "expert_only": {}}]},
    }
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ExperimentImportError, match="unsupported peira_import_schema"):
            import_experiment(_write_experiment(tmp, raw))


def test_prerename_version_key_does_not_override_schema_version() -> None:
    """A supported combine_import_schema value must not hide schema_version."""
    raw = {
        "combine_import_schema": 1,
        "schema_version": 2,
        "chain": {"per_block": [{"block": 0, "expert_only": {}}]},
    }
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ExperimentImportError, match="unsupported peira_import_schema"):
            import_experiment(_write_experiment(tmp, raw))


def test_malformed_prerename_version_is_experiment_error_not_typeerror() -> None:
    """An array under the pre-rename key must not traceback past ExperimentImportError."""
    raw = {
        "peira_import_schema": 1,
        "combine_import_schema": [],
        "chain": {"per_block": [{"block": 0, "expert_only": {}}]},
    }
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ExperimentImportError, match="unsupported peira_import_schema"):
            import_experiment(_write_experiment(tmp, raw))


def test_reject_explicit_null_schema_version() -> None:
    """A declared null version is not an unversioned v1 input."""
    raw = {
        "schema_version": None,
        "chain": {"per_block": [{"block": 0, "expert_only": {}}]},
    }
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ExperimentImportError, match="unsupported peira_import_schema"):
            import_experiment(_write_experiment(tmp, raw))


def test_null_version_falls_back_to_later_key() -> None:
    raw = {
        "peira_import_schema": None,
        "schema_version": 1,
        "chain": {
            "per_block": [
                {"block": 0, "expert_only": {"router_top1_agreement": 0.5}}
            ]
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        result = import_experiment(_write_experiment(tmp, raw), arms=("expert_only",))
        assert len(result.rows) == 1


@pytest.mark.parametrize("run_id", ["../outside", "nested/run", ""])
def test_import_rejects_invalid_report_id(tmp_path: Path, run_id: str) -> None:
    result = import_experiment(FIXTURES / "route_preservation.sample.json")
    with pytest.raises(ExperimentImportError, match="run id"):
        write_import_reports(result, tmp_path, run_id=run_id)
    assert not list(tmp_path.iterdir())


def test_reject_unsupported_report_format() -> None:
    path = FIXTURES / "route_preservation.sample.json"
    result = import_experiment(path)
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ExperimentImportError, match="unsupported report formats"):
            write_import_reports(result, Path(tmp), formats=["xml"])


def test_import_multiblock_arm_filter() -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    result = import_experiment(path, arms=("expert_only",))
    assert len(result.rows) == 2
    assert all(r.arm == "expert_only" for r in result.rows)


@pytest.mark.parametrize("fixture,section,field", [
    ("route_preservation", "pilot", "tokens"),
    ("route_preservation", "pilot", "seed"),
    ("multiblock_metrics", "chain", "tokens"),
    ("multiblock_metrics", "chain", "token_seed"),
])
@pytest.mark.parametrize("value", [256.9, True])
def test_import_rejects_invalid_pairing_context(tmp_path, fixture, section, field, value):
    raw = json.loads((FIXTURES / f"{fixture}.sample.json").read_bytes())
    raw[section][field] = value
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ExperimentImportError, match=field):
        import_experiment(path)


@pytest.mark.parametrize("block", [None, True, 1.9, -1, "1"])
def test_route_block_must_be_a_nonnegative_integer(tmp_path: Path, block) -> None:
    raw = json.loads((FIXTURES / "route_preservation.sample.json").read_bytes())
    raw["pilot"]["block"] = block
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ExperimentImportError, match="pilot.block"):
        import_experiment(path)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("field", ["experiment_id", "issue"])
def test_route_comparison_rejects_conflicting_identity(tmp_path: Path, normalized, field) -> None:
    paths = []
    for arm in ("fp16_control", "expert_only"):
        raw = json.loads((FIXTURES / "route_preservation.sample.json").read_bytes())
        raw["pilot"]["mode"] = arm
        raw["provenance"] = {"experiment_id": "trial", "issue": "same", field: arm}
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(raw))
        if normalized:
            payload = import_experiment(path).to_payload()
            assert payload["provenance"][field] == arm
            assert payload["results"][0][f"extra_{field}"] == arm
            path.write_text(json.dumps(payload))
        paths.append(path)
    with pytest.raises(CompareError, match=field):
        build_comparison(load_experiment_rows(paths))


@pytest.mark.parametrize("field,value", [("tokens", 256.9), ("seed", True)])
def test_rejects_invalid_normalized_context(tmp_path: Path, field, value) -> None:
    payload = import_experiment(FIXTURES / "multiblock_metrics.sample.json").to_payload()
    for row in payload["results"]:
        row[field] = value
    path = tmp_path / "import.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(CompareError, match=field):
        build_comparison(load_experiment_rows([path]))


@pytest.mark.parametrize("field", ["issue", "experiment_id"])
@pytest.mark.parametrize("declared", [True, False])
def test_single_report_rejects_conflicting_row_identity(tmp_path: Path, field, declared) -> None:
    payload = import_experiment(FIXTURES / "multiblock_metrics.sample.json").to_payload()
    payload["provenance"] = {field: "trial-A"} if declared else {}
    for row in payload["results"]:
        row[f"extra_{field}"] = "trial-A" if row["arm"] == "fp16_control" else "trial-B"
    path = tmp_path / "import.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(CompareError, match=field):
        build_comparison(load_experiment_rows([path]))


@pytest.mark.parametrize("source", ["raw", "normalized", "legacy"])
def test_issue_label_does_not_conflict_with_declared_trial(tmp_path: Path, source: str) -> None:
    paths = []
    for arm in ("fp16_control", "expert_only"):
        raw = json.loads((FIXTURES / "route_preservation.sample.json").read_bytes())
        raw["pilot"]["mode"] = arm
        raw["provenance"] = {"issue": "#72"}
        if arm == "fp16_control":
            raw["provenance"]["experiment_id"] = "trial-42"
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(raw))
        if source != "raw":
            payload = import_experiment(path).to_payload()
            if arm == "expert_only" and source == "legacy":
                payload["results"][0]["extra_experiment_id"] = "#72"
            path.write_text(json.dumps(payload))
        paths.append(path)
    result = build_comparison(load_experiment_rows(paths))
    assert len(result.by_block) == 1
    assert {row["extra_experiment_id"] for row in result.rows} == {"trial-42", None}
    assert {row["extra_issue"] for row in result.rows} == {"#72"}


def test_legacy_route_arm_labels_are_not_trial_ids(tmp_path: Path) -> None:
    paths = []
    for arm in ("fp16_control", "expert_only"):
        payload = import_experiment(FIXTURES / "route_preservation.sample.json").to_payload()
        assert "experiment_id" not in payload["provenance"]
        payload["provenance"]["experiment_id"] = f"route-preservation-block0-{arm}"
        row = payload["results"][0]
        row["arm"] = arm
        del row["extra_experiment_id"], row["extra_issue"]
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(payload))
        paths.append(path)
    paired = build_comparison(load_experiment_rows(paths))
    assert paired.by_block[0]["delta_route_top1_agreement"] == 0


def test_duplicate_gate_cannot_override_an_observed_failure(tmp_path) -> None:
    raw = json.loads((FIXTURES / "route_preservation.sample.json").read_bytes())
    raw["summary"].append({**raw["summary"][0], "observed": None, "status": "passed"})
    path = tmp_path / "gates.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ExperimentImportError, match="duplicate"):
        import_experiment(path)


def test_import_route_preservation() -> None:
    path = FIXTURES / "route_preservation.sample.json"
    result = import_experiment(path)
    assert result.kind is ExperimentKind.ROUTE_PRESERVATION
    assert result.schema == SCHEMA_ROUTE_PRESERVATION_V1
    assert len(result.rows) == 1
    row = result.rows[0]
    assert row.block_index == 0
    assert row.arm == "attention_only"
    assert row.route_top1_agreement == pytest.approx(0.6396484375)
    assert row.route_top2_agreement == pytest.approx(0.421142578125)
    assert row.block_output_cosine == pytest.approx(0.8492034016757434)
    assert row.resid_in_drift == pytest.approx(0.5341102824225851)
    assert row.expert_load_js == pytest.approx(0.11021330045422195)
    assert row.scale_source == "least_squares"
    assert row.artifact_version == 1
    assert row.tokens == 256


def test_route_control_keeps_measurements_without_quantization_metadata(tmp_path: Path) -> None:
    raw = json.loads((FIXTURES / "route_preservation.sample.json").read_text())
    raw["pilot"]["mode"] = "fp16_control"
    path = tmp_path / "control.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    row = import_experiment(path).rows[0]
    assert row.arm == "fp16_control"
    assert row.route_top1_agreement == pytest.approx(0.6396484375)
    assert all(getattr(row, field) is None for field in PACK_PROVENANCE_FIELDS)


def test_binary_artifact_is_rejected_as_invalid_experiment_json(tmp_path: Path) -> None:
    path = tmp_path / "model.bin"
    path.write_bytes(b"\xff\x00")
    with pytest.raises(ExperimentImportError, match="invalid JSON"):
        import_experiment(path)


def test_unknown_shape_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.json"
        path.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
        with pytest.raises(ExperimentImportError, match="unknown"):
            import_experiment(path)


@pytest.mark.parametrize("field,other", [
    ("extra_experiment_id", "trial-B"), ("extra_issue", "other"),
    ("schema", SCHEMA_ROUTE_PRESERVATION_V1), ("tokens", 512), ("seed", 2),
    ("model_family", "another-model"),
])
def test_complete_pairs_must_share_context_across_blocks(field, other) -> None:
    rows = [
        {"arm": arm, "block_index": block, "schema": SCHEMA_MULTIBLOCK_V1, "tokens": 128,
         "seed": 1, "model_family": "toy", "extra_experiment_id": "trial-A", "extra_issue": "one",
         "expert_load_js": value}
        for block in (0, 1)
        for arm, value in (("fp16_control", 0.05), ("expert_only", 0.2))
    ]
    for row in rows:
        if row["block_index"] == 1:
            row[field] = other
    with pytest.raises(CompareError, match=field.removeprefix("extra_")):
        build_comparison(rows)


@pytest.mark.parametrize("name", ["multiblock_metrics", "multiblock_expert_only_4block", "route_preservation"])
def test_fixture_marker_survives_standalone_csv(tmp_path, name) -> None:
    imported = import_experiment(FIXTURES / f"{name}.sample.json")
    path = write_import_reports(imported, tmp_path, formats=["csv"])["csv"]
    with path.open(newline="") as stream:
        assert {row["input_provenance"] for row in csv.DictReader(stream)} == {"fixture"}


@pytest.mark.parametrize("metric,column", [("expert_load_js", "d_js"), ("seconds", "d_seconds")])
def test_markdown_shows_the_only_shared_metric(tmp_path, metric, column) -> None:
    from magere_eval.compare import write_comparison_reports

    rows = [{"arm": arm, "block_index": 0, metric: i} for i, arm in enumerate(("fp16_control", "expert_only"))]
    result = build_comparison(rows)
    path = write_comparison_reports(result, tmp_path, run_id="pair", formats=["markdown"])["markdown"]
    text = path.read_text()
    assert column in text and "1.0000" in text


def _report_pair(tmp_path, schema=SCHEMA_MULTIBLOCK_V1):
    paths = []
    for index, arm in enumerate(("fp16_control", "expert_only")):
        path = tmp_path / f"{arm}.json"
        row = {"arm": arm, "model_family": "toy", "block_index": 0, "tokens": 32, "seed": 7,
               "source_path": "metrics.json", "route_top1_agreement": 0.9 - index * 0.4}
        run = {"schema": schema} if schema else {}
        path.write_text(json.dumps({"run": run, "results": [row]}))
        paths.append(path)
    return paths


@pytest.mark.parametrize("field,a,b", [
    ("dataset", "piqa", "lambada"), ("split", "validation-a", "validation-b"),
    ("sample_ids", ["a", "b"], ["a", "c"]),
])
@pytest.mark.parametrize("scope", ["row", "context", "run", "report", "multiblock_metrics", "route_preservation"])
def test_cross_report_inputs_must_agree(tmp_path, field, a, b, scope):
    paths = _report_pair(tmp_path)
    for path, value in zip(paths, [a, b], strict=True):
        if scope in ("multiblock_metrics", "route_preservation"):
            raw = json.loads((FIXTURES / f"{scope}.sample.json").read_bytes())
            if "pilot" in raw:
                raw["pilot"]["mode"] = path.stem
                raw[field] = value
            else:
                raw.update(model_family="toy", context={field: value})
            path.write_text(json.dumps(raw))
            payload = import_experiment(path, arms=(path.stem,)).to_payload()
        else:
            payload = json.loads(path.read_bytes())
            row = payload["results"][0]
            scopes = {"row": row, "context": row.setdefault("context", {}),
                      "run": payload["run"], "report": payload}
            scopes[scope][field] = value
        path.write_text(json.dumps(payload))
    with pytest.raises(CompareError, match=field):
        build_comparison(load_experiment_rows(paths))


def test_schema_required_only_for_independent_reports(tmp_path):
    paths = _report_pair(tmp_path, schema=None)
    with pytest.raises(CompareError, match="schema"):
        build_comparison(load_experiment_rows(paths))
    rows = [json.loads(path.read_bytes())["results"][0] for path in paths]
    paths[0].write_text(json.dumps({"results": rows}))
    assert len(build_comparison(load_experiment_rows(paths[:1])).by_block) == 1


def test_comparison_reports_distinguish_identical_source_labels(tmp_path):
    from magere_eval.compare import write_comparison_reports

    paths = _report_pair(tmp_path)
    result = build_comparison(load_experiment_rows(paths))
    written = write_comparison_reports(result, tmp_path, run_id="pair", formats=["json", "csv", "markdown"])
    report = json.loads(written["json"].read_bytes())
    ids = {str(path.resolve()) for path in paths}
    assert set(report["comparison"]["sources"]) == ids
    assert {row["input_report"] for row in report["rows"]} == ids
    assert {row["source_path"] for row in report["rows"]} == {"metrics.json"}
    assert "Sources: 2" in written["markdown"].read_text()
    with written["csv"].open(newline="") as stream:
        pair = next(csv.DictReader(stream))
    assert [pair[f"{arm}_input_report"] for arm in ("baseline", "treatment")] == list(map(str, paths))


def test_write_import_reports() -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    result = import_experiment(path, arms=("expert_only",))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        written = write_import_reports(
            result, out, formats=["json", "csv"], run_id="test-run-1"
        )
        assert written["json"].is_file()
        assert written["csv"].is_file()
        payload = json.loads(written["json"].read_text(encoding="utf-8"))
        assert payload["run"]["run_id"] == "test-run-1"
        assert payload["benchmark_linkage"]["report_path"]
        assert len(payload["results"]) == 2
        assert payload["results"][0]["route_top1_agreement"] == pytest.approx(1.0)
        csv_text = written["csv"].read_text(encoding="utf-8")
        assert "route_top1_agreement" in csv_text
        assert "expert_only" in csv_text


def test_cli_main(tmp_path: Path) -> None:
    from scripts.import_experiment import main

    src = FIXTURES / "route_preservation.sample.json"
    out = tmp_path / "reports"
    rc = main(
        [
            "--input",
            str(src),
            "--output-dir",
            str(out),
            "--run-id",
            "cli-test",
        ]
    )
    assert rc == 0
    assert (out / "json" / "cli-test.experiment-import.json").is_file()
    assert (out / "csv" / "cli-test.experiment-import.csv").is_file()


def test_legacy_issue_placeholder_restores_declared_trial(tmp_path: Path) -> None:
    payload = import_experiment(FIXTURES / "multiblock_metrics.sample.json").to_payload()
    payload["provenance"] = {"issue": "#72", "experiment_id": "trial-A"}
    for row in payload["results"]:
        del row["extra_issue"]
        row["extra_experiment_id"] = "#72"
    path = tmp_path / "old.json"
    path.write_text(json.dumps(payload))
    assert {row["extra_experiment_id"] for row in load_experiment_rows([path])} == {"trial-A"}


def test_multiblock_certification_survives_import(tmp_path: Path) -> None:
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    raw["provenance"] = {}
    raw["certification"] = {"basis": "fixture"}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(raw))
    payload = import_experiment(path).to_payload()
    assert payload["certification"] == raw["certification"]
    path.write_text(json.dumps(payload))
    result = build_comparison(load_experiment_rows([path]))
    assert {row["input_provenance"] for row in result.by_block} == {"fixture"}


def test_comparison_reads_each_raw_input_once(monkeypatch) -> None:
    path = FIXTURES / "multiblock_metrics.sample.json"
    original = Path.read_text
    reads = []

    def read_once(self, *args, **kwargs):
        if self == path:
            reads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_once)
    assert len(load_experiment_rows([path])) == 4
    assert reads == [path]


@pytest.mark.parametrize("top_k", [4, 2.5, 2.0, "2", True])
def test_topk_requires_k_two_and_booleans_are_not_metrics(tmp_path: Path, top_k) -> None:
    raw = json.loads((FIXTURES / "multiblock_metrics.sample.json").read_bytes())
    raw["chain"]["top_k"] = top_k
    metrics = raw["chain"]["per_block"][0]["expert_only"]
    metrics.pop("router_top2_set_agreement", None)
    metrics.update(
        router_topk_set_agreement=0.8,
        router_top1_agreement=True,
        moe_output_cosine=False,
        residual_stream_cosine=True,
        block_output_drift_relative_norm=True,
    )
    path = tmp_path / "input.json"
    path.write_text(json.dumps(raw))
    row = next(r for r in import_experiment(path).rows if r.block_index == 0 and r.arm == "expert_only")
    assert row.route_top1_agreement is None
    assert row.route_top2_agreement is None
    report = row.to_report_row()
    assert report["extra_moe_output_cosine"] is None
    assert report["extra_residual_stream_cosine"] is None
    assert report["extra_block_output_drift_relative_norm"] is None
