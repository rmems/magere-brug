from __future__ import annotations

import csv
import json
from inspect import Parameter, signature
from pathlib import Path

import pytest

from benchmarks.fixture_presets import MOCK_PERFORMANCE_PRESETS, mock_performance
from benchmarks.models import (
    MockModelAdapter,
    ModelSpec,
    QuantizationProfile,
    build_model_adapter,
    default_quantization_registry,
)
from magere_eval.evidence import Capability, EvidenceError, ExecutionKind, MetricStatus, load_evidence
from magere_eval.evidence_io import record_to_rows, records_from_rows


@pytest.mark.parametrize("source,fallback,origin", [
    ("hf", False, "unknown"), ("hf_cache", False, "unknown"), ("jsonl", True, "fixture"),
    ("jsonl", False, "unknown"), ("fixture", False, "fixture"),
])
def test_matrix_data_origin_is_independent_of_mock_execution(source, fallback, origin) -> None:
    record = load_evidence({"metrics": {"accuracy": 0.5}, "dataset_load_source": source,
                            "dataset_fallback": fallback})
    assert record.execution_kind is ExecutionKind.MOCK
    assert record.data_provenance.value == origin


@pytest.mark.parametrize("value", [True, False])
def test_versioned_metric_rejects_boolean_value(value) -> None:
    payload = load_evidence({"metrics": {"accuracy": 0.5}}).to_payload()
    payload["metrics"][0]["value"] = value
    with pytest.raises(EvidenceError, match="value"):
        load_evidence(payload)


def test_legacy_choice_entropy_is_not_router_telemetry() -> None:
    record = load_evidence({"metrics": {"accuracy": 0.5, "routing_entropy": 0.693}})
    assert record.metric("routing_entropy").status is MetricStatus.UNAVAILABLE
    assert record.metric("accuracy").value == 0.5


def test_truncated_evidence_csv_is_not_an_empty_record(tmp_path: Path) -> None:
    from magere_eval.evidence_io import read_evidence_csv, write_evidence_csv

    path = tmp_path / "metrics.csv"
    write_evidence_csv(path, [load_evidence({"metrics": {"accuracy": 0.5}})])
    with path.open(newline="") as stream:
        header, first, *_ = csv.reader(stream)
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows([header, first[:header.index("metric_name")]])
    with pytest.raises(EvidenceError, match="width"):
        read_evidence_csv(path)


def test_empty_metric_sentinel_cannot_hide_errors() -> None:
    payload = load_evidence({"metrics": {}}).to_payload()
    payload["metrics"] = []
    record = load_evidence(payload)
    rows = record_to_rows(record, record_ordinal=0)
    assert records_from_rows(rows) == [record]
    rows[0].update(status="error", reason="missing measurements")
    with pytest.raises(EvidenceError, match="metric_name"):
        records_from_rows(rows)


def test_default_profiles_carry_no_performance_numbers() -> None:
    registry = default_quantization_registry()
    for name in registry.supported_names():
        profile = registry.get(name)
        assert profile.speed_tps is None and profile.vram_gb is None


def test_mock_presets_cover_default_profiles_and_are_mock_only() -> None:
    registry = default_quantization_registry()
    for name in registry.supported_names():
        assert mock_performance(registry.get(name), ExecutionKind.MOCK) == MOCK_PERFORMANCE_PRESETS[name]
        for kind in (ExecutionKind.MEASURED, ExecutionKind.IMPORTED, ExecutionKind.METADATA_ONLY):
            with pytest.raises(ValueError, match="fixture-only"):
                mock_performance(registry.get(name), kind)


def test_unknown_profile_without_override_has_no_preset() -> None:
    profile = QuantizationProfile("x", "fp8", "x", 8, True, "n")
    with pytest.raises(ValueError, match="no mock performance preset"):
        mock_performance(profile, ExecutionKind.MOCK)


def test_preset_requires_an_explicit_execution_kind() -> None:
    assert signature(mock_performance).parameters["execution_kind"].default is Parameter.empty


def test_mock_adapter_declares_capabilities_independent_of_profile() -> None:
    profile = default_quantization_registry().get("ternary")
    adapter = build_model_adapter(ModelSpec("mock", "m"), profile)
    assert isinstance(adapter, MockModelAdapter)
    assert adapter.execution_kind is ExecutionKind.MOCK
    assert adapter.capabilities == {Capability.GENERATION, Capability.LIKELIHOOD}
    assert Capability.TEMPORAL not in adapter.capabilities
    assert Capability.TOOL_EXECUTION not in adapter.capabilities


def test_metadata_only_gguf_smoke_claims_no_performance(tmp_path: Path) -> None:
    from benchmarks.artifact_smoke import run_artifact_smoke
    manifest = tmp_path / "manifest.json"
    pack = tmp_path / "pack.gguf"
    pack.write_bytes(b"fixture")
    manifest.write_text(
        json.dumps({"model_name": "gguf-demo", "source_artifact": {"format": "gguf", "path": str(pack)}}),
        encoding="utf-8",
    )
    payload = run_artifact_smoke(manifest, tmp_path / "out", ["json", "csv"])
    assert payload["result"]["status"] == "success"
    assert payload["result"]["throughput_tps"] is None
    assert payload["result"]["peak_vram_gb"] is None
    record = load_evidence(payload["evidence"])
    for name in ("latency_ms", "accuracy", "throughput", "energy_j", "vram_gb"):
        metric = record.metric(name)
        assert metric.value is None and metric.status is MetricStatus.UNSUPPORTED
    written = json.loads(next((tmp_path / "out" / "json").glob("*.json")).read_text())
    assert written["evidence"] == payload["evidence"]


def test_failed_smoke_evidence_is_error_not_zero(tmp_path: Path) -> None:
    from benchmarks.artifact_smoke import run_artifact_smoke

    payload = run_artifact_smoke(tmp_path / "missing.json", tmp_path / "out", ["json"])
    record = load_evidence(payload["evidence"])
    assert record.execution_kind is ExecutionKind.METADATA_ONLY
    assert all(m.status is MetricStatus.ERROR and m.value is None for m in record.metrics)


def test_empty_failure_reason_still_yields_an_error_reason() -> None:
    from benchmarks.artifact_smoke import _SmokeFacts, _smoke_evidence

    record = load_evidence(_smoke_evidence(_SmokeFacts("r", None, failure_reason="")))
    assert all(m.status is MetricStatus.ERROR and m.reason == "artifact smoke failed" for m in record.metrics)


@pytest.mark.parametrize("invalid", [None, [], 0, "invalid"])
def test_invalid_evidence_cannot_promote_a_metadata_only_result(invalid) -> None:
    legacy = {"result": {"run_id": "binary", "status": "success"}}
    assert load_evidence(legacy).execution_kind is ExecutionKind.MOCK
    with pytest.raises(EvidenceError, match="object"):
        load_evidence({**legacy, "evidence": invalid})
    with pytest.raises(EvidenceError, match="object"):
        load_evidence({**legacy, "schema_version": 0, "evidence": invalid})


def test_smoke_report_file_reads_back_its_embedded_envelope(tmp_path: Path) -> None:
    from benchmarks.artifact_smoke import run_artifact_smoke
    from magere_eval.evidence_io import read_evidence_json

    payload = run_artifact_smoke(tmp_path / "missing.json", tmp_path / "out", ["json"])
    [record] = read_evidence_json(next((tmp_path / "out" / "json").glob("*.json")))
    assert record == load_evidence(payload["evidence"])
    assert record.execution_kind is ExecutionKind.METADATA_ONLY
    assert record.capabilities == ()
    assert all(m.status is MetricStatus.ERROR for m in record.metrics)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_mock_overrides_must_be_positive_and_finite(bad: float) -> None:
    for kwargs in ({"speed_tps": bad, "vram_gb": 1.0}, {"speed_tps": 1.0, "vram_gb": bad}):
        profile = QuantizationProfile("x", "fp8", "x", 8, True, "n", **kwargs)
        with pytest.raises(ValueError, match="finite and > 0"):
            mock_performance(profile, ExecutionKind.MOCK)


def test_smoke_data_provenance_distinguishes_bundled_from_supplied(tmp_path: Path) -> None:
    from benchmarks.artifact_smoke import run_artifact_smoke
    from magere_eval.evidence import DataProvenance

    artifact = tmp_path / "m.gguf"
    artifact.write_text("ok", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"model_name": "g", "source_artifact": {"format": "gguf", "path": str(artifact)}}),
        encoding="utf-8",
    )
    bundled = run_artifact_smoke(manifest, tmp_path / "a", ["json"])
    assert load_evidence(bundled["evidence"]).data_provenance is DataProvenance.FIXTURE
    sample = Path(__file__).resolve().parents[1] / "configs" / "datasets" / "lambada.sample.jsonl"
    supplied = run_artifact_smoke(manifest, tmp_path / "b", ["json"], dataset_path=sample)
    assert load_evidence(supplied["evidence"]).data_provenance is DataProvenance.UNKNOWN


def test_smoke_evidence_records_requested_budget_and_artifact_hash(tmp_path: Path) -> None:
    import hashlib

    from benchmarks.artifact_smoke import run_artifact_smoke

    artifact = tmp_path / "m.gguf"
    artifact.write_bytes(b"model-bytes" * 1000)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"model_name": "g", "source_artifact": {"format": "gguf", "path": str(artifact)}}),
        encoding="utf-8",
    )
    payload = run_artifact_smoke(manifest, tmp_path / "out", ["json"], max_samples=50)
    record = load_evidence(payload["evidence"])
    assert record.budget.max_samples == 50  # requested, not the dataset-limited count
    assert record.source_artifact_sha256 == hashlib.sha256(b"model-bytes" * 1000).hexdigest()


def test_smoke_evidence_leaves_hash_unset_without_a_local_file(tmp_path: Path) -> None:
    from benchmarks.artifact_smoke import _file_sha256

    assert _file_sha256(None) is None
    assert _file_sha256(str(tmp_path / "missing.bin")) is None


def test_artifact_hash_is_bounded_and_skipped_on_failure(tmp_path: Path) -> None:
    from benchmarks import artifact_smoke
    from benchmarks.artifact_smoke import _file_sha256, run_artifact_smoke

    big = tmp_path / "big.gguf"
    big.write_bytes(b"x" * 2048)
    assert _file_sha256(str(big), max_bytes=1024) is None  # over the limit: no full read
    assert _file_sha256(str(big), max_bytes=4096) is not None
    assert artifact_smoke.SMOKE_HASH_MAX_BYTES >= 1 << 20

    # A failed run never hashes the missing artifact.
    bad = tmp_path / "bad.gguf"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"model_name": "g", "source_artifact": {"format": "gguf", "path": str(bad)}}),
        encoding="utf-8",
    )
    payload = run_artifact_smoke(manifest, tmp_path / "out", ["json"])
    assert payload["result"]["status"] == "failed"
    assert load_evidence(payload["evidence"]).source_artifact_sha256 is None


def test_evidence_markdown_unpadded_metric_roundtrips() -> None:
    from magere_eval.evidence_io import parse_evidence_markdown, render_evidence_markdown

    record = load_evidence({"metrics": {"accuracy": 0.75}})
    text = render_evidence_markdown([record])
    assert "| 0.75 |" in text
    assert parse_evidence_markdown(text.replace("| 0.75 |", "|0.75|")) == [record]


def test_evidence_markdown_escapes_external_text_and_roundtrips() -> None:
    from benchmarks.artifact_smoke import _SmokeFacts, _smoke_evidence
    from magere_eval.evidence_io import parse_evidence_markdown, render_evidence_markdown

    payload = _smoke_evidence(_SmokeFacts("fixture", 1))
    payload["notes"] = "![x](https://invalid.example/) <img> \x60x\x60 | \n &lt; \\\\"
    record = load_evidence(payload)
    rendered = render_evidence_markdown([record])
    assert "![" not in rendered and "<img>" not in rendered and "\x60x\x60" not in rendered
    assert parse_evidence_markdown(rendered) == [record]


def test_unlabeled_prompts_do_not_count_as_incorrect() -> None:
    from benchmarks.dataset_types import DatasetRecord
    from benchmarks.metrics import MetricsAccumulator
    from benchmarks.models import Prediction

    accumulator = MetricsAccumulator()
    prediction = Prediction(output="answer", logprob=-1, tokens=1)
    accumulator.add(DatasetRecord("prompt"), prediction)
    assert accumulator.summary(None, None).accuracy is None
    accumulator.add(DatasetRecord("prompt", "answer"), prediction)
    assert accumulator.summary(None, None).accuracy == 1.0
