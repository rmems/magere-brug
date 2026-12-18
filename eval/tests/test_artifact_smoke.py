from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from benchmarks.artifact_smoke import run_artifact_smoke, select_artifact_for_smoke
from magere_eval.manifest import load_manifest_from_string


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _smoke_csv(output_dir: Path) -> dict[str, str]:
    path, = (output_dir / "csv").glob("*.artifact-smoke.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        row, = csv.DictReader(handle)
    return row


def test_select_artifact_prefers_existing_generated_awq() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        generated = tmp / "model-awq"
        generated.write_text("ok", encoding="utf-8")
        source = tmp / "source.gguf"
        source.write_text("ok", encoding="utf-8")

        manifest = load_manifest_from_string(
            json.dumps(
                {
                    "model_name": "demo",
                    "source_artifact": {"format": "gguf", "path": str(source)},
                    "generated_artifacts": [
                        {"format": "awq", "status": "success", "path": str(generated)}
                    ],
                }
            )
        )

        selection = select_artifact_for_smoke(manifest, tmp)
        assert selection.status == "success"
        assert selection.runtime_format == "generated_awq"
        assert selection.quantization_name == "awq"


def test_generated_container_and_quantization_method_are_distinct(tmp_path: Path) -> None:
    artifact = tmp_path / "model.safetensors"
    artifact.write_bytes(b"fixture")
    path = tmp_path / "manifest.json"
    _write_json(path, {
        "model_name": "awq-demo",
        "source_artifact": {"format": "gguf", "path": "source.gguf"},
        "generated_artifacts": [{
            "format": "safetensors",
            "quantization_method": "awq",
            "status": "success",
            "path": artifact.name,
        }],
    })
    result = run_artifact_smoke(path, tmp_path / "reports", ["json"])["result"]
    assert result["status"] == "success"
    assert result["generated_format"] == "safetensors"
    assert result["quantization"] == "awq"


def test_select_artifact_falls_back_to_source_hf() -> None:
    manifest = load_manifest_from_string(
        json.dumps(
            {
                "model_name": "hf-demo",
                "source_artifact": {
                    "format": "safetensors",
                    "hf_repo_id": "org/model",
                },
                "generated_artifacts": [
                    {"format": "awq", "status": "planned", "path": "missing-awq"}
                ],
            }
        )
    )

    selection = select_artifact_for_smoke(manifest, Path.cwd())
    assert selection.status == "success"
    assert selection.runtime_format == "safetensors_hf"
    assert selection.quantization_name == "fp16"


def test_run_artifact_smoke_success_creates_reports() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        artifact = tmp / "model.gguf"
        artifact.write_text("ok", encoding="utf-8")
        manifest_path = tmp / "manifest.json"
        _write_json(
            manifest_path,
            {
                "model_name": "gguf-demo",
                "source_artifact": {"format": "gguf", "path": str(artifact)},
            },
        )
        output_dir = tmp / "reports"

        payload = run_artifact_smoke(manifest_path, output_dir, ["json", "csv"])

        assert payload["result"]["status"] == "success"
        assert payload["result"]["source_format"] == "gguf"
        assert payload["result"]["runtime_format"] == "gguf"
        assert payload["result"]["perplexity"] is not None
        assert list((output_dir / "json").glob("*.artifact-smoke.json"))
        row = _smoke_csv(output_dir)
        assert float(row["perplexity"]) == payload["result"]["perplexity"]
        assert row["execution_kind"] == "mock"
        assert row["perplexity_provenance"] == "mock_computed"


def test_run_artifact_smoke_failure_creates_structured_failure_report() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        manifest_path = tmp / "manifest.json"
        _write_json(
            manifest_path,
            {
                "model_name": "missing-gguf-demo",
                "source_artifact": {"format": "gguf", "path": "missing.gguf"},
            },
        )
        output_dir = tmp / "reports"

        payload = run_artifact_smoke(manifest_path, output_dir, ["json", "csv"])

        assert payload["result"]["status"] == "failed"
        assert payload["result"]["failure_reason"] == "GGUF source artifact path does not exist"
        assert list((output_dir / "json").glob("*.artifact-smoke.json"))
        row = _smoke_csv(output_dir)
        assert row["perplexity"] == ""
        assert row["execution_kind"] == "metadata_only"
        assert row["perplexity_provenance"] == "unavailable"


def test_binary_artifact_smoke_reports_only_metadata(tmp_path: Path) -> None:
    from magere_eval.evidence import ExecutionKind, load_evidence

    manifest = tmp_path / "manifest.json"
    (tmp_path / "model.bin").write_bytes(b"fixture")
    _write_json(manifest, {
        "model_name": "binary-demo",
        "source_artifact": {"format": "gguf", "path": "source.gguf"},
        "generated_artifacts": [{"format": "binary", "status": "success", "path": "model.bin"}],
    })
    payload = run_artifact_smoke(manifest, tmp_path / "out", ["json"])
    result = payload["result"]
    assert result["status"] == "success"
    assert result["runtime_format"] == "generated_binary"
    assert result["sample_count"] == 0
    assert result["generation_tokens"] is None
    assert result["perplexity"] is None
    evidence = load_evidence(payload["evidence"])
    assert evidence.execution_kind is ExecutionKind.METADATA_ONLY
    assert evidence.source_artifact_sha256
    assert all(metric.value is None for metric in evidence.metrics)


def test_missing_generated_file_cannot_pass_on_source(tmp_path: Path) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(b"fixture")
    manifest = tmp_path / "manifest.json"
    _write_json(manifest, {
        "model_name": "demo",
        "source_artifact": {"format": "gguf", "path": source.name},
        "generated_artifacts": [{"format": "ternary", "status": "partial", "path": "missing.bin"}],
    })
    result = run_artifact_smoke(manifest, tmp_path / "out", ["json"])["result"]
    assert result["status"] == "failed"
    assert result["generated_format"] == "ternary"
    assert result["perplexity"] is None


def test_generated_gguf_is_checked_instead_of_hf_source(tmp_path: Path) -> None:
    import hashlib

    manifest = tmp_path / "manifest.json"
    weights = tmp_path / "quantized.gguf"
    weights.write_bytes(b"fixture")
    _write_json(manifest, {
        "model_name": "toy",
        "source_artifact": {"format": "hf", "hf_repo_id": "owner/toy"},
        "generated_artifacts": [{"format": "gguf", "status": "success", "path": weights.name}],
    })
    payload = run_artifact_smoke(manifest, tmp_path / "reports", ["json"])
    assert payload["result"]["status"] == "success"
    assert payload["result"]["runtime_format"] == "generated_gguf"
    assert Path(payload["result"]["artifact_path"]) == weights
    assert payload["evidence"]["source_artifact_sha256"] == hashlib.sha256(b"fixture").hexdigest()


def test_failed_smoke_reports_do_not_collide_with_a_frozen_clock(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("benchmarks.artifact_smoke.time.time", lambda: 42.0)
    for _ in range(2):
        run_artifact_smoke(tmp_path / "missing.json", tmp_path, ["json", "csv"])
    assert len(list((tmp_path / "json").glob("*.json"))) == 2
    assert len(list((tmp_path / "csv").glob("*.csv"))) == 2


def test_smoke_uses_document_likelihoods(tmp_path, monkeypatch) -> None:
    import math

    import pytest

    from benchmarks.models import MockModelAdapter

    path = tmp_path / "model.json"
    _write_json(path, {"model_name": "m", "source_artifact": {"format": "hf", "hf_repo_id": "o/m"}})
    monkeypatch.setattr(MockModelAdapter, "token_logprobs", lambda self, text: (-1.0, -3.0))
    result = run_artifact_smoke(path, tmp_path, ["json"])["result"]
    assert result["perplexity"] == pytest.approx(math.exp(2))


def test_no_mock_profile_is_metadata_only(tmp_path) -> None:
    path = tmp_path / "model.json"
    (tmp_path / "weights.gguf").write_bytes(b"fixture")
    _write_json(path, {
        "model_name": "m",
        "source_artifact": {"format": "hf", "hf_repo_id": "o/m"},
        "generated_artifacts": [{"format": "gguf", "quantization_method": "none",
                                 "path": "weights.gguf", "status": "success"}],
    })
    payload = run_artifact_smoke(path, tmp_path, ["csv"])
    assert payload["result"]["status"] == "success"
    assert payload["result"]["perplexity"] is None
    assert payload["evidence"]["execution_kind"] == "metadata_only"
