from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess  # nosec B404

import pytest

from benchmarks.artifact_smoke import run_artifact_smoke
from magere_eval.manifest import load_manifest


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _native_manifest(source: str) -> dict:
    return {
        "metadata": {
            "schema_version": 1,
            "manifest_id": "toy-v1",
            "created_at": "2026-12-01T00:00:00Z",
        },
        "model": {
            "slug": "toy",
            "name": "Toy Model",
            "family": "toy",
            "architecture": "dense",
            "parameter_count": {"active": 16},
        },
        "source_artifact": {"format": "gguf", "path": source},
        "generated_artifact": {
            "format": "ternary",
            "status": "success",
            "version": 1,
            "path": "model.ternary",
        },
        "quantization": {"method": "ternary", "bits": 2},
    }


def test_legacy_handoff_reads_native_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "handoff").mkdir()
    manifest_path = tmp_path / "manifests" / "toy-v1.json"
    _write_json(manifest_path, _native_manifest(str(tmp_path / "model.gguf")))
    handoff_path = tmp_path / "handoff" / "toy-v1.json"
    handoff = {
        "schema": "magere-brug/combine-for-ai-handoff/1",
        "manifest_ref": "toy-v1",
        "model_slug": "toy",
        "emitted_manifest": str(manifest_path),
    }
    _write_json(handoff_path, handoff)
    assert load_manifest(handoff_path) == load_manifest(manifest_path)

    _write_json(handoff_path, {**handoff, "manifest_ref": "other"})
    with pytest.raises(ValueError, match="identity does not match"):
        load_manifest(handoff_path)

    _write_json(handoff_path, {**handoff, "emitted_manifest": str(tmp_path / "unrelated.json")})
    with pytest.raises(ValueError, match="sibling copy"):
        load_manifest(handoff_path)

    _write_json(handoff_path, {**handoff, "schema": "magere-brug/quantization-eval-handoff/2"})
    with pytest.raises(ValueError, match="unsupported Magere-Brug handoff schema"):
        load_manifest(handoff_path)


@pytest.mark.parametrize("target", ["quantization_eval", "combine_for_ai"])
def test_recipe_apply_handoff_runs_ternary_smoke(tmp_path: Path, target: str) -> None:
    if os.environ.get("MAGERE_EVAL_TEST_RUST") != "1":
        pytest.skip("set MAGERE_EVAL_TEST_RUST=1 after building the workspace CLI")
    executable = "magere.exe" if os.name == "nt" else "magere"
    binary = Path(__file__).resolve().parents[2] / "target" / "debug" / executable

    (tmp_path / "model.gguf").write_bytes(b"fixture")
    pack = tmp_path / "model.ternary"
    pack.write_bytes(b"fixture")
    manifest_path = tmp_path / "native.json"
    _write_json(manifest_path, _native_manifest("model.gguf"))
    _write_json(tmp_path / "recipe.json", {
        "recipe_id": "register-to-eval",
        "type": "register",
        "inputs": {"source_manifest": "native.json"},
        "handoff": {target: {"enabled": True, "status": "ready"}},
    })
    # argv[0] is the display name. The absolute workspace binary is passed
    # explicitly so the test never searches PATH for a different installation.
    subprocess.run(  # nosec B603 B607
        ["magere", "recipe", "apply", "recipe.json", "--registry", "out/registry.json"],
        executable=binary,
        timeout=30,
        cwd=tmp_path,
        check=True,
    )
    handoff_path = tmp_path / "out" / "handoff" / "toy-v1.json"
    handoff = json.loads(handoff_path.read_bytes())
    assert handoff["schema"] == "magere-brug/quantization-eval-handoff/1"
    assert handoff["benchmark_linkage"]["status"] == "ready"
    result = run_artifact_smoke(handoff_path, tmp_path / "reports", ["json", "csv"])["result"]
    assert result["status"] == "success"
    assert result["runtime_format"] == "generated_ternary"
    assert Path(result["artifact_path"]).samefile(pack)

    pack.unlink()
    failed = run_artifact_smoke(handoff_path, tmp_path / "reports", ["json"])["result"]
    assert failed["status"] == "failed"
    assert "Generated artifact path" in failed["failure_reason"]
