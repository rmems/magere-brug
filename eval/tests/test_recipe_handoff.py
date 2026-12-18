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


@pytest.mark.parametrize("section,field,value", [
    ("source_artifact", "format", "awq"), ("source_artifact", "format", "binary"),
    ("generated_artifact", "format", "gptq"), ("generated_artifact", "format", "safetensors"),
    ("quantization", "method", "awq"),
    ("generated_artifact", "status", "partial"),
])
def test_native_contract_is_narrower_than_eval(tmp_path, section, field, value) -> None:
    native = _native_manifest("model.gguf")
    native[section][field] = value
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    with pytest.raises(ValueError, match=field):
        load_manifest(path)


@pytest.mark.parametrize("status", ["running", "success", "failed"])
def test_native_build_status_requires_output_path(tmp_path: Path, status: str) -> None:
    native = _native_manifest("model.gguf")
    native["generated_artifact"] = {"format": "gguf", "status": status}
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    with pytest.raises(ValueError, match="generated_artifact.path"):
        load_manifest(path)


@pytest.mark.parametrize("version", [2, True, "1", 1.0])
def test_native_version_requires_supported_integer(tmp_path: Path, version: object) -> None:
    native = _native_manifest("model.gguf")
    native["metadata"]["schema_version"] = version
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    with pytest.raises(ValueError, match="schema_version|unsupported Magere-Brug manifest version"):
        load_manifest(path)


@pytest.mark.parametrize("quantization", [None, {"method": "gguf"}])
def test_generated_gguf_uses_its_own_precision(tmp_path, quantization) -> None:
    native = _native_manifest("source.gguf")
    native["source_artifact"]["dtype_summary"] = "int4"
    native["generated_artifact"].update(format="gguf", dtype_summary="q6_k", path="output.gguf")
    native["quantization"] = quantization
    (tmp_path / "output.gguf").write_bytes(b"fixture")
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    result = run_artifact_smoke(path, tmp_path / "reports", ["json"])["result"]
    assert result["status"] == "success" and result["runtime_format"] == "generated_gguf"
    assert result["bits"] == 6 and result["perplexity"] is None


def test_native_manifest_cannot_bypass_generated_file_checks_by_adding_model_name(tmp_path) -> None:
    from magere_eval.manifest import load_manifest_from_string

    native = _native_manifest("source.gguf")
    native["model_name"] = "ambiguous"
    (tmp_path / "source.gguf").write_bytes(b"fixture")
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    with pytest.raises(ValueError, match="ambiguous"):
        load_manifest(path)
    with pytest.raises(ValueError, match="ambiguous"):
        load_manifest_from_string(path.read_text())


def test_native_and_emitted_manifests_reject_eval_output_lists(tmp_path):
    for directory in ("manifests", "handoff"):
        (tmp_path / directory).mkdir()
    path = tmp_path / "manifests" / "toy-v1.json"
    handoff = tmp_path / "handoff" / path.name
    native = _native_manifest("source.gguf")
    native["generated_artifacts"] = [native.pop("generated_artifact")]
    _write_json(path, native)
    _write_json(handoff, {
        "schema": "magere-brug/quantization-eval-handoff/1",
        "manifest_ref": "toy-v1", "model_slug": "toy",
        "emitted_manifest": str(path), "source_manifest": str(path),
    })
    for document in (path, handoff):
        with pytest.raises(ValueError, match="ambiguous"):
            load_manifest(document)


def test_legacy_handoff_reads_native_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "handoff").mkdir()
    manifest_path = tmp_path / "manifests" / "toy-v1.json"
    native = _native_manifest("model.gguf")
    _write_json(manifest_path, native)
    handoff_path = tmp_path / "handoff" / "toy-v1.json"
    handoff = {
        "schema": "magere-brug/combine-for-ai-handoff/1",
        "manifest_ref": "toy-v1",
        "model_slug": "toy",
        "emitted_manifest": str(manifest_path),
    }
    _write_json(handoff_path, handoff)
    with pytest.raises(ValueError, match="lacks source_manifest"):
        load_manifest(handoff_path)

    native["source_artifact"] = {"format": "hf_repo", "path": "owner/toy"}
    native.pop("generated_artifact")
    _write_json(manifest_path, native)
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


def _apply_default_recipe(tmp_path: Path) -> None:
    if os.environ.get("MAGERE_EVAL_TEST_RUST") != "1":
        pytest.skip("set MAGERE_EVAL_TEST_RUST=1 after building the workspace CLI")
    executable = "magere.exe" if os.name == "nt" else "magere"
    binary = Path(__file__).resolve().parents[2] / "target" / "debug" / executable

    # argv[0] is the display name. The absolute workspace binary is passed
    # explicitly so the test never searches PATH for a different installation.
    subprocess.run(  # nosec B603 B607
        ["magere", "recipe", "apply", "recipe.json"],
        executable=binary,
        timeout=30,
        cwd=tmp_path,
        check=True,
    )


@pytest.mark.parametrize("target", ["quantization_eval", "combine_for_ai"])
def test_recipe_apply_handoff_runs_ternary_smoke(tmp_path: Path, target: str) -> None:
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
    _apply_default_recipe(tmp_path)
    handoff_path = tmp_path / "handoff" / "toy-v1.json"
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


def test_hub_only_handoff_with_separate_registry(tmp_path: Path) -> None:
    source = tmp_path / "native.json"
    native = _native_manifest("owner/toy")
    native["source_artifact"]["format"] = "hf_repo"
    native.pop("generated_artifact")
    native.pop("quantization")
    _write_json(source, native)
    _write_json(tmp_path / "recipe.json", {
        "recipe_id": "register-hub",
        "type": "register",
        "inputs": {"source_manifest": "native.json"},
        "outputs": {"registry_path": "registration/registry.json"},
        "handoff": {"quantization_eval": {"enabled": True, "status": "ready"}},
    })
    _apply_default_recipe(tmp_path)
    path = tmp_path / "registration" / "handoff" / "toy-v1.json"
    assert Path(json.loads(path.read_bytes())["source_manifest"]).samefile(source)
    assert load_manifest(path).source_artifact.hf_repo_id == "owner/toy"
    source.unlink()
    assert load_manifest(path).source_artifact.hf_repo_id == "owner/toy"


@pytest.mark.parametrize("field", ["source_artifact", "generated_artifact"])
def test_native_files_stay_under_the_manifest(tmp_path: Path, field: str) -> None:
    base = tmp_path / "base"
    base.mkdir()
    path = base / "native.json"
    outside = tmp_path / "other"
    outside.write_bytes(b"fixture")
    raw = _native_manifest("model.gguf")
    for invalid in ("../other", str(outside), r"C:\other", r"..\other"):
        raw[field]["path"] = invalid
        _write_json(path, raw)
        with pytest.raises(ValueError, match="native artifact path"):
            load_manifest(path)
    alias = base / "alias"
    alias.symlink_to(outside)
    raw[field]["path"] = alias.name
    _write_json(path, raw)
    with pytest.raises(ValueError, match="escapes"):
        load_manifest(path)


@pytest.mark.parametrize("source_format", ["gguf", "hf_repo"])
def test_handoff_rejects_missing_or_external_source(tmp_path: Path, source_format: str) -> None:
    root = tmp_path / "registration"
    (root / "manifests").mkdir(parents=True)
    (root / "handoff").mkdir()
    emitted = root / "manifests" / "toy-v1.json"
    original = tmp_path / "original.json"
    native = _native_manifest("model.gguf")
    if source_format == "hf_repo":
        native["source_artifact"] = {"format": "hf_repo", "path": "owner/toy"}
    _write_json(emitted, native)
    original.write_bytes(emitted.read_bytes())
    (root / "alias").symlink_to(original)
    handoff = root / "handoff" / emitted.name
    for source in (str(original), "../../original.json", "../alias", "../gone.json"):
        _write_json(handoff, {
            "schema": "magere-brug/quantization-eval-handoff/1",
            "manifest_ref": "toy-v1",
            "model_slug": "toy",
            "emitted_manifest": "../manifests/toy-v1.json",
            "source_manifest": source,
        })
        with pytest.raises(ValueError, match="source_manifest"):
            load_manifest(handoff)


@pytest.mark.parametrize("source", [{"format": "gguf"}, {"format": "gguf", "path": ""}])
def test_generated_file_still_needs_source_identity(tmp_path: Path, source: dict) -> None:
    native = _native_manifest("model.gguf")
    native["source_artifact"] = source
    (tmp_path / "model.ternary").write_bytes(b"fixture")
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    with pytest.raises(ValueError, match="source_artifact.path"):
        load_manifest(path)


def test_native_safetensors_source_cannot_be_a_directory(tmp_path: Path) -> None:
    native = _native_manifest("shard.safetensors")
    native["source_artifact"]["format"] = "safetensors"
    native["generated_artifact"]["status"] = "planned"
    (tmp_path / "shard.safetensors").mkdir()
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    with pytest.raises(ValueError, match="regular file"):
        load_manifest(path)


@pytest.mark.parametrize("planned", [True, False])
def test_six_bit_gguf_never_uses_four_bit_preset(tmp_path: Path, planned: bool) -> None:
    native = _native_manifest("model.gguf")
    native["source_artifact"]["dtype_summary"] = "q6_k"
    if planned:
        native["generated_artifact"]["status"] = "planned"
    else:
        del native["generated_artifact"], native["quantization"]
    (tmp_path / "model.gguf").write_bytes(b"fixture")
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    result = run_artifact_smoke(path, tmp_path / "out", ["json"])["result"]
    assert result["status"] == "success"
    assert result["bits"] == 6
    assert result["perplexity"] is None


@pytest.mark.parametrize("fmt,dtype,bits,scored", [
    ("gguf", "mixed", 4, True), ("safetensors", "int8", 8, False),
    ("hf_repo", "int8", 8, False), ("local_dir", "int8", 8, False),
])
def test_native_source_precision_without_a_generated_artifact(tmp_path, fmt, dtype, bits, scored):
    native = _native_manifest("weights")
    del native["generated_artifact"], native["quantization"]
    native["source_artifact"].update(format=fmt, dtype_summary=dtype)
    if fmt == "gguf":
        native["quantization"] = {"method": "gguf", "bits": bits}
    if fmt == "local_dir":
        (tmp_path / "weights").mkdir()
    else:
        (tmp_path / "weights").write_bytes(b"fixture")
    path = tmp_path / "manifest.json"
    _write_json(path, native)
    result = run_artifact_smoke(path, tmp_path / "out", ["json"])["result"]
    assert result["status"] == "success"
    assert result["bits"] == bits
    assert (result["perplexity"] is not None) == scored


def test_handoff_rejects_interrupted_registration_with_reused_id(tmp_path: Path) -> None:
    for version in ("A", "B"):
        root = tmp_path / version
        root.mkdir()
        native = _native_manifest("model.gguf")
        native["model"]["name"] = f"Model {version}"
        _write_json(root / "native.json", native)
        (root / "model.gguf").write_bytes(version.encode())
        (root / "model.ternary").write_bytes(version.encode())
        _write_json(tmp_path / "recipe.json", {
            "recipe_id": "refresh",
            "type": "register",
            "inputs": {"source_manifest": f"{version}/native.json"},
            "handoff": {"quantization_eval": {"enabled": True, "status": "ready"}},
        })
        _apply_default_recipe(tmp_path)
        handoff = tmp_path / "handoff" / "toy-v1.json"
        current = load_manifest(handoff)
        assert current.model_name == f"Model {version}"
        assert Path(current.generated_artifacts[0].path).samefile(root / "model.ternary")
        if version == "A":
            original = handoff.read_bytes()

    # Simulate interruption after publishing B's manifest but before B's handoff.
    handoff.write_bytes(original)
    with pytest.raises(ValueError, match="manifest digest"):
        load_manifest(handoff)


def test_recipe_pins_source_directory_alias(tmp_path: Path) -> None:
    for version in ("v1", "v2"):
        root = tmp_path / version
        root.mkdir()
        _write_json(root / "native.json", _native_manifest("model.gguf"))
        (root / "model.gguf").write_bytes(version.encode())
        (root / "model.ternary").write_bytes(version.encode())
    alias = tmp_path / "current"
    alias.symlink_to(tmp_path / "v1", target_is_directory=True)
    _write_json(tmp_path / "recipe.json", {
        "recipe_id": "pin-source",
        "type": "register",
        "inputs": {"source_manifest": "current/native.json"},
        "handoff": {"quantization_eval": {"enabled": True, "status": "ready"}},
    })
    _apply_default_recipe(tmp_path)
    alias.unlink()
    alias.symlink_to(tmp_path / "v2", target_is_directory=True)
    model = load_manifest(tmp_path / "handoff" / "toy-v1.json")
    assert Path(model.source_artifact.path).samefile(tmp_path / "v1" / "model.gguf")


def test_symlinked_native_manifest_uses_named_directory(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    _write_json(target / "manifest.json", _native_manifest("model.gguf"))
    (tmp_path / "alias.json").symlink_to(target / "manifest.json")
    for directory in (tmp_path, target):
        (directory / "model.ternary").write_bytes(directory.name.encode())
    smoke = run_artifact_smoke(tmp_path / "alias.json", tmp_path / "out", ["json"])
    assert Path(smoke["result"]["artifact_path"]).samefile(tmp_path / "model.ternary")


@pytest.mark.parametrize("name", [
    "register-gguf-example", "register-deepseek-gguf-example",
    "register-local-dir-example", "register-safetensors-example",
])
def test_example_handoff_with_default_registry(tmp_path: Path, name: str) -> None:
    root = Path(__file__).resolve().parents[2]
    recipe = json.loads((root / "configs" / "recipes" / f"{name}.json").read_bytes())
    _write_json(tmp_path / "recipe.json", recipe)
    relative = recipe["inputs"]["source_manifest"]
    manifest = json.loads((root / relative).read_bytes())
    source = tmp_path / relative
    source.parent.mkdir(parents=True)
    _write_json(source, manifest)
    artifact = source.parent / manifest["source_artifact"]["path"]
    assert artifact.resolve().is_relative_to(source.parent)
    fmt = manifest["source_artifact"]["format"]
    if fmt == "local_dir":
        artifact.mkdir(parents=True)
    else:
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"fixture")
    _apply_default_recipe(tmp_path)
    handoff, = (tmp_path / "handoff").glob("*.json")
    result = run_artifact_smoke(handoff, tmp_path / "out", ["json"])["result"]
    assert result["status"] == "success"
    assert Path(result["artifact_path"]).samefile(artifact)
    if fmt == "local_dir":
        assert result["quantization"] == "unknown" and result["perplexity"] is None
        return
    if fmt != "gguf":
        assert result["quantization"] == "fp16"
        return
    assert result["quantization"] == manifest["quantization"]["method"]
    assert result["bits"] == manifest["quantization"]["bits"]
    if result["bits"] == 16:
        assert result["perplexity"] is not None
    else:
        assert result["perplexity"] is None
