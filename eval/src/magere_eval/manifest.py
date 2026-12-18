from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator


class ArtifactFormat(str, Enum):
    GGUF = "gguf"
    SAFETENSORS = "safetensors"
    HF = "hf"
    AWQ = "awq"
    GPTQ = "gptq"
    PYTORCH = "pytorch"
    ONNX = "onnx"
    MYELIN = "myelin"
    LOCAL_DIR = "local_dir"
    BINARY = "binary"
    TERNARY = "ternary"


class ArtifactStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"
    PLANNED = "planned"
    SKIPPED = "skipped"
    RUNNING = "running"


class SourceArtifact(BaseModel):
    format: ArtifactFormat
    path: str | None = None
    quantization_method: str | None = None
    bits: int | None = None
    hf_repo_id: str | None = None
    hf_revision: str | None = None
    url: str | None = None
    checksum_sha256: str | None = Field(None, alias="checksum_sha256")
    parameter_count: int | None = None
    moe_layout: dict[str, Any] | None = None
    notes: str | None = None


class GeneratedArtifact(BaseModel):
    format: ArtifactFormat
    status: ArtifactStatus
    path: str | None = None
    checksum_sha256: str | None = Field(None, alias="checksum_sha256")
    quantization_method: str | None = None
    calibration_dataset: str | None = None
    bits: int | None = None
    group_size: int | None = None
    backend_compatibility: list[str] | None = None
    notes: str | None = None


class BackendCompatibility(BaseModel):
    gguf: bool = False
    awq: bool = False
    gptq: bool = False
    myelin_accelerator: bool = False


#: Linkage keys written before the combine-for-AI -> peira rename. They are
#: never read as peira fields; a linkage that carries only them is rejected so
#: the run id and config path cannot be silently dropped.
_PRERENAME_LINKAGE_KEYS = frozenset(
    {
        "combine_run_id",
        "nfl_combine_run_id",
        "combine_config_path",
        "nfl_combine_config_path",
    }
)


class BenchmarkLinkage(BaseModel):
    """Links a model manifest to a peira run."""

    peira_run_id: str | None = None
    peira_config_path: str | None = None
    report_path: str | None = None
    experiment_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_prerename_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        legacy = sorted(key for key in data if key in _PRERENAME_LINKAGE_KEYS)
        if legacy and not (data.get("peira_run_id") or data.get("peira_config_path")):
            raise ValueError(
                f"benchmark_linkage declares run linkage only through "
                f"pre-rename keys {legacy}; rename them to 'peira_run_id' / "
                "'peira_config_path' (combine_* keys are not read)"
            )
        return data


class ModelManifest(BaseModel):
    manifest_version: Literal["1.0.0"] = "1.0.0"
    model_name: str
    model_family: str | None = None
    source_artifact: SourceArtifact
    generated_artifacts: list[GeneratedArtifact] = []
    backend_compatibility: BackendCompatibility | None = None
    benchmark_linkage: BenchmarkLinkage | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_native_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and (
            "generated_artifact" in data or "emitted_manifest" in data or {"metadata", "model"} <= data.keys()
        ):
            raise ValueError("ambiguous evaluation and native manifest fields")
        return data


def _parse_raw(content: str, path: Path | None = None) -> Any:
    """Parse JSON or YAML. Prefer YAML for .yml/.yaml; otherwise try JSON then YAML."""
    suffix = path.suffix.lower() if path is not None else ""
    if suffix in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(content)

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        import yaml

        return yaml.safe_load(content)


_HANDOFF_SCHEMA = "magere-brug/quantization-eval-handoff/1"
_LEGACY_HANDOFF_SCHEMA = "magere-brug/combine-for-ai-handoff/1"


class _Handoff(BaseModel):
    model_slug: str
    manifest_ref: str
    emitted_manifest: Path
    emitted_manifest_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    source_manifest: Path | None = None


def _artifact_path(base: Path, raw: str) -> str:
    # Also reject Windows drives and parent components when running on POSIX.
    relative = PureWindowsPath(raw)
    if relative.anchor or ".." in relative.parts:
        raise ValueError("native artifact path must be relative without parent components")
    resolved = (base / raw).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("native artifact path escapes its manifest directory")
    return str(resolved)


class _NativeArtifact(BaseModel):
    format: str
    path: str | None = None
    source_url: str | None = None
    checksum: dict[str, str | None] | None = None
    dtype_summary: str | None = None

    def eval_fields(self, base: Path) -> dict[str, Any]:
        path = self.path
        fields: dict[str, Any] = {
            "format": self.format,
            "url": self.source_url,
            "checksum_sha256": (self.checksum or {}).get("sha256"),
            "path": None,
        }
        if self.format == "hf_repo":
            fields.update(format=ArtifactFormat.HF, hf_repo_id=path)
        elif path:
            fields["path"] = _artifact_path(base, path)
        return fields

    def precision(self, quantization: _NativeQuantization | None) -> dict[str, Any]:
        quantization = quantization or _NativeQuantization()
        method, bits = quantization.method, quantization.bits
        if self.dtype_summary:
            widths = {"fp32": 32, "fp16": 16, "f16": 16, "bf16": 16,
                      "int8": 8, "int4": 4, "q6_k": 6, "q5_k": 5}
            bits = widths.get(self.dtype_summary, bits)
            if bits is None:
                method = "unknown"
            elif self.format != "gguf" and bits != 16 and not method:
                method = self.dtype_summary
        return {"quantization_method": method, "bits": bits}


class _NativeSource(_NativeArtifact):
    format: Literal["safetensors", "gguf", "hf_repo", "local_dir"]
    path: str = Field(min_length=1)

    def eval_fields(self, base: Path) -> dict[str, Any]:
        fields = super().eval_fields(base)
        if self.format == "safetensors":
            path = Path(fields["path"])
            if path.exists() and not path.is_file():
                raise ValueError("native safetensors source must be a regular file")
        return fields


class _NativeGenerated(_NativeArtifact):
    format: Literal["gguf", "ternary", "binary"]
    status: Literal["planned", "running", "success", "failed", "skipped"] | None = None

    @model_validator(mode="after")
    def _require_output_path(self) -> "_NativeGenerated":
        if self.status not in (None, "planned", "skipped") and not self.path:
            raise ValueError(f"generated_artifact.path is required for status {self.status}")
        return self


class _NativeQuantization(BaseModel):
    method: Literal["gguf", "ternary", "binary", "none"] | None = None
    bits: int | None = Field(default=None, strict=True)
    calibration_dataset: str | None = None


class _NativeMetadata(BaseModel):
    schema_version: int = Field(strict=True)
    manifest_id: str


class _NativeModel(BaseModel):
    slug: str
    name: str
    family: str


class _NativeManifest(BaseModel):
    metadata: _NativeMetadata
    model: _NativeModel
    source_artifact: _NativeSource
    generated_artifact: _NativeGenerated | None = None
    quantization: _NativeQuantization | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_eval_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and {"model_name", "generated_artifacts"}.intersection(data):
            raise ValueError("ambiguous native and evaluation manifest fields")
        return data

    def to_eval_manifest(self, base: Path) -> ModelManifest:
        if self.metadata.schema_version != 1:
            raise ValueError(f"unsupported Magere-Brug manifest version: {self.metadata.schema_version}")
        generated = []
        if (artifact := self.generated_artifact) is not None:
            fields = artifact.eval_fields(base)
            quantization = self.quantization or _NativeQuantization()
            fields.update(
                status=artifact.status or ArtifactStatus.PLANNED,
                quantization_method=quantization.method,
                bits=quantization.bits,
                calibration_dataset=quantization.calibration_dataset,
            )
            if artifact.format == "gguf" and quantization.bits is None:
                fields.update(artifact.precision(quantization))
            generated.append(GeneratedArtifact.model_validate(fields))
        source = self.source_artifact.eval_fields(base)
        source.update(self.source_artifact.precision(None if generated else self.quantization))
        return ModelManifest(
            model_name=self.model.name,
            model_family=self.model.family,
            source_artifact=SourceArtifact.model_validate(source),
            generated_artifacts=generated,
        )


def _read_document(path: Path) -> Any:
    return _parse_raw(path.read_text(encoding="utf-8"), path)


def load_manifest(path: Path) -> ModelManifest:
    """Load a legacy eval manifest, native artifact manifest, or recipe handoff."""
    # Registration resolves local artifacts beside the named file, even for a symlink.
    path = path.parent.resolve() / path.name
    raw = _read_document(path)
    if isinstance(raw, dict) and "schema" in raw and "model_name" not in raw:
        return _load_handoff(raw, path.resolve())
    if isinstance(raw, dict) and "metadata" in raw and "model_name" not in raw:
        return _NativeManifest.model_validate(raw).to_eval_manifest(path.parent)
    return ModelManifest.model_validate(raw)


def _load_handoff(raw: dict[str, Any], path: Path) -> ModelManifest:
    if raw["schema"] not in (_HANDOFF_SCHEMA, _LEGACY_HANDOFF_SCHEMA):
        raise ValueError(f"unsupported Magere-Brug handoff schema: {raw['schema']!r}")
    handoff = _Handoff.model_validate(raw)
    emitted_path = _emitted_manifest(path, handoff.emitted_manifest)
    emitted = emitted_path.read_bytes()
    if "emitted_manifest_sha256" in raw and hashlib.sha256(emitted).hexdigest() != handoff.emitted_manifest_sha256:
        raise ValueError("handoff manifest digest does not match the emitted copy")
    native = _NativeManifest.model_validate(_parse_raw(emitted.decode("utf-8"), emitted_path))
    if (native.metadata.manifest_id, native.model.slug) != (handoff.manifest_ref, handoff.model_slug):
        raise ValueError("handoff identity does not match the emitted manifest")
    return native.to_eval_manifest(_source_base(path, handoff.source_manifest, native))


def _source_base(path: Path, declared: Path | None, native: _NativeManifest) -> Path:
    artifacts = (native.source_artifact, native.generated_artifact)
    if not any(a and a.path and a.format != "hf_repo" for a in artifacts):
        return path.parent.parent / "manifests"
    if declared is None:
        raise ValueError("handoff lacks source_manifest for local artifacts; load the original manifest")
    return _local_source_base(path.parent / declared, path.parent.parent)


def _local_source_base(source: Path, root: Path) -> Path:
    # Rust resolves artifacts beside the named manifest, even for a file symlink.
    base = source.parent.resolve()
    if not base.is_relative_to(root) or not source.resolve().is_relative_to(root) or not source.is_file():
        raise ValueError("handoff source_manifest must be a file inside the registration root")
    return base


def _emitted_manifest(path: Path, declared_path: Path) -> Path:
    emitted_path = path.parent.parent / "manifests" / path.name
    declared = (path.parent / declared_path).resolve()
    if (
        path.parent.name != "handoff"
        or emitted_path.resolve() != emitted_path
        or declared != emitted_path
        or not emitted_path.is_file()
    ):
        raise ValueError("handoff must reference its sibling copy in the manifests directory")
    return emitted_path


def load_manifest_from_string(text: str) -> ModelManifest:
    """Load and validate a model manifest from a JSON (or YAML) string."""
    raw = _parse_raw(text)
    return ModelManifest.model_validate(raw)


def dispatch_artifact(manifest: ModelManifest) -> str:
    """Return a dispatch tag based on generated artifacts, then source format."""
    for gen in manifest.generated_artifacts:
        if gen.status in (ArtifactStatus.SUCCESS, ArtifactStatus.PARTIAL, ArtifactStatus.PLANNED):
            return f"generated_{gen.format.value}"
    source_format = manifest.source_artifact.format
    if source_format in (ArtifactFormat.GGUF, ArtifactFormat.LOCAL_DIR):
        return source_format.value
    if source_format in (ArtifactFormat.SAFETENSORS, ArtifactFormat.HF):
        return "safetensors_hf"
    return "unknown"


__all__ = [
    "ArtifactFormat",
    "ArtifactStatus",
    "SourceArtifact",
    "GeneratedArtifact",
    "BackendCompatibility",
    "BenchmarkLinkage",
    "ModelManifest",
    "load_manifest",
    "load_manifest_from_string",
    "dispatch_artifact",
    "ValidationError",
]
