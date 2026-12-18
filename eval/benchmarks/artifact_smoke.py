from __future__ import annotations

import hashlib
import os
import secrets
import stat
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from benchmarks.datasets import DatasetSpec, JsonlDatasetLoader
from benchmarks.metrics import MetricsAccumulator, MetricsSummary
from benchmarks.models import ModelSpec, QuantizationProfile, build_model_adapter, default_quantization_registry
from benchmarks.reporting import write_csv, write_json
from benchmarks.wikitext.scoring import language_model_prediction
from benchmarks.runner import RunMetadata, build_metadata
from magere_eval.evidence import (
    Budget,
    DataProvenance,
    EvidenceRecord,
    ExecutionKind,
    MetricProvenance,
    MetricStatus,
    MetricValue,
    Versions,
    WorkloadTrack,
    unavailable_metric,
)
from magere_eval.manifest import (
    ArtifactFormat,
    ArtifactStatus,
    GeneratedArtifact,
    ModelManifest,
    SourceArtifact,
    load_manifest,
)


@dataclass(frozen=True)
class ArtifactSelection:
    status: str
    source_format: str
    runtime_format: str | None
    quantization_name: str | None
    generated_format: str | None
    artifact_path: str | None
    failure_reason: str | None = None
    bits: int | None = None


def _resolve_path(base_path: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_path / path).resolve()


def _success_generated_selection(
    artifact: GeneratedArtifact, resolved: Path, src: str
) -> ArtifactSelection:
    return ArtifactSelection(
        status="success",
        source_format=src,
        runtime_format=f"generated_{artifact.format.value}",
        quantization_name=artifact.quantization_method or artifact.format.value,
        generated_format=artifact.format.value,
        artifact_path=str(resolved),
        bits=artifact.bits,
    )


def _runnable_generated_artifact(
    base_path: Path, generated: list[GeneratedArtifact], source_format: ArtifactFormat
) -> ArtifactSelection | None:
    """A declared build must be checked independently of its source."""
    missing = None
    for artifact in generated:
        if artifact.status not in (ArtifactStatus.SUCCESS, ArtifactStatus.PARTIAL):
            continue
        resolved = _resolve_path(base_path, artifact.path)
        if resolved is not None and resolved.is_file():
            return _success_generated_selection(artifact, resolved, source_format.value)
        if missing is None:
            missing = ArtifactSelection(
                status="failed",
                source_format=source_format.value,
                runtime_format=None,
                quantization_name=artifact.quantization_method or artifact.format.value,
                generated_format=artifact.format.value,
                artifact_path=str(resolved) if resolved else None,
                failure_reason="Generated artifact path does not exist or is not a file",
            )
    return missing


def select_artifact_for_smoke(manifest: ModelManifest, base_path: Path) -> ArtifactSelection:
    source = manifest.source_artifact
    generated = _runnable_generated_artifact(base_path, manifest.generated_artifacts, source.format)
    if generated is not None:
        return generated

    path = _resolve_path(base_path, source.path)
    runtime, profile, error = _source_profile(source, path)
    return ArtifactSelection(
        status="failed" if error else "success",
        source_format=source.format.value,
        runtime_format=runtime,
        quantization_name=source.quantization_method or profile,
        bits=source.bits,
        generated_format=None,
        artifact_path=str(path) if path and (error or path.exists()) else None,
        failure_reason=error,
    )


def _local_model_exists(path: Path | None) -> bool:
    return path is not None and (path.is_file() or path.is_dir())


def _source_profile(
    source: SourceArtifact, path: Path | None
) -> tuple[str | None, str | None, str | None]:
    """Return the runtime, mock profile and any source availability error."""
    if source.format in (ArtifactFormat.SAFETENSORS, ArtifactFormat.HF):
        if source.hf_repo_id or _local_model_exists(path):
            return "safetensors_hf", "fp16", None
        return None, None, "HF/Safetensors source is not loadable: missing local path and hf_repo_id"
    return _local_source_profile(source.format, path)


def _local_source_profile(
    fmt: ArtifactFormat, path: Path | None
) -> tuple[str | None, str | None, str | None]:
    if fmt == ArtifactFormat.GGUF:
        if path and path.is_file():
            return "gguf", "gguf", None
        return None, None, "GGUF source artifact path does not exist"
    if fmt == ArtifactFormat.LOCAL_DIR:
        if path and path.is_dir():
            return "local_dir", "fp16", None
        return None, None, "Source directory does not exist"
    return None, None, f"Unsupported source format for smoke run: {fmt.value}"


def _default_dataset_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "datasets" / "lambada.sample.jsonl"


def _resolve_dataset_path(manifest_path: Path, dataset_path: Path | None) -> tuple[Path, str]:
    if dataset_path is None:
        return _default_dataset_path(), "lambada-smoke"

    if dataset_path.is_absolute():
        return dataset_path, dataset_path.stem

    return (manifest_path.parent / dataset_path).resolve(), dataset_path.stem


def _load_smoke_dataset(dataset_path: Path, max_samples: int, dataset_name: str) -> tuple[str, list[Any]]:
    loader = JsonlDatasetLoader()
    spec = DatasetSpec(
        name=dataset_name,
        source="jsonl",
        path=str(dataset_path),
        split="validation",
        max_samples=max_samples,
    )
    loaded = loader.load(spec)
    return loaded.spec.name, loaded.records


_METADATA_ONLY_REASON = "smoke inspects artifact metadata only; the artifact is never executed"
_SMOKE_UNSUPPORTED = (
    ("accuracy", "ratio"),
    ("latency_ms", "ms"),
    ("throughput", "tokens/s"),
    ("vram_gb", "GB"),
    ("energy_j", "J"),
)


#: Smoke checks metadata and bounds hashing: larger artifacts leave the hash unset
#: rather than turning the run into a full read of the weights.
SMOKE_HASH_MAX_BYTES = 256 * 1024 * 1024


def _file_sha256(path: str | None, max_bytes: int | None = None) -> str | None:
    """Chunked SHA-256 of a local artifact file.

    None when there is no readable file or it exceeds ``max_bytes``
    (default ``SMOKE_HASH_MAX_BYTES``).
    """
    if not path:
        return None
    limit = SMOKE_HASH_MAX_BYTES if max_bytes is None else max_bytes
    try:
        if not Path(path).is_file():
            return None
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb", buffering=0) as handle:
            return _hash_regular_file(handle, limit)
    except OSError:
        return None


def _hash_regular_file(handle: BinaryIO, limit: int) -> str | None:
    info = os.fstat(handle.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        return None
    digest = hashlib.sha256()
    remaining = info.st_size
    while remaining:
        chunk = handle.read(min(remaining, 1 << 20))
        if not chunk:
            return None
        digest.update(chunk)
        remaining -= len(chunk)
    if os.fstat(handle.fileno()).st_size != info.st_size:
        return None
    return digest.hexdigest()


@dataclass(frozen=True)
class _SmokeFacts:
    """What one smoke run observed; the input to its evidence envelope."""

    run_id: str
    seed: int | None
    perplexity: float | None = None
    max_samples: int | None = None
    failure_reason: str | None = None
    bundled_dataset: bool = False
    artifact_sha256: str | None = None


def _perplexity_metric(perplexity: float | None, failure_reason: str | None) -> MetricValue:
    if perplexity is not None and failure_reason is None:
        return MetricValue(
            name="perplexity",
            native_name="perplexity",
            unit="ratio",
            definition="exp of mean negative log-likelihood from the mock adapter over the smoke dataset",
            value=float(perplexity),
            status=MetricStatus.OK,
            provenance=MetricProvenance.MOCK_COMPUTED,
        )
    return unavailable_metric(
        "perplexity",
        status=MetricStatus.ERROR if failure_reason else MetricStatus.UNAVAILABLE,
        reason=failure_reason or "no perplexity computed",
        unit="ratio",
    )


def _unsupported_metrics(failure_reason: str | None) -> list[MetricValue]:
    return [
        unavailable_metric(
            name,
            status=MetricStatus.ERROR if failure_reason else MetricStatus.UNSUPPORTED,
            reason=failure_reason or _METADATA_ONLY_REASON,
            unit=unit,
        )
        for name, unit in _SMOKE_UNSUPPORTED
    ]


def _smoke_evidence(facts: _SmokeFacts) -> dict[str, Any]:
    """Evidence envelope for a smoke row.

    Only metadata is checked, so latency/accuracy/throughput/VRAM/
    energy are unsupported. Perplexity, when present, comes from the mock
    adapter over the smoke dataset, never from the artifact.
    """
    failed = facts.failure_reason is not None
    reason = (facts.failure_reason or "artifact smoke failed") if failed else None
    perplexity = _perplexity_metric(facts.perplexity, reason)
    has_ok = perplexity.status is MetricStatus.OK
    # Only the bundled sample is known fixture data; a caller-supplied JSONL is unknown.
    fixture = facts.bundled_dataset and not failed
    return EvidenceRecord(
        record_id=facts.run_id,
        workload_track=WorkloadTrack.LIKELIHOOD if has_ok else None,
        execution_kind=ExecutionKind.MOCK if has_ok else ExecutionKind.METADATA_ONLY,
        data_provenance=DataProvenance.FIXTURE if fixture else DataProvenance.UNKNOWN,
        capabilities=("likelihood",) if has_ok else (),
        versions=Versions(),
        seed=facts.seed,
        budget=Budget(max_samples=facts.max_samples),
        source_artifact_sha256=facts.artifact_sha256,
        metrics=(perplexity, *_unsupported_metrics(reason)),
        notes="Smoke checks artifact metadata. The mock adapter supplies any reported perplexity.",
    ).to_payload()


def _smoke_payload(
    metadata: RunMetadata,
    manifest: ModelManifest,
    manifest_path: Path,
    selection: ArtifactSelection,
    dataset_name: str | None,
    sample_count: int,
    facts: _SmokeFacts,
) -> dict[str, Any]:
    gpu_names = metadata.telemetry.system.gpu_names or []
    run = {
        "run_id": metadata.run_id,
        "run_name": metadata.run_name,
        "timestamp": metadata.timestamp,
        "gpu": gpu_names,
        "cuda": metadata.telemetry.system.cuda_version,
    }
    row = {
        "run_id": metadata.run_id,
        "status": selection.status,
        "timestamp": metadata.timestamp,
        "model_id": manifest.model_name,
        "model_family": manifest.model_family,
        "manifest_path": str(manifest_path),
        "source_format": selection.source_format,
        "runtime_format": selection.runtime_format,
        "generated_format": selection.generated_format,
        "quantization": selection.quantization_name,
        "bits": selection.bits,
        "artifact_path": selection.artifact_path,
        "gpu": gpu_names[0] if gpu_names else None,
        "cuda": metadata.telemetry.system.cuda_version,
        "throughput_tps": None,
        "generation_tokens": None,
        "peak_vram_gb": None,
        "perplexity": facts.perplexity,
        "dataset": dataset_name,
        "sample_count": sample_count,
        "failure_reason": facts.failure_reason,
    }
    return {"run": run, "result": row, "evidence": _smoke_evidence(facts)}


def _fallback_run_payload(manifest_path: Path, failure_reason: str) -> dict[str, Any]:
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_id = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.{int(time.time() % 1 * 1000):03d}Z-{secrets.token_hex(4)}-artifact-smoke-failed"
    row = {
        "run_id": run_id,
        "status": "failed",
        "timestamp": timestamp,
        "model_id": None,
        "model_family": None,
        "manifest_path": str(manifest_path),
        "source_format": None,
        "runtime_format": None,
        "generated_format": None,
        "quantization": None,
        "artifact_path": None,
        "gpu": None,
        "cuda": None,
        "throughput_tps": None,
        "generation_tokens": None,
        "peak_vram_gb": None,
        "perplexity": None,
        "dataset": "lambada-smoke",
        "sample_count": 0,
        "failure_reason": failure_reason,
    }
    return {
        "run": {
            "run_id": run_id,
            "run_name": "artifact-smoke-failed",
            "timestamp": timestamp,
        },
        "result": row,
        "evidence": _smoke_evidence(_SmokeFacts(run_id, None, failure_reason=failure_reason)),
    }


def _write_reports(output_dir: Path, formats: list[str], payload: dict[str, Any]) -> None:
    run_id = payload["run"]["run_id"]
    if "json" in formats:
        write_json(output_dir / "json" / f"{run_id}.artifact-smoke.json", payload)
    if "csv" in formats:
        evidence = payload["evidence"]
        perplexity = next(metric for metric in evidence["metrics"] if metric["name"] == "perplexity")
        row = {
            **payload["result"],
            "execution_kind": evidence["execution_kind"],
            "perplexity_provenance": perplexity["provenance"],
        }
        write_csv(output_dir / "csv" / f"{run_id}.artifact-smoke.csv", [row])


def _mock_profile(selection: ArtifactSelection) -> QuantizationProfile | None:
    registry = default_quantization_registry()
    name = selection.quantization_name
    if name == "none" and selection.bits == 16:
        name = "fp16"
    if selection.generated_format == "binary" or name not in registry.supported_names():
        return None
    profile = registry.get(name)
    if selection.bits is not None and profile.bits != selection.bits:
        return None
    return profile if profile.supported else None


def _evaluate_smoke(
    manifest: ModelManifest, profile: QuantizationProfile, records: list[Any]
) -> MetricsSummary:
    """Compute token perplexity over the smoke documents using the mock adapter."""
    adapter = build_model_adapter(
        ModelSpec(backend="mock", name=manifest.model_name, revision=manifest.source_artifact.hf_revision),
        profile,
    )
    accumulator = MetricsAccumulator()
    for record in records:
        accumulator.add(record, language_model_prediction(adapter, record), language_modeling=True)
    return accumulator.summary(None, None)


def run_artifact_smoke(
    manifest_path: Path,
    output_dir: Path,
    formats: list[str],
    dataset_path: Path | None = None,
    max_samples: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    try:
        manifest = load_manifest(manifest_path)
        metadata = build_metadata(f"artifact-smoke-{manifest.model_name}", seed)
        selection = select_artifact_for_smoke(manifest, manifest_path.parent)
    except Exception as exc:
        payload = _fallback_run_payload(manifest_path, str(exc))
        _write_reports(output_dir, formats, payload)
        return payload

    facts = _SmokeFacts(metadata.run_id, seed, failure_reason=selection.failure_reason)
    dataset_name = None
    sample_count = 0
    profile = _mock_profile(selection) if selection.status == "success" else None
    if profile is not None:
        try:
            dataset, dataset_name = _resolve_dataset_path(manifest_path, dataset_path)
            _, records = _load_smoke_dataset(dataset, max_samples, dataset_name)
            if not records:
                raise ValueError(f"No records loaded from dataset: {dataset}")
            metrics = _evaluate_smoke(manifest, profile, records)
            sample_count = len(records)
            facts = replace(
                facts, perplexity=metrics.perplexity, max_samples=max_samples,
                bundled_dataset=dataset_path is None,
            )
        except Exception as exc:
            selection = replace(selection, status="failed", failure_reason=str(exc))
            facts = replace(facts, failure_reason=selection.failure_reason)

    if selection.status == "success":
        facts = replace(facts, artifact_sha256=_file_sha256(selection.artifact_path))
    payload = _smoke_payload(
        metadata, manifest, manifest_path, selection, dataset_name, sample_count, facts
    )
    _write_reports(output_dir, formats, payload)
    return payload
