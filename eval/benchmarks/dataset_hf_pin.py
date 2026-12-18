"""Resolve Hugging Face dataset revisions to immutable commits."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from benchmarks.dataset_cache_models import requested_revision
from benchmarks.dataset_types import DatasetSpec

try:
    from huggingface_hub import HfApi
    from httpx import TransportError
except ImportError:
    HfApi = None
    HUB_TRANSPORT_ERRORS = (ConnectionError, TimeoutError)
else:
    HUB_TRANSPORT_ERRORS = (ConnectionError, TimeoutError, TransportError)


_COMMIT_SHA = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)


# Datasets 5.2 routes these names to packaged loaders even with the Hub URI prefix.
# Apply the same checks when reading a cache without the optional Hub packages.
_PACKAGED_LOADERS = frozenset(
    "csv json pandas parquet arrow text conll imagefolder audiofolder videofolder meshfolder "
    "pdffolder niftifolder webdataset xml hdf5 eval lance tsfile iceberg vortex mmcif pdb "
    "genbank fasta fastq harbor".split()
)
_REPO_ID = re.compile(r"(?:\b[\w.-]{1,96}\b/)?\b[\w.-]{1,96}\b", re.ASCII)


def validate_dataset_repo(hf_id: str) -> None:
    if (
        not isinstance(hf_id, str)
        or not _REPO_ID.fullmatch(hf_id)
        or hf_id.startswith("buckets/")
        or hf_id in _PACKAGED_LOADERS
        or hf_id.endswith((".git", ".py"))
        or ".." in hf_id
        or "--" in hf_id
    ):
        raise ValueError(f"invalid Hub dataset repository ID: {hf_id!r}")


def is_commit_sha(revision: str | None) -> bool:
    return revision is not None and _COMMIT_SHA.fullmatch(revision) is not None


def prepared_cache_dir(root: Path, hf_id: str, subset: str | None, revision: str) -> Path:
    # The Datasets offline fallback can otherwise select a different configuration.
    key = json.dumps([hf_id, subset]).encode("utf-8")
    return root / "hf" / hashlib.sha256(key).hexdigest() / revision


def dataset_source_uri(hf_id: str, subset: str | None, revision: str) -> str:
    uri = f"hf://datasets/{hf_id}"
    if subset:
        uri += f"/{subset}"
    return f"{uri}@{revision}"


def resolve_dataset_revision(spec: DatasetSpec) -> str:
    if not spec.hf_id:
        raise ValueError(f"hf dataset {spec.name!r} is missing hf_id")
    validate_dataset_repo(spec.hf_id)
    revision = requested_revision(spec)
    if _COMMIT_SHA.fullmatch(revision):
        return revision
    if HfApi is None:
        raise ImportError(
            "huggingface_hub is required to resolve Hugging Face revisions; "
            "run with `uv run --frozen --extra hub` from eval/"
        )
    try:
        resolved = HfApi().dataset_info(spec.hf_id, revision=revision).sha
    except HUB_TRANSPORT_ERRORS as exc:
        raise ConnectionError(f"cannot reach the Hub for {spec.hf_id}") from exc
    if not isinstance(resolved, str) or not _COMMIT_SHA.fullmatch(resolved):
        raise ValueError(
            f"Hugging Face returned an invalid commit SHA for {spec.hf_id!r}: "
            f"{resolved!r}"
        )
    return resolved
