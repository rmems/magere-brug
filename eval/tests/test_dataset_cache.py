"""Regression tests for dataset pins, cache refresh, and input diagnostics."""

from __future__ import annotations

import errno
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks import dataset_cache_hf, dataset_mapped_cache
from benchmarks.dataset_cache import (
    MANIFEST_FILENAME,
    RECORDS_FILENAME,
    CacheMode,
    CacheValidationError,
    DatasetCache,
    FetchResult,
    checksum_bytes,
)
from benchmarks.dataset_cache_io import read_in_dir, write_in_dir
from benchmarks.dataset_mapped_cache import MappedHfSpec, records_from_hf
from benchmarks.dataset_support import _load_hf_or_fallback
from benchmarks.dataset_types import DatasetRecord, DatasetSpec
from benchmarks.datasets import JsonlDatasetLoader
from benchmarks.lambada.loader import calculate_perplexity


def _fetch(spec: DatasetSpec) -> FetchResult:
    assert spec.revision
    return FetchResult([DatasetRecord("prompt", "answer")], "hf://datasets/owner/toy", spec.revision)


def _offline(*args):
    pytest.fail("offline reuse must not fetch or resolve a revision")


@pytest.mark.parametrize("revision", [None, "main", "feature/eval"])
def test_branch_cache_reuses_pin_without_hub(tmp_path, monkeypatch, revision) -> None:
    spec = DatasetSpec("toy", source="hf", hf_id="owner/toy", revision=revision)
    online = DatasetCache(tmp_path, CacheMode.ONLINE)
    monkeypatch.setattr(dataset_cache_hf, "resolve_huggingface_revision", lambda spec: "a" * 40)
    initial = online.load(spec, _fetch)
    assert initial.cache_path == online.entry_dir(online.key_for(spec, resolved_revision="a" * 40))
    monkeypatch.setattr(dataset_cache_hf, "resolve_huggingface_revision", _offline)
    for mode in (CacheMode.OFFLINE, CacheMode.PREFER_CACHE):
        hit = DatasetCache(tmp_path, mode).load(spec, _offline)
        assert hit.cache_hit
        assert hit.records == initial.records
        assert hit.manifest.resolved_revision == "a" * 40


def test_online_moves_only_the_requested_branch(tmp_path, monkeypatch) -> None:
    spec = DatasetSpec("toy", source="hf", hf_id="owner/toy")
    cache = DatasetCache(tmp_path, CacheMode.ONLINE)
    pins = iter(["a" * 40, "b" * 40])
    monkeypatch.setattr(dataset_cache_hf, "resolve_huggingface_revision", lambda spec: next(pins))
    first = cache.load(spec, _fetch)
    second = cache.load(spec, _fetch)
    offline = DatasetCache(tmp_path, CacheMode.OFFLINE)
    assert offline.load(spec, _offline).cache_path == second.cache_path
    assert offline.load(replace(spec, revision="a" * 40), _offline).cache_path == first.cache_path
    ref = next(tmp_path.glob("*.ref"))
    ref.write_bytes(b"/" * 40)
    with pytest.raises(CacheValidationError, match="invalid cached revision"):
        offline.load(spec, _offline)


def test_invalid_record_with_matching_checksum_is_quarantined(tmp_path) -> None:
    spec = DatasetSpec("toy", source="hf", hf_id="owner/toy", revision="a" * 40)
    entry = DatasetCache(tmp_path, CacheMode.ONLINE).load(spec, _fetch).cache_path
    invalid = b'{"prompt": ""}\n'
    (entry / RECORDS_FILENAME).write_bytes(invalid)
    path = entry / MANIFEST_FILENAME
    manifest = json.loads(path.read_bytes())
    manifest["checksum_sha256"] = checksum_bytes(invalid)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CacheValidationError) as failure:
        DatasetCache(tmp_path, CacheMode.OFFLINE).load(spec, _offline)
    assert failure.value.reason == "invalid-record line=1"
    assert (failure.value.quarantined_to / RECORDS_FILENAME).read_bytes() == invalid


@pytest.mark.parametrize("code,read,write", [
    (errno.EACCES, "unreadable-entry", "unwritable-entry"),
    (errno.ENOSPC, "unreadable-entry", "unwritable-entry"),
    (errno.ELOOP, "unsafe-symlink", "unsafe-symlink"),
])
def test_open_errors_are_classified(tmp_path, code, read, write) -> None:
    with patch("benchmarks.dataset_cache_io.os.open", side_effect=OSError(code, "test")):
        with pytest.raises(CacheValidationError) as reader:
            read_in_dir(0, "file", tmp_path)
        with pytest.raises(CacheValidationError) as writer:
            write_in_dir(0, "file", b"data", tmp_path)
    assert reader.value.reason == read
    assert writer.value.reason == write


def test_refresh_replaces_mapped_rows_even_at_same_commit(tmp_path, monkeypatch) -> None:
    spec = MappedHfSpec("toy", "owner/toy", None, "validation", cache_dir=tmp_path)
    monkeypatch.setattr(dataset_mapped_cache, "_remote_commit", lambda spec: "c" * 40)
    rows = iter(["before", "after"])
    monkeypatch.setattr(
        dataset_mapped_cache, "_load_hf_rows", lambda *_: [{"prompt": next(rows)}]
    )

    def mapper(raw):
        return DatasetRecord(raw["prompt"], "answer")

    assert records_from_hf(spec, mapper)[0][0].prompt == "before"
    assert records_from_hf(spec, mapper, refresh=True)[0][0].prompt == "after"
    assert records_from_hf(spec, mapper, allow_fetch=False)[0][0].prompt == "after"


def test_invalid_mode_never_falls_back_to_fixture(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PEIRA_DATASET_CACHE_MODE", "offlin")
    fixture = tmp_path / "toy.jsonl"
    fixture.write_text('{"prompt":"fixture","reference":"answer"}\n', encoding="utf-8")
    spec = DatasetSpec("toy", source="hf", hf_id="owner/toy", cache_dir=str(tmp_path))
    with pytest.raises(ValueError, match="unknown cache mode"):
        _load_hf_or_fallback(spec, None, fixture, _offline)


@pytest.mark.parametrize("bad", ['{"reference":"x"}', "null", "[]", '{"prompt":""}'])
def test_malformed_jsonl_identifies_the_row(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "toy.jsonl"
    path.write_text("\n" + bad, encoding="utf-8")
    with pytest.raises(ValueError, match="line 2 in .*toy.jsonl"):
        JsonlDatasetLoader().load(DatasetSpec("toy", path=str(path)))


def test_lambada_uses_natural_log_probabilities() -> None:
    assert calculate_perplexity([-0.5, -1.5], [2]) == pytest.approx(math.e)
