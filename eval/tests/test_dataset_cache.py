"""Regression tests for dataset pins, cache refresh, and input diagnostics."""

from __future__ import annotations

import errno
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks import dataset_cache_hf, dataset_mapped_cache, dataset_hf_pin
from benchmarks.dataset_cache import (
    MANIFEST_FILENAME,
    RECORDS_FILENAME,
    CacheMode,
    CacheMissError,
    CacheValidationError,
    DatasetCache,
    FetchResult,
    checksum_bytes,
)
from benchmarks.dataset_cache_io import read_in_dir, write_in_dir
from benchmarks.dataset_mapped_cache import MappedHfSpec, records_from_hf
from benchmarks.dataset_support import _load_hf_or_fallback, catalog_entry
from benchmarks.hellaswag.loader import map_hellaswag_row
from benchmarks.dataset_types import DatasetRecord, DatasetSpec
from benchmarks.datasets import JsonlDatasetLoader
from benchmarks.lambada.loader import calculate_perplexity


def _fetch(spec: DatasetSpec) -> FetchResult:
    assert spec.revision
    return FetchResult([DatasetRecord("prompt", "answer")], "hf://datasets/owner/toy", spec.revision)


def _offline(*args, **kwargs):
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
    assert (failure.value.quarantined_to / "entry" / RECORDS_FILENAME).read_bytes() == invalid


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


@pytest.mark.parametrize("label", [True, 1.9])
def test_hellaswag_requires_integral_labels(label) -> None:
    raw = {"ctx": "q", "endings": ["a", "b", "c", "d"], "label": label}
    with pytest.raises(ValueError, match="integer"):
        map_hellaswag_row(raw)
    assert map_hellaswag_row({**raw, "label": "1"}).answer_index == 1


def test_quarantine_note_does_not_open_rejected_fifo(tmp_path) -> None:
    cache = DatasetCache(tmp_path, CacheMode.OFFLINE)
    spec = DatasetSpec("toy", hf_id="owner/toy", revision="a" * 40)
    entry = cache.entry_dir(cache.key_for(spec))
    entry.mkdir()
    os.mkfifo(entry / "quarantine.json")
    with pytest.raises(CacheValidationError) as error:
        cache.load(spec, _offline)
    wrapper = error.value.quarantined_to
    assert (wrapper / "entry" / "quarantine.json").is_fifo()
    assert (wrapper / "quarantine.json").is_file()


@pytest.mark.parametrize("problem", [FileNotFoundError("bad pin"), RuntimeError("bad checksum")])
def test_invalid_hub_data_does_not_select_fixtures(tmp_path, monkeypatch, problem) -> None:
    from benchmarks.piqa.loader import PIQALoader

    def invalid(*args, **kwargs):
        raise problem

    spec = DatasetSpec("piqa", source="piqa", revision="d" * 40, cache_dir=str(tmp_path))
    monkeypatch.setattr(dataset_mapped_cache, "hf_load_dataset", invalid)
    with pytest.raises(type(problem), match=str(problem)):
        PIQALoader().load(spec)


def test_generic_hub_cache_only_publishes_valid_task_rows_and_upstream_license(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace
    from benchmarks.datasets import HuggingFaceDatasetLoader

    class Split(list):
        info = SimpleNamespace(license="upstream")

    samples = Split([{"prompt": "p", "choices": ["a", "b"], "answer_index": 0}])
    monkeypatch.setattr(dataset_cache_hf, "hf_load_dataset", lambda **kwargs: samples)
    spec = DatasetSpec("piqa", source="hf", hf_id="owner/example", cache_dir=str(tmp_path),
                       cache_root=str(tmp_path), revision="a" * 40, cache_mode="online", min_samples=1)
    loader = HuggingFaceDatasetLoader()
    first = loader.load(replace(spec, upstream_license="override"))
    assert first.metadata["dataset_upstream_license"] == "override"
    samples[:] = [{"prompt": "missing choices"}]
    with pytest.raises(ValueError, match="choices"):
        loader.load(replace(spec, revision="b" * 40))
    monkeypatch.setattr(dataset_cache_hf, "hf_load_dataset", _offline)
    cached = loader.load(replace(spec, cache_mode="offline"))
    assert cached.metadata["dataset_upstream_license"] == "upstream"
    with pytest.raises(CacheMissError):
        loader.load(replace(spec, revision="b" * 40, cache_mode="offline"))


def test_hub_transport_failure_keeps_cache(tmp_path, monkeypatch) -> None:
    class Timeout(Exception):
        pass

    class Hub:
        def dataset_info(self, *args, **kwargs):
            raise Timeout

    monkeypatch.setattr(dataset_hf_pin, "HUB_TRANSPORT_ERRORS", (Timeout,))
    monkeypatch.setattr(dataset_hf_pin, "HfApi", Hub)
    spec = MappedHfSpec("toy", "owner/toy", None, "test", cache_dir=tmp_path)
    cache = dataset_mapped_cache
    path = cache.normalized_cache_path(spec)
    cache._persist_mapped_cache(path, [DatasetRecord("cached", "a")], spec, "a" * 40)
    rows, metadata = records_from_hf(spec, _offline, refresh=True)
    assert metadata["stale"] and rows[0].prompt == "cached"


def test_invalid_cache_name_never_falls_back_to_sample(tmp_path, monkeypatch) -> None:
    from benchmarks.piqa.loader import PIQALoader

    monkeypatch.setattr(dataset_mapped_cache, "hf_load_dataset", _offline)
    spec = DatasetSpec("PIQA validation", source="piqa", cache_dir=str(tmp_path))
    with pytest.raises(ValueError, match="cache name"):
        PIQALoader().load(spec)


def test_mapping_error_never_falls_back_to_sample(tmp_path, monkeypatch) -> None:
    from benchmarks.piqa.loader import PIQALoader

    monkeypatch.setattr(dataset_mapped_cache, "hf_load_dataset", lambda *a, **kw: [{}])

    def mapper(self, row):
        if not row:
            raise ValueError("invalid upstream row")
        return DatasetRecord("p", choices=["a", "b"], answer_index=0)

    monkeypatch.setattr(PIQALoader, "map_row", mapper)
    spec = DatasetSpec("piqa", source="piqa", cache_dir=str(tmp_path))
    with pytest.raises(ValueError, match="invalid upstream row"):
        PIQALoader().load(spec)


@pytest.mark.parametrize("split", ["validation[:1]", "train+test"])
@pytest.mark.parametrize("source", ["piqa", "jsonl"])
def test_local_file_rejects_hub_split_expression(tmp_path, split, source) -> None:
    from benchmarks.datasets import default_dataset_registry

    sample = tmp_path / "sample.jsonl"
    sample.write_text('{"prompt":"p","choices":["a","b"],"answer_index":0}\n')
    spec = DatasetSpec("piqa", source=source, split=split, path=str(sample))
    with pytest.raises(ValueError, match="split expression"):
        default_dataset_registry().loader_for(source).load(spec)


def test_piqa_default_pin_and_split_expression(tmp_path, monkeypatch) -> None:
    captured = []

    def loader(*args, **kwargs):
        captured.append(kwargs)
        return [{"prompt": "one"}]

    monkeypatch.setattr(dataset_mapped_cache, "hf_load_dataset", loader)
    spec = DatasetSpec("piqa", source="piqa", split="validation[:1]", cache_dir=str(tmp_path))
    for revision in (None, "b" * 40):
        _load_hf_or_fallback(
            replace(spec, revision=revision), catalog_entry("piqa"), None,
            lambda row: DatasetRecord(row["prompt"], choices=["x", "y"], answer_index=0),
        )
    assert [call["revision"] for call in captured] == ["142c51238b3ca2bc61e9a075913871b8b600e8e1", "b" * 40]
    assert all(call["split"] == "validation[:1]" for call in captured)
    assert all("[" not in child.name for child in tmp_path.rglob("*"))


@pytest.mark.parametrize("hf_id", [
    "buckets/owner/name", "buckets/demo", "json", "parquet", "text", "imagefolder",
    "../local", "owner/name/config", "https://example.com/repo", "bad--name", "repo.git",
])
def test_pinned_hub_loads_require_dataset_repository_ids(tmp_path, monkeypatch, hf_id) -> None:
    pin = "c" * 40
    monkeypatch.setattr(dataset_mapped_cache, "hf_load_dataset", _offline)
    monkeypatch.setattr(dataset_cache_hf, "hf_load_dataset", _offline)
    mapped = MappedHfSpec("toy", hf_id, None, "test", revision=pin, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="repository"):
        dataset_cache_hf.load_hf_split(hf_id, None, "test", pin, tmp_path)
    with pytest.raises(ValueError, match="repository"):
        dataset_mapped_cache._load_hf_rows(mapped, pin)
    spec = DatasetSpec("toy", source="hf", hf_id=hf_id, revision=pin)
    with pytest.raises(ValueError, match="repository"):
        dataset_hf_pin.resolve_dataset_revision(spec)
    with pytest.raises(ValueError, match="repository"):
        DatasetCache(tmp_path, CacheMode.OFFLINE).load(spec, _offline)
    with pytest.raises(ValueError, match="repository"):
        records_from_hf(mapped, _offline, allow_fetch=False)


def test_hub_prepared_cache_is_isolated_by_pin(tmp_path, monkeypatch) -> None:
    calls = []

    def load(*args, **kwargs):
        assert (args[0] if args else kwargs["path"]) == "hf://datasets/owner/toy"
        calls.append(Path(kwargs["cache_dir"]))
        return []

    monkeypatch.setattr(dataset_mapped_cache, "hf_load_dataset", load)
    monkeypatch.setattr(dataset_cache_hf, "hf_load_dataset", load)
    spec = MappedHfSpec("toy", "owner/toy", None, "validation", cache_dir=tmp_path)
    for pin in ("a" * 40, "b" * 40):
        dataset_mapped_cache._load_hf_rows(spec, pin)
        dataset_cache_hf.load_hf_split("owner/toy", None, "validation", pin, tmp_path)
        dataset_mapped_cache._load_hf_rows(replace(spec, hf_subset="de"), pin)
        dataset_cache_hf.load_hf_split("owner/toy", "de", "validation", pin, tmp_path)
    assert calls[::2] == calls[1::2]
    assert len(set(calls)) == 4
    assert all(path.is_relative_to(tmp_path / "hf") for path in calls)


def test_no_publication_without_a_commit_or_safe_cache_path(tmp_path, monkeypatch) -> None:
    spec = MappedHfSpec("toy", "owner/toy", None, "test", cache_dir=tmp_path)
    monkeypatch.setattr(dataset_mapped_cache, "_remote_commit", lambda _: None)
    monkeypatch.setattr(dataset_mapped_cache, "hf_load_dataset", _offline)
    with pytest.raises(RuntimeError, match="resolve dataset commit"):
        records_from_hf(spec, _offline)
    with pytest.raises(ValueError, match="name or split"):
        records_from_hf(replace(spec, split="../../../escape"), _offline)
    assert not list(tmp_path.iterdir())


def test_same_task_and_display_name_do_not_share_different_row_mappers(tmp_path, monkeypatch) -> None:
    spec = DatasetSpec("toy", hf_id="owner/toy", cache_dir=str(tmp_path),
                       revision="d" * 40, split="validation")
    monkeypatch.setattr(dataset_mapped_cache, "_load_hf_rows", lambda *_: [{}])

    def load(name):
        return _load_hf_or_fallback(
            replace(spec, source=name), catalog_entry(name), None,
            lambda row: DatasetRecord(name, choices=["a", "b"], answer_index=1),
        )[0][0].prompt

    assert load("piqa") == "piqa"
    assert load("hellaswag") == "hellaswag"


@pytest.mark.parametrize("source", ["hf", "piqa"])
def test_short_refresh_does_not_replace_usable_revision(source, tmp_path, monkeypatch) -> None:
    from benchmarks.datasets import default_dataset_registry

    spec = DatasetSpec("piqa", source=source, hf_id="owner/qa", revision="branch", cache_mode="online",
                       cache_dir=str(tmp_path), cache_root=str(tmp_path), min_samples=2)
    loader = default_dataset_registry().loader_for(source)
    rows = [{"prompt": "first", "choices": ["a", "b"], "answer_index": 0}] * 2
    revision = "a" * 40
    monkeypatch.setattr(dataset_cache_hf, "resolve_dataset_revision",
                        lambda s: revision if s.revision == "branch" else s.revision)
    monkeypatch.setattr(dataset_mapped_cache, "_remote_commit", lambda _: revision)
    for module in (dataset_cache_hf, dataset_mapped_cache):
        monkeypatch.setattr(module, "hf_load_dataset", lambda *args, **kwargs: rows)
    assert len(loader.load(spec).records) == 2
    revision = "b" * 40
    with pytest.raises(ValueError, match="at least 2 samples"):
        loader.load(replace(spec, max_samples=1))
    rows.clear()
    with pytest.raises(ValueError, match="at least 2 samples"):
        loader.load(spec)
    assert len(loader.load(replace(spec, cache_mode="offline")).records) == 2


@pytest.mark.parametrize("name", ["lambada", "gsm8k"])
@pytest.mark.parametrize("local", [True, False])
def test_reference_only_inputs_reject_choice_fields(name, local, tmp_path, monkeypatch) -> None:
    from benchmarks.datasets import default_dataset_registry

    bad = {"prompt": "p", "reference": "a", "choices": ["a", "b"], "answer_index": 9}
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(bad))
    monkeypatch.setattr(dataset_mapped_cache, "_load_hf_rows", lambda *_: [bad])
    spec = DatasetSpec(name, source=name, cache_dir=str(tmp_path), revision="a" * 40,
                       path=str(path) if local else None)
    with pytest.raises(ValueError, match="choice fields|answer_index"):
        default_dataset_registry().loader_for(name).load(spec)


def test_mapped_publication_never_writes_through_a_derived_name(tmp_path, monkeypatch) -> None:
    cache = dataset_mapped_cache
    spec = MappedHfSpec("toy", "owner/toy", None, "test", cache_dir=tmp_path, revision="a" * 40)
    path = cache.normalized_cache_path(spec)
    target = tmp_path / "other"
    target.write_bytes(b"preserve")
    original = DatasetRecord.to_payload

    def during_serialization(self):
        for temp in path.parent.glob("*.jsonl"):
            cache.cache_sidecar_path(temp).symlink_to(target)
        return original(self)

    monkeypatch.setattr(DatasetRecord, "to_payload", during_serialization)
    rows = [DatasetRecord("first", "answer")]
    saved = cache._persist_mapped_cache(path, rows, spec, spec.revision)
    assert target.read_bytes() == b"preserve"
    metadata = json.loads(cache.cache_sidecar_path(path).read_bytes())
    assert metadata["content_sha256"] == cache.jsonl_content_digest(saved)


def test_interrupted_mapped_refresh_keeps_the_previous_generation(tmp_path, monkeypatch) -> None:
    cache = dataset_mapped_cache
    spec = MappedHfSpec("toy", "owner/toy", None, "test", cache_dir=tmp_path, revision="a" * 40)
    path = cache.normalized_cache_path(spec)
    cache._persist_mapped_cache(path, [DatasetRecord("first", "answer")], spec, spec.revision)
    replace_file = cache.os.replace

    def interrupt(source, dest):
        if dest == cache.cache_sidecar_path(path):
            raise OSError("interrupted")
        replace_file(source, dest)

    monkeypatch.setattr(cache.os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        cache._persist_mapped_cache(path, [DatasetRecord("second", "answer")], spec, spec.revision)
    records, metadata = records_from_hf(spec, _offline, allow_fetch=False)
    assert records[0].prompt == "first"
    assert Path(metadata["path"]).is_file()


def test_mapped_license_override_survives_offline_reuse(tmp_path, monkeypatch) -> None:
    spec = DatasetSpec("toy", hf_id="owner/toy", cache_dir=str(tmp_path),
                       revision="d" * 40, upstream_license="test-license")
    monkeypatch.setattr(dataset_mapped_cache, "_load_hf_rows", lambda *_: [{"prompt": "example"}])
    for mode in ("online", "offline"):
        _, metadata = _load_hf_or_fallback(
            replace(spec, cache_mode=mode), None, None, lambda row: DatasetRecord(row["prompt"], "a")
        )
        assert metadata["dataset_upstream_license"] == "test-license"
