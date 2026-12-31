from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.arc_easy.loader import ARCEasyLoader
from benchmarks.dataset_types import DatasetRecord, DatasetSpec


def _load_row(tmp_path: Path, choices: dict, answer_key: str | int) -> list[DatasetRecord]:
    path = tmp_path / "fictional_arc.jsonl"
    row = {"question": "Which planet did the rover visit?", "choices": choices, "answerKey": answer_key}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    spec = DatasetSpec(name="arc_easy", path=str(path), min_samples=1, cache_mode="offline")
    return ARCEasyLoader().load(spec).records


@pytest.mark.parametrize(
    ("choices", "answer_key", "field"),
    [
        ({"text": "Mars", "label": ["A", "B", "C", "D"]}, "A", "text"),
        ({"text": {"Mars": 0, "Venus": 1}, "label": ["A", "B"]}, "A", "text"),
        ({"text": ["Mars", 2], "label": ["A", "B"]}, "A", "text"),
        ({"text": ["Mars", "Venus"], "label": "AB"}, "A", "label"),
        ({"text": ["Mars", "Venus"], "label": {"A": 0, "B": 1}}, "A", "label"),
        ({"text": ["Mars", "Venus"], "label": ""}, 1, "label"),
        ({"text": ["Mars", "Venus"], "label": ["A"]}, "A", "label"),
    ],
)
def test_arc_loader_rejects_malformed_choice_arrays(
    tmp_path: Path, choices: dict, answer_key: str | int, field: str
) -> None:
    with pytest.raises(ValueError, match=rf"ARC choices\.{field} .* on line 1"):
        _load_row(tmp_path, choices, answer_key)


@pytest.mark.parametrize(
    ("label_fields", "answer_key", "index"),
    [
        ({"label": ["A", "B", "C", "D"]}, "A", 0),
        ({"label": ["A", "B", "C", "D"]}, " b ", 1),
        ({"label": ["A", "B", "C", "D"]}, "3", 2),
        ({"label": ["4", "3", "2", "1"]}, "02", 2),
        ({"label": [4, 3, 2, 1]}, 2, 2),
        ({}, 2, 1),
        ({"label": None}, "2", 1),
        ({"label": []}, "2", 1),
    ],
)
def test_arc_loader_preserves_choice_text_and_answer_resolution(
    tmp_path: Path, label_fields: dict, answer_key: str | int, index: int
) -> None:
    options = ["Mars", "Venus", "Earth", "Mercury"]
    assert _load_row(tmp_path, {"text": options, **label_fields}, answer_key) == [
        DatasetRecord(prompt="Which planet did the rover visit?", choices=options, answer_index=index)
    ]


def test_arc_offline_rejects_old_normalized_cache(tmp_path: Path) -> None:
    from benchmarks.dataset_mapped_cache import (
        MappedHfSpec,
        _persist_mapped_cache,
        normalized_cache_path,
        records_from_hf,
    )
    from benchmarks.dataset_support import catalog_entry
    from benchmarks.dataset_types import TaskKind

    entry = catalog_entry("arc_easy")
    assert entry is not None
    old = MappedHfSpec(
        "arc_easy", entry.hf_id, entry.hf_subset, entry.default_split,
        cache_dir=tmp_path, revision="a" * 40, mapper_version="1",
        task=TaskKind.MULTIPLE_CHOICE, mapper_name=entry.name,
    )
    old_path = normalized_cache_path(old)
    _persist_mapped_cache(
        old_path, [DatasetRecord("Planet?", choices=["M", "a", "r", "s"], answer_index=0)],
        old, old.revision,
    )
    assert records_from_hf(old, lambda row: None, allow_fetch=False)[0][0].choices == ["M", "a", "r", "s"]

    spec = DatasetSpec(
        "arc_easy", source="arc_easy", cache_dir=str(tmp_path),
        revision="a" * 40, cache_mode="offline", min_samples=1,
    )
    loaded = ARCEasyLoader().load(spec)
    assert loaded.metadata["fallback"] is True
    assert loaded.records
    assert all(record.choices != ["M", "a", "r", "s"] for record in loaded.records)
