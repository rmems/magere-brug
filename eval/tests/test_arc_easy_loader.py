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
