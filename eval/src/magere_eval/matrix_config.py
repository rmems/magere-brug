"""Read and validate experiment matrix definitions and selection filters."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from benchmarks.datasets import DatasetSpec

MATRIX_VERSION = "1.0.0"

# Families from corinth-canal's Vultr sprint lineup (RM-105).
CORINTH_CANAL_FAMILIES = (
    "olmoe",
    "qwen3moe",
    "gemma4",
    "deepseek2",
    "llamamoe",
    "zaya",
)

_CELL_ID_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class MatrixError(ValueError):
    """Raised when a matrix config, selection, or progress file is invalid."""


class MatrixSelect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[str] | None = None
    families: list[str] | None = None
    quantization: list[str] | None = None
    datasets: list[str] | None = None


class MatrixExclude(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    family: str | None = None
    quantization: str | None = None
    dataset: str | None = None

    @model_validator(mode="after")
    def _at_least_one_constraint(self) -> MatrixExclude:
        if not any((self.model, self.family, self.quantization, self.dataset)):
            raise ValueError("exclude entry must set at least one of model/family/quantization/dataset")
        return self


class MatrixModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    family: str
    backend: str = "mock"
    revision: str | None = "local"
    quantization: list[str] | None = None


class MatrixDatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    split: str | None = None
    source: str = "jsonl"
    path: str | None = None
    hf_id: str | None = None
    hf_subset: str | None = None
    revision: str | None = None
    max_samples: int | None = Field(default=None, ge=1)


class MatrixFileConfig(BaseModel):
    """On-disk matrix definition (JSON or TOML)."""

    model_config = ConfigDict(extra="forbid")

    matrix_version: str = MATRIX_VERSION
    matrix_name: str
    comment: str | None = None
    seed: int = 0
    baseline_quantization: str = "fp16"
    models: list[MatrixModelConfig]
    quantization: list[str] = Field(default_factory=lambda: ["fp16"])
    datasets: list[MatrixDatasetConfig]
    select: MatrixSelect | None = None
    exclude: list[MatrixExclude] = Field(default_factory=list)

    @field_validator("matrix_version")
    @classmethod
    def _supported_matrix_version(cls, value: str) -> str:
        if value != MATRIX_VERSION:
            raise ValueError(
                f"unsupported matrix_version {value!r}; expected {MATRIX_VERSION}"
            )
        return value

    @model_validator(mode="after")
    def _non_empty(self) -> MatrixFileConfig:
        if not self.models:
            raise ValueError("matrix config must list at least one model")
        if not self.datasets:
            raise ValueError("matrix config must list at least one dataset")
        return self


@dataclass(frozen=True)
class MatrixModelSpec:
    name: str
    family: str
    backend: str
    revision: str | None
    quantization: tuple[str, ...]


@dataclass(frozen=True)
class MatrixCell:
    model: MatrixModelSpec
    quantization: str
    dataset: DatasetSpec

    @property
    def cell_id(self) -> str:
        return "__".join(
            (
                slugify(self.model.name),
                slugify(self.quantization),
                slugify(self.dataset.name),
            )
        )


@dataclass(frozen=True)
class MatrixSelection:
    models: frozenset[str] | None = None
    families: frozenset[str] | None = None
    quantization: frozenset[str] | None = None
    datasets: frozenset[str] | None = None

    def allows(self, cell: MatrixCell) -> bool:
        pairs = (
            (self.models, cell.model.name),
            (self.families, cell.model.family),
            (self.quantization, cell.quantization),
            (self.datasets, cell.dataset.name),
        )
        return all(_set_allows(allowed, value) for allowed, value in pairs)


@dataclass(frozen=True)
class ExperimentMatrix:
    name: str
    seed: int
    baseline_quantization: str
    cells: tuple[MatrixCell, ...]
    config_path: Path | None
    select: MatrixSelection
    exclude: tuple[MatrixExclude, ...]


def slugify(value: str) -> str:
    slug = _CELL_ID_SAFE.sub("-", value.strip()).strip(".-")
    if not slug:
        raise MatrixError(f"cannot derive a filesystem-safe id from {value!r}")
    return slug


def load_matrix_config(path: Path) -> MatrixFileConfig:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MatrixError(f"cannot read matrix config {path}: {exc}") from exc

    suffix = path.suffix.lower()
    try:
        if suffix == ".toml":
            raw = tomllib.loads(text)
        elif suffix == ".json":
            raw = json.loads(text)
        else:
            raise MatrixError(
                f"unsupported matrix config suffix {suffix!r}; use .json or .toml"
            )
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise MatrixError(f"invalid matrix config {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise MatrixError(f"matrix config root must be an object: {path}")
    try:
        return MatrixFileConfig.model_validate(raw)
    except ValidationError as exc:
        raise MatrixError(f"invalid matrix config {path}: {exc}") from exc


def selection_from_config(select: MatrixSelect | None) -> MatrixSelection:
    if select is None:
        return MatrixSelection()
    return MatrixSelection(
        models=_optional_set(select.models),
        families=_optional_set(select.families),
        quantization=_optional_set(select.quantization),
        datasets=_optional_set(select.datasets),
    )


def merge_selections(*selections: MatrixSelection) -> MatrixSelection:
    merged = MatrixSelection()
    for selection in selections:
        merged = MatrixSelection(
            models=_intersect(merged.models, selection.models),
            families=_intersect(merged.families, selection.families),
            quantization=_intersect(merged.quantization, selection.quantization),
            datasets=_intersect(merged.datasets, selection.datasets),
        )
    return merged


def _set_allows(allowed: frozenset[str] | None, value: str) -> bool:
    return allowed is None or value in allowed


def _optional_set(values: list[str] | None) -> frozenset[str] | None:
    if values is None:
        return None
    return frozenset(values)


def _intersect(
    left: frozenset[str] | None, right: frozenset[str] | None
) -> frozenset[str] | None:
    if left is None:
        return right
    if right is None:
        return left
    return left & right
