"""Filesystem-backed versioned model registry (artifacts + JSON metadata)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from fbmcp_ml.schemas.models import ModelSummary


@dataclass
class StoredModel:
    summary: ModelSummary
    pipeline: Any
    baseline_row: dict[str, Any]
    numeric_features: list[str]
    categorical_features: list[str]


class ModelRegistry:
    """Stores trained model artifacts under `<root>/<model_id>/v<N>/`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _model_dir(self, model_id: str) -> Path:
        # model_id is validated by Pydantic pattern ^[a-zA-Z0-9][a-zA-Z0-9._-]*$
        return self.root / model_id

    def next_version(self, model_id: str) -> int:
        model_dir = self._model_dir(model_id)
        if not model_dir.exists():
            return 1
        versions = [
            int(p.name[1:])
            for p in model_dir.iterdir()
            if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()
        ]
        return max(versions, default=0) + 1

    def save(self, stored: StoredModel) -> ModelSummary:
        version_dir = self._model_dir(stored.summary.model_id) / f"v{stored.summary.version}"
        version_dir.mkdir(parents=True, exist_ok=True)

        artifact = {
            "pipeline": stored.pipeline,
            "baseline_row": stored.baseline_row,
            "numeric_features": stored.numeric_features,
            "categorical_features": stored.categorical_features,
        }
        joblib.dump(artifact, version_dir / "artifact.joblib", compress=3)
        (version_dir / "metadata.json").write_text(
            stored.summary.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return stored.summary

    def _resolve_version_dir(self, model_id: str, version: int | None = None) -> Path | None:
        model_dir = self._model_dir(model_id)
        if not model_dir.exists():
            return None
        if version is not None:
            candidate = model_dir / f"v{version}"
            return candidate if candidate.exists() else None
        versions = [
            (int(p.name[1:]), p)
            for p in model_dir.iterdir()
            if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()
        ]
        if not versions:
            return None
        versions.sort(key=lambda item: item[0])
        return versions[-1][1]

    def load(self, model_id: str, version: int | None = None) -> StoredModel | None:
        version_dir = self._resolve_version_dir(model_id, version=version)
        if version_dir is None:
            return None
        meta_path = version_dir / "metadata.json"
        art_path = version_dir / "artifact.joblib"
        if not meta_path.exists() or not art_path.exists():
            return None
        summary = ModelSummary.model_validate_json(meta_path.read_text(encoding="utf-8"))
        artifact = joblib.load(art_path)
        return StoredModel(
            summary=summary,
            pipeline=artifact["pipeline"],
            baseline_row=artifact["baseline_row"],
            numeric_features=artifact["numeric_features"],
            categorical_features=artifact["categorical_features"],
        )

    def get_summary(self, model_id: str, version: int | None = None) -> ModelSummary | None:
        version_dir = self._resolve_version_dir(model_id, version=version)
        if version_dir is None:
            return None
        meta_path = version_dir / "metadata.json"
        if not meta_path.exists():
            return None
        return ModelSummary.model_validate_json(meta_path.read_text(encoding="utf-8"))

    def list_latest(self) -> list[ModelSummary]:
        summaries: list[ModelSummary] = []
        if not self.root.exists():
            return summaries
        for entry in sorted(self.root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            summary = self.get_summary(entry.name)
            if summary is not None:
                summaries.append(summary)
        return summaries

    def delete(self, model_id: str) -> bool:
        model_dir = self._model_dir(model_id)
        if not model_dir.exists():
            return False
        shutil.rmtree(model_dir)
        return True
