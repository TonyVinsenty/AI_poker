from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    model_id: str = Field(..., description="OpenRouter model id, e.g. 'openai/gpt-4o-mini'")
    display_name: str = Field(..., description="Public name shown in UI, e.g. 'ChatGPT'")


class ProfilesConfig(BaseModel):
    test: list[ModelSpec] = Field(default_factory=list)
    prod: list[ModelSpec] = Field(default_factory=list)


class AppModelsConfig(BaseModel):
    profiles: ProfilesConfig


@dataclass(frozen=True, slots=True)
class LoadedModels:
    profile: Literal["test", "prod"]
    models: list[ModelSpec]


def load_models_config(path: Path, profile: Literal["test", "prod"]) -> LoadedModels:
    raw = _load_json_with_fallback(path)
    cfg = AppModelsConfig.model_validate(raw)
    models = cfg.profiles.test if profile == "test" else cfg.profiles.prod
    return LoadedModels(profile=profile, models=models)


def _load_json_with_fallback(path: Path) -> object:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    # Fallback to example file next to it.
    ex = path.with_name("models.example.json")
    if ex.exists():
        return json.loads(ex.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Models config not found: {path} (and no {ex.name} fallback)")

