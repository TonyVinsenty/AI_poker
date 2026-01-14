from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field


class PersonaOption(BaseModel):
    id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    prompt: str = Field(default="")


class PersonasConfig(BaseModel):
    styles: list[PersonaOption] = Field(default_factory=list)
    characters: list[PersonaOption] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LoadedPersonas:
    styles: list[PersonaOption]
    characters: list[PersonaOption]

    def style_by_id(self) -> dict[str, PersonaOption]:
        return {x.id: x for x in self.styles}

    def character_by_id(self) -> dict[str, PersonaOption]:
        return {x.id: x for x in self.characters}


def load_personas_config(path: Path) -> LoadedPersonas:
    raw = _load_json_with_fallback(path)
    cfg = PersonasConfig.model_validate(raw)

    # Ensure "standard" exists and is first (UI default).
    styles = _ensure_standard(cfg.styles, kind="style")
    chars = _ensure_standard(cfg.characters, kind="character")
    return LoadedPersonas(styles=styles, characters=chars)


def _ensure_standard(items: list[PersonaOption], *, kind: str) -> list[PersonaOption]:
    seen: set[str] = set()
    out: list[PersonaOption] = []
    for it in items:
        if it.id in seen:
            continue
        seen.add(it.id)
        out.append(it)
    if "standard" not in seen:
        out.insert(0, PersonaOption(id="standard", display_name="Standard", prompt=""))
    # Stable order but keep standard first.
    out.sort(key=lambda x: (0 if x.id == "standard" else 1, x.display_name, x.id))
    return out


def _load_json_with_fallback(path: Path) -> object:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ex = path.with_name("personas.example.json")
    if ex.exists():
        return json.loads(ex.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Personas config not found: {path} (and no {ex.name} fallback)")

