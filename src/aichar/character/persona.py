"""Persona definition.

The persona is read-only: loaded once from file at startup and never modified by any module or conversation at runtime.
This ensures persona stability: the model always sees the exact same persona description, unaffected by chat history."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Persona(BaseModel):
    # extra="forbid" fails fast on typos instead of silently ignoring unknown fields; use extra_sections for custom entries
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    identity: str  # One or two sentences describing who the character is
    personality: list[str] = Field(default_factory=list)  # Personality traits
    principles: list[str] = Field(default_factory=list)  # How traits show in practice (keeps the model from overacting)
    speaking_style: list[str] = Field(default_factory=list)  # Speaking style
    appearance: list[str] = Field(default_factory=list)  # Appearance, only mentioned when asked
    background: str = ""  # Background and history
    owner_title: str = ""  # How the character addresses the owner (e.g. "Cap"); leave empty if there is no owner
    owner_relation: list[str] = Field(default_factory=list)  # Relationship with the owner
    likes: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    taboos: list[str] = Field(default_factory=list)  # Topics and actions that are off-limits
    example_lines: list[str] = Field(default_factory=list)  # Sample lines to help the model capture the character's voice
    # Free-form sections: heading -> bullet items, for adding custom lore without changing code
    extra_sections: dict[str, list[str]] = Field(default_factory=dict)


def load_persona(path: str | Path) -> Persona:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Persona file {p} not found. Copy config/persona.example.yaml and edit it.")
    return Persona.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
