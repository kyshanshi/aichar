"""Emotion module.

- engine.py: emotion engine using stdlib only, no model calls.
- appraise.py: event appraisal (lexicon -> rules -> model).
- service.py: wires the engine into the reply pipeline."""
from .service import EmotionService

__all__ = ["EmotionService"]
