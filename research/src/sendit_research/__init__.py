"""Dependency-free research primitives for use in experiment code."""

from .comparison import (
    BinaryChanges,
    GroupEffect,
    MatchedEffects,
    Pair,
    UnitEffect,
    align_pairs,
    binary_changes,
    matched_effects,
)
from .plot import plot_effects
from .replay import FrozenModelChanged, ReplayResult, replay
from .scoring import Score, score_observation

__all__ = [
    "BinaryChanges",
    "FrozenModelChanged",
    "GroupEffect",
    "MatchedEffects",
    "Pair",
    "ReplayResult",
    "Score",
    "UnitEffect",
    "align_pairs",
    "binary_changes",
    "matched_effects",
    "plot_effects",
    "replay",
    "score_observation",
]
