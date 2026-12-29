"""Dependency-free research primitives for use in experiment code."""

from .assembly import assemble
from .comparison import (
    BinaryChanges,
    GroupEffect,
    MatchedEffects,
    Pair,
    UnitEffect,
    align_pairs,
    binary_changes,
    joint_passes,
    matched_effects,
)
from .framing import Layout, decode, encode
from .plot import plot_effects
from .prefix import Groups, Limits, group, ordered
from .replay import FrozenModelChanged, ReplayResult, replay
from .scoring import Score, score_observation

__all__ = [
    "Groups",
    "Layout",
    "Limits",
    "assemble",
    "decode",
    "encode",
    "group",
    "joint_passes",
    "ordered",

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
