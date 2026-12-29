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
from .coverage import ScheduleCoverage, schedule_coverage
from .framing import Layout, decode, encode
from .plot import plot_effects
from .prefix import Groups, Limits, group, ordered
from .prefix_replay import PrefixReplay, replay_prefixes
from .replay import FrozenModelChanged, ReplayResult, replay
from .scoring import Score, score_observation

__all__ = [
    "BinaryChanges",
    "FrozenModelChanged",
    "GroupEffect",
    "Groups",
    "Layout",
    "Limits",
    "MatchedEffects",
    "Pair",
    "PrefixReplay",
    "ReplayResult",
    "ScheduleCoverage",
    "Score",
    "UnitEffect",
    "align_pairs",
    "assemble",
    "binary_changes",
    "decode",
    "encode",
    "group",
    "joint_passes",
    "matched_effects",
    "ordered",
    "plot_effects",
    "replay",
    "replay_prefixes",
    "schedule_coverage",
    "score_observation",
]
