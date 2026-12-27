"""Ways to search: at random, on a grid, or by evolving the best settings so far."""

from __future__ import annotations

import importlib
import itertools
import json
import math
import random
from collections.abc import Sequence
from statistics import median
from typing import Any

from ..domain.study import Range
from ..ports.search import SearchPort, Space, Trial

_TRIES = 200


def draw(choice: tuple[Any, ...] | Range, rng: random.Random) -> Any:
    """Pick one value at random."""
    if not isinstance(choice, Range):
        return rng.choice(choice)
    if choice.log:
        value = math.exp(rng.uniform(math.log(choice.low), math.log(choice.high)))
    else:
        value = rng.uniform(choice.low, choice.high)
    return _tidy(value, choice)


def _tidy(value: float, choice: Range) -> float | int:
    value = min(choice.high, max(choice.low, value))
    # Six digits are plenty, and short numbers are easier to read and to type again.
    return round(value) if choice.whole else float(f"{value:.6g}")


def nudge(value: Any, choice: tuple[Any, ...] | Range, rng: random.Random) -> Any:
    """Move a value a little: to a neighbour in a list, or a short way inside a range."""
    if not isinstance(choice, Range):
        place = choice.index(value) if value in choice else rng.randrange(len(choice))
        near = [i for i in (place - 1, place + 1) if 0 <= i < len(choice)]
        return choice[rng.choice(near)] if near else value
    if choice.log:
        width = (math.log(choice.high) - math.log(choice.low)) * 0.15
        return _tidy(math.exp(math.log(value) + rng.gauss(0, width)), choice)
    return _tidy(value + rng.gauss(0, (choice.high - choice.low) * 0.15), choice)


def _name(params: Any) -> str:
    return json.dumps(dict(params), sort_keys=True)


class MedianStop:
    """Ends a trial that does worse than the middle of the others at the same step."""

    least = 4

    def stop(self, trials: Sequence[Trial]) -> list[int]:
        """Compare each running trial's best value so far with what others had by then."""
        found = []
        for index, trial in enumerate(trials):
            if trial.status != "running" or not trial.curve:
                continue
            step, best = trial.curve[-1][0], max(value for _, value in trial.curve)
            others = [
                max(value for at, value in other.curve if at <= step)
                for place, other in enumerate(trials)
                if place != index and other.curve and other.curve[-1][0] >= step
                if other.curve[0][0] <= step
            ]
            if len(others) >= self.least and best < median(others):
                found.append(index)
        return found


class RandomSearch(MedianStop):
    """Tries settings at random. Hard to beat with few trials, and never fooled by noise."""

    def propose(
        self, space: Space, trials: Sequence[Trial], count: int, seed: int
    ) -> list[dict[str, Any]]:
        """Draw settings that were not tried yet."""
        return self._fresh(
            trials, count, seed, lambda rng: {k: draw(v, rng) for k, v in space.items()}
        )

    @staticmethod
    def _fresh(trials: Sequence[Trial], count: int, seed: int, make: Any) -> list[dict[str, Any]]:
        known, found = {_name(trial.params) for trial in trials}, []
        rng = random.Random(f"{seed}/{len(trials)}")
        for _ in range(_TRIES * count):
            if len(found) == count:
                break
            params = make(rng)
            if _name(params) not in known:
                known.add(_name(params))
                found.append(params)
        return found


class GridSearch(MedianStop):
    """Tries every combination in order."""

    def propose(
        self, space: Space, trials: Sequence[Trial], count: int, seed: int
    ) -> list[dict[str, Any]]:
        """Return the next combinations.

        Raises:
            ValueError: If the space has a range, which holds endlessly many values.
        """
        del seed
        choices = []
        for name, choice in space.items():
            if isinstance(choice, Range):
                raise ValueError(f"a grid needs a list of values for {name!r}, not a range")
            choices.append(choice)
        known = {_name(trial.params) for trial in trials}
        every = (dict(zip(space, values, strict=True)) for values in itertools.product(*choices))
        return list(itertools.islice((p for p in every if _name(p) not in known), count))


class Evolve(RandomSearch):
    """Mixes and nudges the best settings so far, after a first round at random."""

    first = 8
    parents = 4

    def propose(
        self, space: Space, trials: Sequence[Trial], count: int, seed: int
    ) -> list[dict[str, Any]]:
        """Breed new settings from the best ones."""
        scored = [trial for trial in trials if trial.value is not None]
        if len(trials) < self.first or len(scored) < 2:
            return super().propose(space, trials, count, seed)
        best = sorted(scored, key=lambda t: (-(t.value or 0), _name(t.params)))[: self.parents]

        def child(rng: random.Random) -> dict[str, Any]:
            one, two = rng.choice(best).params, rng.choice(best).params
            made = {name: rng.choice((one, two))[name] for name in space}
            changed = rng.sample(list(space), max(1, round(len(space) / 3)))
            for name in changed:
                # Now and then a value is drawn afresh, so the search cannot get stuck.
                again = rng.random() < 0.2
                choice = space[name]
                made[name] = draw(choice, rng) if again else nudge(made[name], choice, rng)
            return made

        return self._fresh(trials, count, seed, child)


_METHODS: dict[str, type[SearchPort]] = {
    "random": RandomSearch,
    "grid": GridSearch,
    "evolve": Evolve,
}


def find(name: str) -> SearchPort:
    """Return a search method by its name in the study file.

    Raises:
        ValueError: If there is none.
    """
    if name in _METHODS:
        return _METHODS[name]()
    module, _, attribute = name.partition(":")
    if not attribute:
        known = ", ".join(_METHODS)
        raise ValueError(f"there is no search called {name!r}. Use {known}, or module:Class")
    return getattr(importlib.import_module(module), attribute)()
