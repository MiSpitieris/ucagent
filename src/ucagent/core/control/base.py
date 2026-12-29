"""Policy interface and the policy registry (``Decision`` itself lives in ``records``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from ucagent.core.graph.runtime import RunSettings
from ucagent.core.graph.state import TrajectoryState
from ucagent.core.records import Action, Decision, StepRecord
from ucagent.core.tables import Tables

__all__ = [
    "POLICIES",
    "Decision",
    "NonePolicy",
    "Policy",
    "PolicyFactory",
    "make_policy",
    "max_reviews_of",
    "register_policy",
]


class Policy(Protocol):
    """A controller: decides an action for the provisional step record."""

    name: str

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Return the action for ``step`` given the trajectory so far."""
        ...


class NonePolicy:
    """Always proceed."""

    name = "none"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.settings = settings
        self.tables = tables

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Proceed unconditionally."""
        return Decision(action=Action.PROCEED, reason="none: always proceed")


PolicyFactory = Callable[[RunSettings, Tables], Policy]
POLICIES: dict[str, PolicyFactory] = {"none": NonePolicy}


def register_policy(name: str, factory: PolicyFactory) -> None:
    """Register a policy factory under ``name`` (tests and adopters use this too)."""
    POLICIES[name] = factory


def max_reviews_of(policy: str) -> int:
    """Reviews of one step the named policy may ask for: its ``max_reviews``, 1 when unset.

    A policy that may ask for a second review needs a graph with the review route
    (``build_graph(..., review_again=True)``); on any other graph its reviewed steps are
    committed after the first review.
    """
    return int(getattr(POLICIES.get(policy), "max_reviews", 1))


def make_policy(settings: RunSettings, tables: Tables) -> Policy:
    """Instantiate the policy named in ``settings``."""
    try:
        factory = POLICIES[settings.policy]
    except KeyError as exc:
        raise KeyError(f"unknown policy {settings.policy!r}; known: {sorted(POLICIES)}") from exc
    return factory(settings, tables)
