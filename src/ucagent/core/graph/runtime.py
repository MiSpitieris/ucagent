"""Run-time configuration: everything a run needs that is not baked into the graph.

``RunSettings`` (policy, knob, K, costs, oracle noise, ...) and ``Tables``
travel in ``config["configurable"]``, so one compiled graph serves every run
and a forked checkpoint can be resumed under a different policy.
"""

from __future__ import annotations

from typing import Any, Literal, cast

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field, model_validator

from ucagent.core.graph.state import SCHEMA_VERSION, TrajectoryState
from ucagent.core.protocols import Instance
from ucagent.core.records import Decision
from ucagent.core.tables import Tables

SETTINGS_KEY = "ucagent_settings"
TABLES_KEY = "ucagent_tables"


class CostTable(BaseModel, frozen=True):
    """Costs in one abstract unit (Appendix B defaults); none may be negative.

    ``ask_model`` prices one answer of the larger model (the middle tier). It has no default:
    it is set where a tier model is configured, and left out of dumps when unset, so that the
    default configuration and every stored one read and dump exactly as before.
    """

    llm_call: float = Field(0.01, ge=0.0)
    resample: float = Field(0.0, ge=0.0)
    backtrack: float = Field(0.5, ge=0.0)
    ask_human: float = Field(1.0, ge=0.0)
    escalate: float = Field(10.0, ge=0.0)
    ask_model: float | None = Field(None, ge=0.0, exclude_if=lambda v: v is None)


class TierRates(BaseModel, frozen=True):
    """What the larger model does with the steps of one group, measured on training steps.

    When the agent's committed answer is locally wrong, the larger model answers right
    (``fix``), gives the same wrong answer again (``same_wrong``) or another wrong one
    (``other_wrong``). When it is right, the larger model gives the same answer
    (``same_right``), another right one (``differs_right``) or a wrong one (``breaks``).
    "Same" is the task's equivalence judge. Each triple sums to one.
    """

    fix: float = Field(ge=0.0, le=1.0)
    same_wrong: float = Field(ge=0.0, le=1.0)
    other_wrong: float = Field(ge=0.0, le=1.0)
    same_right: float = Field(ge=0.0, le=1.0)
    differs_right: float = Field(ge=0.0, le=1.0)
    breaks: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _triples_sum_to_one(self) -> TierRates:
        wrong = self.fix + self.same_wrong + self.other_wrong
        right = self.same_right + self.differs_right + self.breaks
        if abs(wrong - 1.0) > 1e-9 or abs(right - 1.0) > 1e-9:
            raise ValueError(f"tier rates must sum to one per triple, got {wrong} and {right}")
        return self


class TierEffects(BaseModel, frozen=True):
    """The larger model's rates for steps whose ``K`` samples agree (one cluster) or not."""

    agree: TierRates
    disagree: TierRates

    def rates(self, n_clusters: int) -> TierRates:
        """The rates of a step whose batch forms ``n_clusters`` clusters."""
        return self.agree if n_clusters <= 1 else self.disagree


class ReviewerRates(BaseModel, frozen=True):
    """A fallible reviewer of single steps, by what it does with the answer it is shown.

    ``miss``: the answer is locally wrong and the reviewer keeps it. ``spoil``: the answer is
    right and the reviewer replaces it with a wrong one. ``repeat_miss``: the miss rate of a
    later review of the same step (unset: ``miss`` again, reviewers that miss independently).
    ``seed``: the reviewer's draw (unset: the run's seed), so that several reviewers can be
    drawn for the same questions.

    The same model serves twice: as ``oracle.reviewer`` it is what the simulated reviewer
    does, as ``risk.reviewer`` it is what a controller believes about the reviewer. Both are
    opt-in and left out of dumps when unset.
    """

    miss: float = Field(0.0, ge=0.0, le=1.0)
    spoil: float = Field(0.0, ge=0.0, le=1.0)
    repeat_miss: float | None = Field(None, ge=0.0, le=1.0, exclude_if=lambda v: v is None)
    seed: int | None = Field(None, exclude_if=lambda v: v is None)

    def miss_at(self, reviews_done: int) -> float:
        """The miss rate of the next review of a step that has had ``reviews_done`` reviews."""
        if reviews_done > 0 and self.repeat_miss is not None:
            return self.repeat_miss
        return self.miss


class RunSettings(BaseModel, frozen=True):
    """Per-run settings read by the nodes and the policies.

    ``K`` samples are drawn per step; a resample (or a backtrack's redo of its
    target) expands the batch to ``K'`` samples, so ``K' >= K`` is required and
    ``K' == K`` means those two actions are never feasible. One expansion per
    batch is all the fitted tables describe, so ``max_resamples`` above 1 is
    inert.
    """

    policy: str = "none"
    knob: float | None = None
    estimator: str = "disagreement"
    equivalence: str = "normalized_exact"
    K: int = Field(5, ge=1)
    K_prime: int = Field(10, ge=1)
    costs: CostTable = Field(default_factory=CostTable)
    max_resamples: int = Field(1, ge=0)
    max_backtracks: int = Field(1, ge=0)
    backtrack_min_share: float = Field(0.5, ge=0.0, le=1.0)
    p_h: float = Field(0.0, ge=0.0, le=1.0)
    p_e: float = Field(0.0, ge=0.0, le=1.0)
    oracle_scope: Literal["local", "global"] = "local"
    propagation: Literal["weighted", "naive"] = "weighted"
    spending: str = "linear"
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    seed: int = 0
    record_samples: bool = True
    # step -> forced answer, applied at decision round 0 (counterfactual replays)
    force_answers: dict[int, str] = Field(default_factory=dict)
    # "step:attempt" -> decision used instead of the policy's (human override, see session.py)
    force_decisions: dict[str, Decision] = Field(default_factory=dict)
    # the larger model's rates (risk.tier_effects); read by the ask_model node and marginal_tier
    tier_effects: TierEffects | None = Field(None, exclude_if=lambda v: v is None)
    # a fallible reviewer of single steps: what the simulated one does (oracle.reviewer) and
    # what the controller believes about it (risk.reviewer); see ReviewerRates
    reviewer: ReviewerRates | None = Field(None, exclude_if=lambda v: v is None)
    reviewer_belief: ReviewerRates | None = Field(None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _k_prime_covers_k(self) -> RunSettings:
        if self.K_prime < self.K:
            raise ValueError(f"K_prime ({self.K_prime}) must be at least K ({self.K})")
        return self

    @model_validator(mode="after")
    def _one_reviewer_model(self) -> RunSettings:
        if self.reviewer is not None and (self.p_h > 0 or self.oracle_scope == "global"):
            raise ValueError(
                "oracle.reviewer replaces p_h and needs the local scope: "
                "set p_h to 0 and scope to local"
            )
        return self


def recursion_limit_for(n_steps: int, settings: RunSettings) -> int:
    """Worst-case superstep count of one uninterrupted invoke, plus a margin.

    One controlled step costs 4 supersteps (prepare, sample fan-out, estimate,
    control), a resample 5 more (resample, prepare, sample, estimate, control)
    and an ask 1 (its interrupt then starts a fresh budget). A backtrack can
    revisit every step once more, with its own resamples and asks, so the
    per-step allowance is multiplied by ``1 + max_backtracks``; the backtrack
    nodes, ``finish`` and ``escalate`` are added on top. Review finding R11:
    the earlier additive bound rejected legal sequences. Where the larger model is priced
    (``costs.ask_model``), a step may also go through ``ask_model`` and a second ``control``:
    2 more per visit, and nothing more otherwise.
    """
    visits = 1 + settings.max_backtracks
    tier = 2 if settings.costs.ask_model is not None else 0
    per_visit = 4 + 5 * settings.max_resamples + 1 + tier
    return visits * n_steps * per_visit + settings.max_backtracks + 2 + 10


def make_config(
    thread_id: str, settings: RunSettings, tables: Tables, n_steps: int
) -> RunnableConfig:
    """Build the invoke config for one trajectory."""
    return {
        "configurable": {"thread_id": thread_id, SETTINGS_KEY: settings, TABLES_KEY: tables},
        "recursion_limit": recursion_limit_for(n_steps, settings),
    }


def with_settings(config: RunnableConfig, **updates: Any) -> RunnableConfig:
    """Copy of ``config`` with some ``RunSettings`` fields replaced (for forks)."""
    conf = dict(config.get("configurable", {}))
    settings = cast(RunSettings, conf[SETTINGS_KEY])
    conf[SETTINGS_KEY] = settings.model_copy(update=updates)
    out: RunnableConfig = {**config, "configurable": conf}
    return out


def get_settings(config: RunnableConfig) -> RunSettings:
    """The ``RunSettings`` of the current invocation."""
    return cast(RunSettings, config["configurable"][SETTINGS_KEY])


def get_tables(config: RunnableConfig) -> Tables:
    """The lookup ``Tables`` of the current invocation."""
    return cast(Tables, config["configurable"][TABLES_KEY])


def init_state(instance: Instance, settings: RunSettings) -> TrajectoryState:
    """Initial state for one trajectory."""
    return {
        "schema_version": SCHEMA_VERSION,
        "instance_id": instance.instance_id,
        "question": instance.question,
        "n_steps": instance.n_steps,
        "i": 1,
        "attempt": 0,
        "draw": 0,
        "k_requested": settings.K,
        "k_next": None,
        "current": "",
        "prompt": [],
        "history": [],
        "samples": {},
        "tier_answers": {},
        "pending": None,
        "survival": 1.0,
        "interventions": [],
        "fixed_cost": 0.0,
        "total_cost": 0.0,
        "llm_calls": 0,
        "resample_count": 0,
        "backtrack_count": 0,
        "backtrack_target": None,
        "final_answer": None,
        "final_correct": None,
        "escalated": False,
        "done": False,
    }
