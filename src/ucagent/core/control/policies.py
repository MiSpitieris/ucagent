"""The controllers and baselines of Sections 2.5 and 2.6 of the instructions.

Every policy has one knob. For every policy here the smallest knob value is
the most conservative setting (most interventions), which is the order
Learn-then-Test walks the grid in: ``calibrate_knob`` sorts the knobs ascending
and does not consult a policy. ``KNOB_ASCENDING_IS_CONSERVATIVE`` records the
convention and nothing reads it, so a policy registered from a plugin has to
follow it; a knob that runs the other way would still give a valid selection,
but not the least conservative one.

Every decision carries a ``reason`` string with the numbers that drove it.
"""

from __future__ import annotations

import random
import re

from ucagent.core.control.base import Decision, register_policy
from ucagent.core.control.spending import make_spending
from ucagent.core.graph.runtime import RunSettings
from ucagent.core.graph.state import TrajectoryState
from ucagent.core.records import Action, StepRecord
from ucagent.core.risk.effects import (
    Effect,
    ask_effect,
    candidate_effects,
    reviews_done,
    tier_plan_value,
)
from ucagent.core.risk.propagation import project
from ucagent.core.tables import Tables
from ucagent.core.utils import stable_hash

KNOB_ASCENDING_IS_CONSERVATIVE = True
DEFAULT_KNOB = {
    "final_gate": 0.2,
    "final_u": 0.5,
    "per_step_u": 0.5,
    "per_step_eps": 0.1,
    "marginal": 0.1,
    "budgeted": 1.0,
    "knowno": 0.1,
    "random_ask": 0.5,
    "abstain_ask": 0.0,
    "marginal_tier": 0.1,
    "cascade_verify": 0.1,
    "cascade_band2": 0.1,
    "cascade_band4": 0.1,
    "gate_tier": 0.1,
    "marginal_review1": 0.1,
    "marginal_review": 0.1,
    "gate_review": 0.1,
    "review_band1": 0.1,
    "review_band2": 0.1,
    "review_band4": 0.1,
}

#: An explicit inability to answer: the diagnostic pattern of the external review of the
#: 2WikiMultiHopQA results (2026-11-09), frozen verbatim. It was found after those runs, so
#: results of the ``abstain_ask`` baseline on them are development, not evidence.
ABSTAIN_PATTERN = re.compile(
    r"unknown|not (?:specified|provided|stated)|unable to determine"
    r"|cannot (?:determine|be determined)|not (?:mentioned|given)",
    re.IGNORECASE,
)


def _knob(settings: RunSettings, name: str) -> float:
    return settings.knob if settings.knob is not None else DEFAULT_KNOB[name]


def _fmt(values: dict[str, float]) -> str:
    return " ".join(f"{k}={v:.3f}" for k, v in values.items())


class FinalGate:
    """Score and route: at the last step, escalate iff ``R_n > tau``."""

    name = "final_gate"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.settings, self.tables = settings, tables
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Escalate at the last step when the committed risk exceeds the knob."""
        risk_n = project(state["survival"], step.eps, step.w, 1.0)
        numbers = {"R_n": risk_n, "tau": self.tau, "S_prev": state["survival"], "eps": step.eps}
        if step.step == state["n_steps"] and risk_n > self.tau:
            return Decision(
                action=Action.ESCALATE,
                reason=f"final_gate: escalate, {_fmt(numbers)}",
                numbers=numbers,
            )
        return Decision(
            action=Action.PROCEED, reason=f"final_gate: proceed, {_fmt(numbers)}", numbers=numbers
        )


class FinalU:
    """At the last step, escalate iff ``u_n > tau``."""

    name = "final_u"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Escalate at the last step when raw uncertainty exceeds the knob."""
        numbers = {"u": step.u, "tau": self.tau}
        if step.step == state["n_steps"] and step.u > self.tau:
            return Decision(
                action=Action.ESCALATE,
                reason=f"final_u: escalate, {_fmt(numbers)}",
                numbers=numbers,
            )
        return Decision(
            action=Action.PROCEED, reason=f"final_u: proceed, {_fmt(numbers)}", numbers=numbers
        )


class PerStepU:
    """Ask a human whenever ``u_i > tau``."""

    name = "per_step_u"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Gate on raw uncertainty."""
        numbers = {"u": step.u, "tau": self.tau}
        if step.u > self.tau:
            return Decision(
                action=Action.ASK_HUMAN, reason=f"per_step_u: ask, {_fmt(numbers)}", numbers=numbers
            )
        return Decision(
            action=Action.PROCEED, reason=f"per_step_u: proceed, {_fmt(numbers)}", numbers=numbers
        )


class PerStepEps:
    """Ask a human whenever ``w_i * eps_i > tau`` (the strong fixed gate)."""

    name = "per_step_eps"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Gate on calibrated, influence-weighted local error."""
        stat = step.w * step.eps
        numbers = {"w_eps": stat, "w": step.w, "eps": step.eps, "tau": self.tau}
        if stat > self.tau:
            return Decision(
                action=Action.ASK_HUMAN,
                reason=f"per_step_eps: ask, {_fmt(numbers)}",
                numbers=numbers,
            )
        return Decision(
            action=Action.PROCEED, reason=f"per_step_eps: proceed, {_fmt(numbers)}", numbers=numbers
        )


class Marginal:
    """Value-of-intervention controller: ``argmax_a (Delta_a - tau * c_a)``, proceed on ties."""

    name = "marginal"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.settings, self.tables = settings, tables
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Pick the action with the largest net value; proceed unless it is positive."""
        effects = candidate_effects(step, state, self.settings, self.tables)
        best: Effect = effects[0]
        best_value = 0.0
        for eff in effects[1:]:
            value = eff.net_value(self.tau)
            if value > best_value + 1e-12:
                best, best_value = eff, value
        numbers = {
            "S_prev": state["survival"],
            "G": step.G,
            "w": step.w,
            "eps": step.eps,
            "proj": effects[0].projection,
            "tau": self.tau,
        }
        fix = self.tables.fix(state["n_steps"], step.step)
        if fix is not None:  # recorded only when a fix factor replaces w G (risk.fix_factor)
            numbers["F"] = fix
        for eff in effects[1:]:
            numbers[f"delta_{eff.action.value}"] = eff.delta
            numbers[f"net_{eff.action.value}"] = eff.net_value(self.tau)
        if best.action == Action.PROCEED:
            return Decision(
                action=Action.PROCEED,
                reason=f"marginal: proceed (no positive net value), {_fmt(numbers)}",
                numbers=numbers,
            )
        return Decision(
            action=best.action,
            target_step=best.target_step,
            reason=(
                f"marginal: {best.action.value}{' ' + best.note if best.note else ''}, "
                f"delta={best.delta:.3f} > tau*c={self.tau * best.cost:.3f}, {_fmt(numbers)}"
            ),
            numbers=numbers,
        )


class Budgeted:
    """Spending-function controller for the model-based per-output risk budget (objective B)."""

    name = "budgeted"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.settings, self.tables = settings, tables
        self.lam = _knob(settings, self.name)
        self.g = make_spending(settings.spending)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Proceed within budget; else the cheapest action that restores it; else escalate."""
        n, i = state["n_steps"], step.step
        w_vec = [self.tables.w(n, k) for k in range(1, n + 1)]
        allowed = self.lam * self.settings.alpha * self.g(i, n, w_vec)
        effects = candidate_effects(step, state, self.settings, self.tables)
        proj = effects[0].committed_projection
        numbers = {
            "proj": proj,
            "allowed": allowed,
            "lambda": self.lam,
            "g": self.g(i, n, w_vec),
            "S_prev": state["survival"],
            "eps": step.eps,
        }
        if proj <= allowed + 1e-12:
            return Decision(
                action=Action.PROCEED,
                reason=f"budgeted: proceed within budget, {_fmt(numbers)}",
                numbers=numbers,
            )
        qualifying = [e for e in effects[1:] if e.committed_projection <= allowed + 1e-12]
        if not qualifying:
            return Decision(
                action=Action.ESCALATE,
                reason=f"budgeted: escalate (no action restores budget), {_fmt(numbers)}",
                numbers=numbers,
            )
        best = min(qualifying, key=lambda e: (e.cost, -e.delta))
        return Decision(
            action=best.action,
            target_step=best.target_step,
            reason=(
                f"budgeted: {best.action.value} (cheapest within budget, "
                f"post={best.committed_projection:.3f}), {_fmt(numbers)}"
            ),
            numbers=numbers,
        )


class KnowNo:
    """KnowNo-style per-step conformal gate (Ren et al., 2023), on answer clusters.

    Candidates are the clusters with proportions ``p_j``; the nonconformity of
    a candidate is ``1 - p_j``. The train split provides the scores of the
    locally correct cluster, and ``qhat`` is their ``ceil((m+1)(1-eps))``-th
    smallest (``Tables.qhat``). The prediction set is the top cluster plus every
    cluster with ``1 - p_j <= qhat``; the step proceeds iff the set is a
    singleton, else a human is asked. The knob is the miscoverage ``eps``:
    smaller means larger sets and more asks. Without fitted scores the gate
    asks when ``1 - p_max > eps`` and flags the decision as uncalibrated.
    """

    name = "knowno"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.tables = tables
        self.eps = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Ask iff the conformal prediction set over the clusters is not a singleton."""
        shares = sorted((c.proportion for c in step.clusters), reverse=True) or [1.0]
        p_max = shares[0]
        qhat = self.tables.qhat(step.n_samples, self.eps)
        if qhat is None:
            set_size = 1 + sum(1 for p in shares[1:] if 1.0 - p <= 1.0 - self.eps)
            ask = 1.0 - p_max > self.eps or set_size > 1
            numbers = {"p_max": p_max, "eps": self.eps, "set_size": float(set_size)}
            numbers["uncalibrated"] = 1.0
        else:
            set_size = 1 + sum(1 for p in shares[1:] if 1.0 - p <= qhat)
            ask = set_size > 1
            numbers = {
                "qhat": qhat,
                "p_max": p_max,
                "eps": self.eps,
                "set_size": float(set_size),
                "m": float(len(self.tables.conformal_scores.get(step.n_samples, []))),
            }
        if ask:
            return Decision(
                action=Action.ASK_HUMAN, reason=f"knowno: ask, {_fmt(numbers)}", numbers=numbers
            )
        return Decision(
            action=Action.PROCEED, reason=f"knowno: proceed, {_fmt(numbers)}", numbers=numbers
        )


class RandomAsk:
    """Mixing baseline: ask a human at a step with probability ``1 - q``, independent of any signal.

    The knob ``q`` is the probability of proceeding. The draw is a deterministic
    function of the seed, instance, step and attempt, so the steps asked at
    ``q`` are asked at every smaller ``q`` (nested), which keeps the ascending
    knob less conservative as Learn-then-Test requires. Its expected cost is
    linear in ``q``; its error is not, because a chain is right only when every
    unchecked step is. Its measured curve of error against cost is the
    reference a selective controller has to beat. (The straight line between
    never asking and always asking belongs to another construction: choosing
    at random, per question, between checking no step and checking every step.)
    """

    name = "random_ask"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.settings = settings
        self.q = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Ask iff the step's uniform draw is at least ``q``."""
        draw = random.Random(
            stable_hash(
                self.settings.seed, "random_ask", state["instance_id"], step.step, step.attempt
            )
        ).random()
        numbers = {"q": self.q, "draw": draw}
        if draw >= self.q:
            return Decision(
                action=Action.ASK_HUMAN, reason=f"random_ask: ask, {_fmt(numbers)}", numbers=numbers
            )
        return Decision(
            action=Action.PROCEED, reason=f"random_ask: proceed, {_fmt(numbers)}", numbers=numbers
        )


class AbstainAsk:
    """Baseline: ask a human at a step whose committed answer is an explicit abstention.

    "Unknown", "not specified in the passages" and the like match
    :data:`ABSTAIN_PATTERN`. The rule has no knob (a one-point grid): it measures what
    a controller gains beyond reacting to the model's own statement that it cannot answer.
    """

    name = "abstain_ask"

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.settings = settings

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Ask iff the committed answer states that it cannot answer."""
        abstained = bool(ABSTAIN_PATTERN.search(step.answer or ""))
        numbers = {"abstained": float(abstained)}
        if abstained:
            return Decision(
                action=Action.ASK_HUMAN,
                reason=f"abstain_ask: ask, {_fmt(numbers)}",
                numbers=numbers,
            )
        return Decision(
            action=Action.PROCEED, reason=f"abstain_ask: proceed, {_fmt(numbers)}", numbers=numbers
        )


class MarginalTier:
    """The value-of-intervention controller with a larger model between the agent and the expert.

    Three options at a step: proceed, ask the expert (a local check), or ask the larger model
    first, valued with the expert check that may follow its answer (``tier_plan_value``). The
    multiplier is ``S G w``, as for the paper's controller. Resample, backtrack and handover
    are not among its options, so it chooses among exactly the options the cascades have.
    After the larger model has answered (a pending record from ``"model"``), the choice is
    proceed or the expert at the posterior error. Ties go to proceed, then the expert.

    Two limits, stated after the review of 2026-12-02: the multiplier is ``S G w`` even where
    ``risk.fix_factor`` is set (``Marginal`` uses ``S F`` there); and with ``p_h > 0`` the
    simulated expert's error draw is seeded by the decision round, so an expert asked after
    the larger model draws differently from one asked at once (the runs use ``p_h = 0``).
    """

    name = "marginal_tier"
    tier_commit = "lower_error"  # after a differing answer, the answer with the lower error

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        if settings.tier_effects is None or settings.costs.ask_model is None:
            raise ValueError("marginal_tier needs risk.tier_effects and control.costs.ask_model")
        self.settings, self.tables = settings, tables
        self.effects = settings.tier_effects
        self.price_model = settings.costs.ask_model
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """The option with the largest net value; proceed unless one is positive."""
        s = self.settings
        multiplier = state["survival"] * step.G * step.w
        value_expert = multiplier * (step.eps - s.p_h) - self.tau * s.costs.ask_human
        numbers = {
            "S_prev": state["survival"],
            "G": step.G,
            "w": step.w,
            "eps": step.eps,
            "tau": self.tau,
            "n_clusters": float(len(step.clusters)),
            "net_ask_human": value_expert,
        }
        best, best_value = Action.PROCEED, 0.0
        if value_expert > best_value + 1e-12:
            best, best_value = Action.ASK_HUMAN, value_expert
        if step.source != "model":
            plan = tier_plan_value(
                step.eps,
                multiplier,
                self.effects.rates(len(step.clusters)),
                self.tau,
                price_model=self.price_model,
                price_expert=s.costs.ask_human,
                p_h=s.p_h,
            )
            numbers.update(
                {
                    "net_ask_model": plan.value,
                    "delta_ask_model": plan.delta,
                    "cost_ask_model": plan.cost,
                    "p_same": plan.outcome.p_same,
                    "eps_same": plan.outcome.eps_same,
                    "eps_differs": plan.eps_differs,
                    "expert_after_same": float(plan.expert_after_same),
                    "expert_after_differs": float(plan.expert_after_differs),
                }
            )
            if plan.value > best_value + 1e-12:
                best, best_value = Action.ASK_MODEL, plan.value
        stage = "after the larger model" if step.source == "model" else "agent's answer"
        return Decision(
            action=best,
            reason=f"marginal_tier ({stage}): {best.value}, {_fmt(numbers)}",
            numbers=numbers,
        )


class Cascade:
    """A threshold cascade with the larger model between the agent and the expert.

    On the agent's answer: the expert directly if ``w eps > direct_ratio * tau`` (when a
    direct band is set), else the larger model if ``w eps > tau``, else proceed. After the
    larger model's answer: the expert if ``verify`` and the two answers differ, else proceed
    (committing the larger model's answer where it differs). Prices and the larger model's
    rates are not read.
    """

    name = "cascade"
    tier_commit = "tier"
    verify = True
    direct_ratio: float | None = None

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Threshold the calibrated error; after the larger model, check a disagreement."""
        stat = step.w * step.eps
        numbers = {"w_eps": stat, "w": step.w, "eps": step.eps, "tau": self.tau}
        if step.source == "model":
            same = step.extra.get("tier_same", 1.0) >= 0.5
            numbers["tier_same"] = float(same)
            action = Action.ASK_HUMAN if self.verify and not same else Action.PROCEED
            stage = "after the larger model"
        elif self.direct_ratio is not None and stat > self.direct_ratio * self.tau:
            action, stage = Action.ASK_HUMAN, "above the direct band"
        elif stat > self.tau:
            action, stage = Action.ASK_MODEL, "above the threshold"
        else:
            action, stage = Action.PROCEED, "below the threshold"
        return Decision(
            action=action,
            reason=f"{self.name} ({stage}): {action.value}, {_fmt(numbers)}",
            numbers=numbers,
        )


class CascadeVerify(Cascade):
    """The larger model above the threshold, the expert when its answer differs."""

    name = "cascade_verify"


class CascadeBand2(Cascade):
    """As ``cascade_verify``, with the expert directly above twice the threshold."""

    name = "cascade_band2"
    direct_ratio = 2.0


class CascadeBand4(Cascade):
    """As ``cascade_band2`` with a wider band: the expert directly above four times the threshold.

    Added for the price sweep of 2026-12-02 as a second simple rule: a band tuned for a
    cheaper larger model than ``cascade_band2``'s.
    """

    name = "cascade_band4"
    direct_ratio = 4.0


class GateTier(Cascade):
    """The larger model above the threshold, never the expert (a reference)."""

    name = "gate_tier"
    verify = False


class MarginalReview1:
    """The value-of-intervention controller with the expert's review as its only action.

    Two options at a step: proceed, or ask for a review, where its value
    ``S G w (eps - left) - tau c`` is positive (``ask_effect``; ``left`` is ``p_h``, or the
    error a fallible reviewer is believed to leave, ``risk.reviewer``). Resample, backtrack
    and handover are not among its options: with a fallible reviewer they would visit states
    no recorded run holds, and at ``tau = 0`` the paper's ``marginal`` hands every question
    over, whatever a handover costs. One review per step.
    """

    name = "marginal_review1"
    max_reviews = 1

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.settings, self.tables = settings, tables
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Review while it has a positive net value and the cap allows; else proceed."""
        fix = self.tables.fix(state["n_steps"], step.step)
        effect = ask_effect(step, state["survival"], self.settings, fix)
        value = effect.net_value(self.tau)
        done = reviews_done(step)
        numbers = {
            "S_prev": state["survival"],
            "G": step.G,
            "w": step.w,
            "eps": step.eps,
            "tau": self.tau,
            "delta_ask_human": effect.delta,
            "net_ask_human": value,
            "reviews": float(done),
        }
        ask = done < self.max_reviews and value > 1e-12
        action = Action.ASK_HUMAN if ask else Action.PROCEED
        stage = f"after {done} review(s)" if done else "agent's answer"
        return Decision(
            action=action,
            reason=f"{self.name} ({stage}): {action.value}, {_fmt(numbers)}",
            numbers=numbers,
        )


class MarginalReview(MarginalReview1):
    """``marginal_review1`` allowed a second review of a step.

    After a review the step is decided again at the error the reviewer's verdict leaves
    (``review_posterior``, written by ``ask_human``), by the same rule. With reviewers that
    never spoil a right answer the rule is the best two-review plan: the error after an
    acceptance is below the prior, so a first review is never worth asking only for the
    second it opens. Without ``risk.reviewer`` a reviewed step carries the error ``p_h`` and
    no second review has a positive value at ``p_h = 0``.
    """

    name = "marginal_review"
    max_reviews = 2


class GateReview:
    """The gate applied again to a reviewed step: a review whenever ``w * eps > tau``.

    ``eps`` is the step's current error: the calibrated one for the agent's answer, the
    posterior of the reviewer's verdict after a review. It is the controller of
    ``marginal_review`` without the chain's terms ``S`` and ``G``, and tells whether those
    add anything to the reviewer model. At most two reviews per step.
    """

    name = "gate_review"
    max_reviews = 2

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Threshold the step's current error, before and after a review."""
        done = reviews_done(step)
        stat = step.w * step.eps
        numbers = {
            "w_eps": stat,
            "w": step.w,
            "eps": step.eps,
            "tau": self.tau,
            "reviews": float(done),
        }
        ask = done < self.max_reviews and stat > self.tau
        action = Action.ASK_HUMAN if ask else Action.PROCEED
        return Decision(
            action=action,
            reason=f"{self.name}: {action.value}, {_fmt(numbers)}",
            numbers=numbers,
        )


class ReviewBand:
    """A hand-built two-review rule: thresholds on the agent's calibrated error only.

    A first review if ``w * eps > tau``. A second one if the first reviewer accepted the
    answer and ``w * eps > ratio * tau``, with ``eps`` the error before any review. No model
    of the reviewer is read; the reviewer's verdict is.
    """

    name = "review_band"
    max_reviews = 2
    ratio = 1.0

    def __init__(self, settings: RunSettings, tables: Tables) -> None:
        self.tau = _knob(settings, self.name)

    def decide(self, state: TrajectoryState, step: StepRecord) -> Decision:
        """Review above the threshold; again above the band, after an acceptance."""
        done = reviews_done(step)
        stat = step.w * step.extra.get("eps_before_review", step.eps)
        accepted = step.extra.get("review_accepted", 0.0) >= 0.5
        numbers = {
            "w_eps": stat,
            "w": step.w,
            "tau": self.tau,
            "ratio": self.ratio,
            "reviews": float(done),
            "accepted": float(accepted),
        }
        if done == 0:
            ask = stat > self.tau
        else:
            ask = done < self.max_reviews and accepted and stat > self.ratio * self.tau
        action = Action.ASK_HUMAN if ask else Action.PROCEED
        return Decision(
            action=action,
            reason=f"{self.name}: {action.value}, {_fmt(numbers)}",
            numbers=numbers,
        )


class ReviewBand1(ReviewBand):
    """Every reviewed step whose answer was accepted is reviewed again."""

    name = "review_band1"
    ratio = 1.0


class ReviewBand2(ReviewBand):
    """A second review, after an acceptance, above twice the threshold."""

    name = "review_band2"
    ratio = 2.0


class ReviewBand4(ReviewBand):
    """A second review, after an acceptance, above four times the threshold."""

    name = "review_band4"
    ratio = 4.0


for _cls in (
    FinalGate,
    FinalU,
    PerStepU,
    PerStepEps,
    Marginal,
    Budgeted,
    KnowNo,
    RandomAsk,
    AbstainAsk,
    MarginalTier,
    CascadeVerify,
    CascadeBand2,
    CascadeBand4,
    GateTier,
    MarginalReview1,
    MarginalReview,
    GateReview,
    ReviewBand1,
    ReviewBand2,
    ReviewBand4,
):
    register_policy(_cls.name, _cls)
