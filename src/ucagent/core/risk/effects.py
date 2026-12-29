"""Expected effect of each action on the projected final risk (Section 2.4).

Each candidate carries ``delta`` (expected reduction of the projected final
risk versus proceeding), its ``cost``, the ``projection`` after the action
(with the future factor) and the ``committed_projection`` (without it, for
the per-output risk budget). The formulas are the effect models of the
instructions. A resample expands the step's batch from its current size to
``K'`` samples (the experiment the resample-effect table was fitted on) and
costs only the extra draws; backtracking expands the target step the same way
and redoes the steps after it with fresh draws at their position means (see
``MATH.md``). A batch that already holds ``K'`` samples can be expanded no
further, so neither action is feasible for it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ucagent.core.graph.runtime import ReviewerRates, RunSettings, TierRates
from ucagent.core.graph.state import TrajectoryState
from ucagent.core.records import Action, StepRecord
from ucagent.core.risk.propagation import project
from ucagent.core.tables import Tables


@dataclass(frozen=True)
class Effect:
    """A feasible action and what the model expects from it."""

    action: Action
    target_step: int | None
    delta: float
    cost: float
    projection: float
    committed_projection: float
    note: str = ""

    def net_value(self, tau: float) -> float:
        """``delta - tau * cost``: positive means worth doing at price ``tau``."""
        return self.delta - tau * self.cost


def proceed_effect(step: StepRecord, survival_prev: float) -> Effect:
    """The reference: commit the step as is."""
    return Effect(
        action=Action.PROCEED,
        target_step=None,
        delta=0.0,
        cost=0.0,
        projection=project(survival_prev, step.eps, step.w, step.G),
        committed_projection=project(survival_prev, step.eps, step.w, 1.0),
    )


#: The prior error that enters a reviewer posterior is capped here. The calibration maps top
#: out at exactly 1.0, a level no finite sample supports: with it an acceptance would leave
#: the error at 1 and the survival at 0, and no later step of the chain would be worth a
#: review at any price.
REVIEW_PRIOR_CAP = 0.99


def reviews_done(step: StepRecord) -> int:
    """Reviews the pending step has already had (0 for a step no reviewer has seen)."""
    return int(step.extra.get("reviews", 0.0))


def review_residual(eps: float, rates: ReviewerRates, done: int = 0) -> float:
    """Expected error left by one more review of an answer with error ``eps``.

    A wrong answer is kept with probability ``miss`` and a right one spoiled with probability
    ``spoil``: ``eps * miss + (1 - eps) * spoil``. ``done`` is the number of reviews the step
    has had (``ReviewerRates.miss_at``).
    """
    return eps * rates.miss_at(done) + (1.0 - eps) * rates.spoil


def review_posterior(eps: float, rates: ReviewerRates, accepted: bool, done: int = 0) -> float:
    """Error of the answer a reviewer leaves, given what the reviewer did with it.

    With prior error ``e`` (capped at ``REVIEW_PRIOR_CAP``), miss rate ``m`` and spoil rate
    ``s``: an accepted answer is wrong with probability ``e m / (e m + (1 - e)(1 - s))``, a
    changed one with probability ``(1 - e) s / (e (1 - m) + (1 - e) s)``. An outcome the
    rates rule out (a zero denominator) leaves no error, so a reviewer believed perfect
    gives 0, which is what ``p_h = 0`` commits.
    """
    e = min(max(eps, 0.0), REVIEW_PRIOR_CAP)
    m, s = rates.miss_at(done), rates.spoil
    if accepted:
        wrong, right = e * m, (1.0 - e) * (1.0 - s)
    else:
        wrong, right = (1.0 - e) * s, e * (1.0 - m)
    total = wrong + right
    return wrong / total if total > 0.0 else 0.0


def ask_effect(
    step: StepRecord, survival_prev: float, settings: RunSettings, fix: float | None = None
) -> Effect:
    """Human check sets ``eps_i -> p_h``: ``delta = S G w (eps - p_h)``.

    With a fix factor ``F`` (``risk.fix_factor``) the value of the correction is
    ``S F (eps - p_h)``: ``F`` replaces ``w G``, since the steps after a wrong one fail more often
    than the average ``G`` says.

    With a model of a fallible reviewer (``risk.reviewer``) the error left is not ``p_h`` but
    ``review_residual``: ``eps m + (1 - eps) s``, for the next review of this step.
    """
    belief = settings.reviewer_belief
    left = settings.p_h if belief is None else review_residual(step.eps, belief, reviews_done(step))
    base = project(survival_prev, step.eps, step.w, step.G)
    if fix is None:
        after = project(survival_prev, left, step.w, step.G)
        delta = base - after
    else:
        delta = survival_prev * fix * (step.eps - left)
        after = min(1.0, max(0.0, base - delta))
    return Effect(
        action=Action.ASK_HUMAN,
        target_step=None,
        delta=delta,
        cost=settings.costs.ask_human,
        projection=after,
        committed_projection=project(survival_prev, left, step.w, 1.0),
    )


def resample_effect(
    step: StepRecord, state: TrajectoryState, settings: RunSettings, tables: Tables
) -> Effect | None:
    """Expand the batch to ``K'``: ``eps_i -> ehat_r(u_i, K')``; None when infeasible or unknown."""
    if state["resample_count"] >= settings.max_resamples:
        return None
    if step.n_samples >= settings.K_prime:
        return None  # nothing left to expand: the table describes one expansion
    ehat = tables.ehat_r(step.u, settings.K_prime)
    if ehat is None:
        return None
    survival_prev = state["survival"]
    base = project(survival_prev, step.eps, step.w, step.G)
    fix = tables.fix(state["n_steps"], step.step)
    if fix is None:
        after = project(survival_prev, ehat, step.w, step.G)
        delta = base - after
    else:  # the fix factor replaces w G, as for a check (ask_effect)
        delta = survival_prev * fix * (step.eps - ehat)
        after = min(1.0, max(0.0, base - delta))
    extra_calls = max(settings.K_prime - step.n_samples, 0)
    return Effect(
        action=Action.RESAMPLE,
        target_step=None,
        delta=delta,
        cost=settings.costs.resample + extra_calls * settings.costs.llm_call,
        projection=after,
        committed_projection=project(survival_prev, ehat, step.w, 1.0),
        note=f"ehat_r={ehat:.3f}",
    )


def backtrack_effect(
    step: StepRecord, state: TrajectoryState, settings: RunSettings, tables: Tables
) -> Effect | None:
    """Backtrack to the riskiest committed step if it holds a large enough share of the risk.

    New survival: ``S_{j-1} (1 - w_j ehat_r(u_j, K')) prod_{l=j+1..i} (1 - w_l ebar_l)``.
    The target's batch is expanded to ``K'`` (so a target that already holds
    ``K'`` samples makes the action infeasible; no other step is substituted)
    and the later steps are redone with ``K`` fresh samples each.
    """
    history = state["history"]
    if not history or state["backtrack_count"] >= settings.max_backtracks:
        return None
    n = state["n_steps"]
    contributions = [(h.w * h.eps, idx) for idx, h in enumerate(history)]
    top, idx = max(contributions)
    risk_prev = 1.0 - state["survival"]
    if risk_prev <= 0.0 or top / risk_prev < settings.backtrack_min_share:
        return None
    target = history[idx]
    if target.n_samples >= settings.K_prime:
        return None
    j = target.step
    ehat = tables.ehat_r(target.u, settings.K_prime)
    if ehat is None:
        return None
    survival_new = 1.0
    for h in history[:idx]:
        survival_new *= 1.0 - h.w * h.eps
    survival_new *= 1.0 - target.w * ehat
    for later in range(j + 1, step.step + 1):
        ebar = tables.ebar(n, later)
        if ebar is None:
            return None
        survival_new *= 1.0 - tables.w(n, later) * ebar
    base = project(state["survival"], step.eps, step.w, step.G)
    after = float(min(1.0, max(0.0, 1.0 - survival_new * step.G)))
    steps_after = step.step - j
    extra_calls = max(settings.K_prime - target.n_samples, 0)
    cost = (
        settings.costs.backtrack
        + extra_calls * settings.costs.llm_call
        + steps_after * settings.K * settings.costs.llm_call
    )
    return Effect(
        action=Action.BACKTRACK,
        target_step=j,
        delta=base - after,
        cost=cost,
        projection=after,
        committed_projection=float(min(1.0, max(0.0, 1.0 - survival_new))),
        note=f"j={j} share={top / risk_prev:.2f}",
    )


def escalate_effect(step: StepRecord, survival_prev: float, settings: RunSettings) -> Effect:
    """Full human take-over: final risk ``-> p_e``."""
    base = project(survival_prev, step.eps, step.w, step.G)
    return Effect(
        action=Action.ESCALATE,
        target_step=None,
        delta=base - settings.p_e,
        cost=settings.costs.escalate,
        projection=settings.p_e,
        committed_projection=settings.p_e,
    )


def candidate_effects(
    step: StepRecord, state: TrajectoryState, settings: RunSettings, tables: Tables
) -> list[Effect]:
    """Every feasible action for the current step, ``proceed`` first."""
    survival_prev = state["survival"]
    out = [proceed_effect(step, survival_prev)]
    resample = resample_effect(step, state, settings, tables)
    if resample is not None:
        out.append(resample)
    backtrack = backtrack_effect(step, state, settings, tables)
    if backtrack is not None:
        out.append(backtrack)
    out.append(ask_effect(step, survival_prev, settings, tables.fix(state["n_steps"], step.step)))
    out.append(escalate_effect(step, survival_prev, settings))
    return out


# --- the larger model (a middle tier between the agent's model and the expert) -------------


@dataclass(frozen=True)
class TierOutcome:
    """What the larger model's answer would show at a step whose committed answer errs with ``p``.

    ``p_same`` is the probability that it gives the agent's answer again (by the task's judge);
    ``eps_same`` is the local error of that shared answer. When the two differ, ``eps_tier`` is
    the error of the larger model's answer and ``eps_agent`` that of the agent's. Bayes' rule on
    the group's rates (``TierRates``), which are assumed not to depend on ``p`` within a group.
    """

    p_same: float
    eps_same: float
    eps_tier: float
    eps_agent: float


def tier_outcome(p: float, rates: TierRates) -> TierOutcome:
    """The two possible answers of the larger model, their probabilities and posterior errors."""
    p = min(1.0, max(0.0, p))
    same = min(1.0, max(0.0, p * rates.same_wrong + (1.0 - p) * rates.same_right))
    differs = 1.0 - same
    eps_same = _unit(p * rates.same_wrong / same) if same > 0.0 else 0.0
    if differs > 0.0:
        eps_tier = _unit((p * rates.other_wrong + (1.0 - p) * rates.breaks) / differs)
        eps_agent = _unit(p * (rates.fix + rates.other_wrong) / differs)
    else:  # it never differs: the values are never used
        eps_tier = eps_agent = 0.0
    return TierOutcome(p_same=same, eps_same=eps_same, eps_tier=eps_tier, eps_agent=eps_agent)


def _unit(x: float) -> float:
    """A probability, kept in [0, 1] against rounding in rates that sum to one only nearly."""
    return min(1.0, max(0.0, x))


@dataclass(frozen=True)
class TierPlan:
    """The value of asking the larger model first, with the expert check that may follow.

    ``delta`` is the expected reduction of the projected final risk and ``cost`` the expected
    price (the call, plus the expert's price times the probability that the expert is asked
    after the answer); ``value = delta - tau * cost``. After a differing answer the answer with
    the lower posterior error is committed (``eps_differs``). The expert follows an answer when
    the check's own net value is positive, the rule the controller applies at the next decision.
    """

    value: float
    delta: float
    cost: float
    outcome: TierOutcome
    eps_differs: float
    expert_after_same: bool
    expert_after_differs: bool


def tier_plan_value(
    p: float,
    multiplier: float,
    rates: TierRates,
    tau: float,
    *,
    price_model: float,
    price_expert: float,
    p_h: float,
) -> TierPlan:
    """Two-stage value of the larger model at a step with local error ``p``.

    ``multiplier`` is ``S G w``, which turns a change of the step's local error into a change
    of the projected final risk (``propagation.project`` is linear in it). The expert after an
    answer with posterior error ``e`` removes ``multiplier * (e - p_h)`` at ``price_expert`` and
    is asked iff that is worth more than ``tau * price_expert``.
    """
    out = tier_outcome(p, rates)
    eps_differs = min(out.eps_tier, out.eps_agent)

    def follow(eps: float) -> tuple[float, float, bool]:
        if multiplier * (eps - p_h) - tau * price_expert > 1e-12:
            return p_h, price_expert, True
        return eps, 0.0, False

    e_same, c_same, x_same = follow(out.eps_same)
    e_diff, c_diff, x_diff = follow(eps_differs)
    residual = out.p_same * e_same + (1.0 - out.p_same) * e_diff
    delta = multiplier * (min(1.0, max(0.0, p)) - residual)
    cost = price_model + out.p_same * c_same + (1.0 - out.p_same) * c_diff
    return TierPlan(
        value=delta - tau * cost,
        delta=delta,
        cost=cost,
        outcome=out,
        eps_differs=eps_differs,
        expert_after_same=x_same,
        expert_after_differs=x_diff,
    )
