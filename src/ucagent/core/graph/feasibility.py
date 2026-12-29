"""Feasibility of the sampling actions (resample, backtrack), the larger model and a review.

A resample expands the current step's batch from ``K`` to ``K'`` samples and a
backtrack expands its target's batch the same way before redoing the later
steps, so both need a batch that is still below ``K'`` and an unused cap. The
larger model (``ask_model``) needs a price and is asked once per step. The
same rules serve the policies (through the effect models), the interactive
session (allowed actions and overrides) and the ``control`` node, which turns
an infeasible forced or scripted action into ``proceed`` rather than letting
the graph dead-end.

A step that a reviewer has answered and that is decided again (a policy with
``max_reviews`` above 1, on a graph with the review route) can be committed or
reviewed once more, up to the policy's cap. Resampling, backtracking or the
larger model would throw the reviewer's answer away, so they are infeasible there.
"""

from __future__ import annotations

from ucagent.core.graph.runtime import RunSettings
from ucagent.core.graph.state import TrajectoryState, samples_key
from ucagent.core.risk.effects import reviews_done

REVIEWED = "a reviewer has answered this step"


def reviewed(state: TrajectoryState) -> bool:
    """True when the pending step carries a reviewer's answer and is being decided again."""
    pending = state.get("pending")
    return pending is not None and pending.source == "human"


def review_blocked(state: TrajectoryState, max_reviews: int) -> str | None:
    """``None`` when the pending step may be reviewed, else the reason it may not.

    A step no reviewer has seen can always be reviewed. One that is decided again after a
    review can be reviewed until it has had ``max_reviews`` (the policy's cap).
    """
    pending = state.get("pending")
    if pending is None or pending.source != "human":
        return None
    done = reviews_done(pending)
    if done >= max_reviews:
        return f"the step has had {done} of at most {max_reviews} reviews"
    return None


def batch_size(state: TrajectoryState) -> int:
    """Samples drawn so far for the current step's batch."""
    pending = state.get("pending")
    if pending is not None:
        return pending.n_samples
    key = samples_key(state["i"], state.get("draw", 0))
    return len(state.get("samples", {}).get(key, []))


def resample_blocked(state: TrajectoryState, settings: RunSettings) -> str | None:
    """``None`` when a resample is feasible, else the reason it is not."""
    if reviewed(state):
        return REVIEWED
    if state["resample_count"] >= settings.max_resamples:
        return f"max_resamples={settings.max_resamples} reached for this step"
    n = batch_size(state)
    if n >= settings.K_prime:
        return f"the batch already has {n} samples (K'={settings.K_prime}); nothing to expand"
    return None


def backtrack_blocked(
    state: TrajectoryState, settings: RunSettings, target: int | None = None
) -> str | None:
    """``None`` when a backtrack (to ``target``, or to some step) is feasible, else why not."""
    if reviewed(state):
        return REVIEWED
    history = state["history"]
    if not history:
        return "no committed step to go back to"
    if state["backtrack_count"] >= settings.max_backtracks:
        return f"max_backtracks={settings.max_backtracks} reached"
    if target is not None:
        if not 1 <= target <= len(history):
            return f"backtrack target {target!r} is not in 1..{len(history)}"
        record = history[target - 1]
        if record.n_samples >= settings.K_prime:
            return (
                f"step {target} already has {record.n_samples} samples "
                f"(K'={settings.K_prime}); nothing to expand"
            )
        return None
    if all(record.n_samples >= settings.K_prime for record in history):
        return f"every committed step already has K'={settings.K_prime} samples"
    return None


def backtrack_targets(state: TrajectoryState, settings: RunSettings) -> dict[int, str | None]:
    """Each committed step mapped to ``None`` (a feasible target) or the blocking reason."""
    return {
        record.step: backtrack_blocked(state, settings, record.step) for record in state["history"]
    }


def ask_model_blocked(state: TrajectoryState, settings: RunSettings) -> str | None:
    """``None`` when the larger model may be asked at this step, else the reason it may not.

    It needs a price (``costs.ask_model``, set where a tier model is configured), and it answers
    a step's prompt at most once: its answers are kept by samples key (step and draw), so a
    resample, which keeps the draw, cannot lead to a second call; a backtrack's redone later
    steps get fresh draws and prompts. (Until 2026-12-02 only the pending record's source was
    read, so a resample after ``ask_model`` made a second call possible; no recorded run did.)
    """
    if settings.costs.ask_model is None:
        return "no larger model is configured (costs.ask_model is unset)"
    if reviewed(state):
        return REVIEWED
    pending = state.get("pending")
    if pending is not None and pending.source == "model":
        return "the larger model has already answered this step"
    key = samples_key(state["i"], state.get("draw", 0))
    if key in (state.get("tier_answers") or {}):
        return "the larger model has already answered this step's prompt"
    return None
