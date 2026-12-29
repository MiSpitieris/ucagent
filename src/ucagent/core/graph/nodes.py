"""Node functions of the control loop (Section 5.3 of the instructions).

Read ``build.py`` for the wiring. Nodes are methods of ``GraphNodes`` so they
share the task and the model; everything run-specific comes from
``config["configurable"]`` through :mod:`ucagent.core.graph.runtime`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, Send, interrupt

from ucagent.core.control.base import make_policy
from ucagent.core.graph.feasibility import (
    ask_model_blocked,
    backtrack_blocked,
    resample_blocked,
    review_blocked,
)
from ucagent.core.graph.runtime import RunSettings, get_settings, get_tables
from ucagent.core.graph.state import (
    SamplePayload,
    TrajectoryState,
    next_attempt,
    next_draw,
    samples_key,
)
from ucagent.core.protocols import Task
from ucagent.core.records import Action, Decision, Intervention, Sample, StepRecord
from ucagent.core.risk.effects import review_posterior, reviews_done, tier_outcome
from ucagent.core.uq.base import StepContext, make_estimator
from ucagent.core.uq.equivalence import make_judge
from ucagent.core.uq.features import step_features

ControlTarget = Literal[
    "prepare_step", "resample", "backtrack", "ask_human", "escalate", "finish", "ask_model"
]

log = logging.getLogger(__name__)

_CONF_RE = re.compile(r"Confidence:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


def parse_confidence(text: str) -> float | None:
    """Verbalized confidence stated as ``Confidence: <number in [0, 1]>``."""
    m = _CONF_RE.search(text)
    if m is None:
        return None
    try:
        return min(1.0, max(0.0, float(m.group(1))))
    except ValueError:
        return None


def action_cost(
    action: Action, settings: RunSettings, *, n_samples: int = 0, steps_after: int = 0
) -> float:
    """Expected cost of an action for the audit record (Section 2.4).

    A resample expands a batch of ``n_samples`` to ``K'`` and pays the extra
    draws; a backtrack expands its target the same way and redoes the
    ``steps_after`` later steps with ``K`` fresh samples each.
    """
    c = settings.costs
    extra_draws = max(settings.K_prime - n_samples, 0) * c.llm_call
    if action == Action.PROCEED:
        return 0.0
    if action == Action.RESAMPLE:
        return c.resample + extra_draws
    if action == Action.BACKTRACK:
        return c.backtrack + extra_draws + steps_after * settings.K * c.llm_call
    if action == Action.ASK_HUMAN:
        return c.ask_human
    if action == Action.ASK_MODEL:
        return _model_price(settings)
    return c.escalate


def _model_price(settings: RunSettings) -> float:
    price = settings.costs.ask_model
    if price is None:
        raise ValueError("ask_model needs a price: set control.costs.ask_model")
    return price


def fixed_cost_of(action: Action, settings: RunSettings) -> float:
    """The non-LLM part of an action's cost (the agent's LLM calls are charged at ``finish``).

    The larger model's call is charged here, at its own price, and not counted among the
    agent's calls.
    """
    c = settings.costs
    if action == Action.ASK_MODEL:
        return _model_price(settings)
    return {
        Action.PROCEED: 0.0,
        Action.RESAMPLE: c.resample,
        Action.BACKTRACK: c.backtrack,
        Action.ASK_HUMAN: c.ask_human,
        Action.ESCALATE: c.escalate,
    }[action]


def commit_update(state: TrajectoryState, record: StepRecord) -> dict[str, Any]:
    """State update that commits ``record`` and moves to the next step."""
    history = [*state["history"], record]
    survival = state["survival"] * (1.0 - record.w * record.eps)
    new_i = state["i"] + 1
    return {
        "history": history,
        "survival": survival,
        "i": new_i,
        "attempt": next_attempt(state["interventions"], new_i),
        "draw": next_draw(state["samples"], new_i),
        "resample_count": 0,
        "pending": None,
    }


def override_key(step: int, attempt: int) -> str:
    """Key of ``RunSettings.force_decisions`` for one decision round of a step."""
    return f"{step}:{attempt}"


def validate_override(
    decision: Decision, state: TrajectoryState, proposal: Decision | None = None
) -> Decision:
    """Check a forced decision against the state and flag it as a human override.

    Only the structural rule is enforced here (a backtrack target must be an
    earlier step); feasibility caps are the caller's job, see
    ``InteractiveSession.allowed_actions``. The audit reason records what the
    policy would have done (``proposal``) next to the human's note.
    """
    if decision.action == Action.BACKTRACK:
        j = decision.target_step
        if j is None or not 1 <= j < state["i"]:
            raise ValueError(f"backtrack target {j!r} is not in 1..{state['i'] - 1}")
    target = f" to step {decision.target_step}" if decision.target_step is not None else ""
    note = f" ({decision.reason})" if decision.reason else ""
    proposed = (
        f"; policy proposed {proposal.action.value}: {proposal.reason}"
        if proposal is not None
        else ""
    )
    numbers = {**(proposal.numbers if proposal is not None else {}), **decision.numbers}
    return decision.model_copy(
        update={
            "reason": f"human override: {decision.action.value}{target}{note}{proposed}",
            "numbers": {**numbers, "override": 1.0},
        }
    )


def route_after_commit(state: TrajectoryState) -> Literal["prepare_step", "finish"]:
    """After a human-committed step: next step or finish."""
    return "finish" if state["i"] > state["n_steps"] else "prepare_step"


def route_after_review(state: TrajectoryState) -> Literal["control", "prepare_step", "finish"]:
    """After a review on a graph with the review route: decide the step again, or move on.

    ``ask_human`` leaves the step pending when the policy may ask for another review; a
    committed step has no pending record and is routed as ``route_after_commit`` does.
    """
    if state.get("pending") is not None:
        return "control"
    return route_after_commit(state)


class GraphNodes:
    """The node functions, bound to one task, the agent's chat model and an optional tier model.

    ``tier_llm`` is the larger model of the ``ask_model`` action, built with its own settings
    (temperature, provider options); without it the action is infeasible. ``review_again``
    says that the graph has the route from ``ask_human`` back to ``control`` (``build_graph``);
    without it a reviewed step is always committed.
    """

    def __init__(
        self,
        task: Task,
        llm: BaseChatModel,
        tier_llm: BaseChatModel | None = None,
        review_again: bool = False,
    ) -> None:
        self.task = task
        self.llm = llm
        self.tier_llm = tier_llm
        self.review_again = review_again

    # --- sampling -----------------------------------------------------------------

    def prepare_step(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Build the prompt of the current step's draw and set the target batch size.

        The prompt depends on the draw id, not on the decision round, so an
        expansion (resample, or a backtrack's redo of its target) reuses the
        prompt and only adds samples.
        """
        settings = get_settings(config)
        instance = self.task.get_instance(state["instance_id"])
        history = state["history"]
        current = history[-1].answer if history else self.task.initial_context(instance)
        draw = state["draw"]
        messages = self.task.step_prompt(instance, state["i"], history, draw)
        k = state.get("k_next") or settings.K
        key = samples_key(state["i"], draw)
        existing = len(state["samples"].get(key, []))
        if k <= existing:
            raise RuntimeError(
                f"nothing to sample: batch {key} already has {existing} samples, {k} requested"
            )
        return {"prompt": messages, "k_requested": k, "k_next": None, "current": current}

    def fan_out(self, state: TrajectoryState) -> list[Send]:
        """Fan out one ``sample`` task per missing index up to the target batch size."""
        key = samples_key(state["i"], state["draw"])
        start = len(state["samples"].get(key, []))
        return [
            Send("sample", {"messages": state["prompt"], "sample_index": k, "key": key})
            for k in range(start, state["k_requested"])
        ]

    def sample(self, state: SamplePayload, config: RunnableConfig) -> dict[str, Any]:
        """One LLM call; ``sample_index`` is a model kwarg, never part of the prompt."""
        message = self.llm.invoke(state["messages"], sample_index=state["sample_index"])
        content = message.content
        text = content if isinstance(content, str) else str(content)
        sample = Sample(
            sample_index=state["sample_index"],
            text=text,
            answer=self.task.parse_answer(text),
            confidence=parse_confidence(text),
        )
        return {"samples": {state["key"]: [sample]}, "llm_calls": 1}

    # --- estimation ---------------------------------------------------------------

    def estimate(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Cluster the current batch; write the provisional record.

        The calibrator is chosen by the batch size (``K`` or ``K'``), see
        ``Tables.eps``.
        """
        settings = get_settings(config)
        tables = get_tables(config)
        i, attempt, n = state["i"], state["attempt"], state["n_steps"]
        key = samples_key(i, state["draw"])
        samples = sorted(state["samples"][key], key=lambda s: s.sample_index)
        indices = [s.sample_index for s in samples]
        if indices != list(range(len(samples))):
            raise RuntimeError(f"samples of batch {key} are not contiguous: {indices}")
        estimator = make_estimator(
            settings.estimator, make_judge(settings.equivalence, llm=self.llm)
        )
        context = StepContext(
            instance_id=state["instance_id"],
            step=i,
            attempt=attempt,
            current=state["current"],
            n_steps=n,
        )
        est = estimator.estimate(samples, context)
        committed = est.committed
        extra = dict(est.extra)
        features = step_features(est.u, samples, est.clusters, i, n)
        extra.update({f"f_{name}": value for name, value in features.items() if name != "u"})
        forced = settings.force_answers.get(i)
        if forced is not None and attempt == 0:
            committed, extra["forced"] = forced, 1.0  # counterfactual replay (influence estimation)
        w = tables.w(n, i) if settings.propagation == "weighted" else 1.0
        record = StepRecord(
            step=i,
            attempt=attempt,
            draw=state["draw"],
            context=state["current"],
            answer=committed,
            u=est.u,
            entropy=est.entropy,
            eps=tables.eps(est.u, len(samples), features),
            w=w,
            G=tables.G(n, i),
            clusters=est.clusters,
            samples_key=key,
            n_samples=len(samples),
            resample_count=state["resample_count"],
            extra=extra,
        )
        return {"pending": record}

    # --- control --------------------------------------------------------------------

    def control(self, state: TrajectoryState, config: RunnableConfig) -> Command[ControlTarget]:
        """Ask the policy (or apply a human override) and route to the chosen action."""
        settings = get_settings(config)
        tables = get_tables(config)
        pending = state["pending"]
        assert pending is not None
        policy = make_policy(settings, tables)
        proposal = policy.decide(state, pending)
        forced = settings.force_decisions.get(override_key(state["i"], state["attempt"]))
        decision = proposal if forced is None else validate_override(forced, state, proposal)
        action = decision.action
        blocked = None
        if action == Action.RESAMPLE:
            blocked = resample_blocked(state, settings)
        elif action == Action.BACKTRACK:
            blocked = backtrack_blocked(state, settings, decision.target_step)
        elif action == Action.ASK_MODEL:
            blocked = ask_model_blocked(state, settings)
            if blocked is None and self.tier_llm is None:
                blocked = "no larger model was given to the graph"
        elif action == Action.ASK_HUMAN:
            # only a step that is decided again after a review can be refused one
            blocked = review_blocked(state, getattr(policy, "max_reviews", 1))
        if blocked is not None:
            # A forced or scripted action the caps or the batch size rule out: proceed and
            # say so in the audit record rather than letting the graph dead-end.
            log.warning(
                "step %d: infeasible %s (%s); proceeding", state["i"], action.value, blocked
            )
            decision = decision.model_copy(
                update={
                    "action": Action.PROCEED,
                    "target_step": None,
                    "reason": f"infeasible {action.value}: {blocked}; proceeding "
                    f"(decided: {decision.reason})",
                    "numbers": {**decision.numbers, "infeasible": 1.0},
                }
            )
            action = Action.PROCEED
        n_samples, steps_after = pending.n_samples, 0
        if action == Action.BACKTRACK and decision.target_step is not None:
            n_samples = state["history"][decision.target_step - 1].n_samples
            steps_after = state["i"] - decision.target_step
        record = Intervention(
            step=state["i"],
            attempt=state["attempt"],
            action=action,
            target_step=decision.target_step,
            cost=action_cost(action, settings, n_samples=n_samples, steps_after=steps_after),
            reason=decision.reason,
            numbers=decision.numbers,
        )
        update: dict[str, Any] = {
            "interventions": [record],
            "fixed_cost": state["fixed_cost"] + fixed_cost_of(action, settings),
        }
        goto: ControlTarget
        if action == Action.PROCEED:
            update.update(commit_update(state, pending))
            goto = "finish" if state["i"] >= state["n_steps"] else "prepare_step"
        elif action == Action.RESAMPLE:
            goto = "resample"
        elif action == Action.BACKTRACK:
            update["backtrack_target"] = decision.target_step
            goto = "backtrack"
        elif action == Action.ASK_HUMAN:
            goto = "ask_human"
        elif action == Action.ASK_MODEL:
            goto = "ask_model"
        else:
            goto = "escalate"
        return Command(goto=goto, update=update)

    # --- actions ----------------------------------------------------------------------

    def resample(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Expand the current step's batch to ``K'`` samples under the same prompt.

        The draw (and so the prompt and the samples key) is unchanged; the next
        decision round starts, and ``prepare_step`` / ``fan_out`` add the
        missing sample indices.
        """
        settings = get_settings(config)
        return {
            "attempt": next_attempt(state["interventions"], state["i"]),
            "k_next": settings.K_prime,
            "resample_count": state["resample_count"] + 1,
            "pending": None,
        }

    def backtrack(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Discard steps ``j..i``, expand step ``j``'s batch to ``K'`` and redo from there.

        Step ``j``'s prompt is unchanged (its context ``history[:j-1]`` is kept),
        so the expansion is the experiment the resample table was fitted on;
        the later steps get fresh draws through ``commit_update``.
        """
        j = state["backtrack_target"]
        assert j is not None and 1 <= j <= state["i"]
        target = state["history"][j - 1]
        history = state["history"][: j - 1]
        survival = 1.0
        for rec in history:
            survival *= 1.0 - rec.w * rec.eps
        settings = get_settings(config)
        return {
            "history": history,
            "survival": survival,
            "i": j,
            "attempt": next_attempt(state["interventions"], j),
            "draw": target.draw,
            "k_next": settings.K_prime,
            "resample_count": 0,
            "pending": None,
            "backtrack_count": state["backtrack_count"] + 1,
            "backtrack_target": None,
        }

    def ask_human(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Local human check of the current step via ``interrupt``.

        As every run before the fallible reviewer: a string reply, no model of the reviewer
        (``risk.reviewer``) and a graph without the review route commit the reply with error
        ``p_h``.

        Otherwise the reviewer's verdict is kept with the step. The verdict is the ``accepted``
        flag of a ``{"answer", "accepted"}`` reply; a string reply counts as accepted when it
        repeats the committed answer. The reply's string is never compared with the agent's
        answer to tell them apart: the simulated reviewer writes the local truth for an
        accepted right answer, so the string would give the label away. With ``risk.reviewer``
        the step's error becomes the posterior of that verdict (``review_posterior``), else
        ``p_h``. On a graph with the review route, a policy whose ``max_reviews`` allows
        another review gets the step back in a new decision round; else it is committed.
        """
        settings = get_settings(config)
        pending = state["pending"]
        assert pending is not None
        done = reviews_done(pending)
        payload = {
            "kind": "check_step",
            "instance_id": state["instance_id"],
            "question": state["question"],
            "n_steps": state["n_steps"],
            "step": state["i"],
            "attempt": state["attempt"],
            "current": pending.context,
            "committed": pending.answer,
            "clusters": [c.model_dump() for c in pending.clusters],
        }
        if done:
            payload["review"] = done  # a later review of the step (ReviewerRates.repeat_miss)
        reply = interrupt(payload)
        belief = settings.reviewer_belief
        if not isinstance(reply, Mapping) and belief is None and not self.review_again:
            record = pending.model_copy(
                update={"answer": str(reply), "eps": settings.p_h, "source": "human"}
            )
            return commit_update(state, record)
        if isinstance(reply, Mapping):
            answer, accepted = str(reply["answer"]), bool(reply["accepted"])
        else:
            answer = str(reply)
            accepted = answer == pending.answer
        eps = (
            settings.p_h
            if belief is None
            else review_posterior(pending.eps, belief, accepted, done)
        )
        extra = dict(pending.extra)
        extra.setdefault("eps_before_review", pending.eps)
        extra.update({"reviews": float(done + 1), "review_accepted": float(accepted)})
        record = pending.model_copy(
            update={"answer": answer, "eps": eps, "source": "human", "extra": extra}
        )
        cap = getattr(make_policy(settings, get_tables(config)), "max_reviews", 1)
        if self.review_again and done + 1 < cap:
            attempt = next_attempt(state["interventions"], state["i"])
            return {"pending": record.model_copy(update={"attempt": attempt}), "attempt": attempt}
        return commit_update(state, record)

    def ask_model(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Put the step's prompt to the larger model once; the step is then decided again.

        The answer is compared with the agent's committed answer by the task's judge. Where
        they agree, the agent's string is kept (later prompts stay those of the agent's chain)
        and its posterior error is the shared answer's. Where they differ, the larger model's
        answer is committed, unless the policy's ``tier_commit`` is ``"lower_error"`` and the
        agent's answer has the lower posterior error. Posterior errors come from
        ``risk.tier_effects`` (``tier_outcome``); without them the error is left unchanged.
        A new decision round starts at the same step, so the controller can still ask the
        expert; the larger model cannot be asked again there.
        """
        assert self.tier_llm is not None
        settings = get_settings(config)
        pending = state["pending"]
        assert pending is not None
        i = state["i"]
        message = self.tier_llm.invoke(state["prompt"], sample_index=0)
        content = message.content
        text = content if isinstance(content, str) else str(content)
        answer = self.task.parse_answer(text)
        confidence = parse_confidence(text)
        context = StepContext(
            instance_id=state["instance_id"],
            step=i,
            attempt=state["attempt"],
            current=state["current"],
            n_steps=state["n_steps"],
        )
        judge = make_judge(settings.equivalence, llm=self.llm)
        same = judge.same(answer, pending.answer, context)
        p = pending.eps
        extra = dict(pending.extra)
        extra.update({"tier_same": float(same), "eps_before_tier": p})
        if confidence is not None:
            extra["tier_confidence"] = confidence
        committed, eps = pending.answer, p
        if settings.tier_effects is not None:
            out = tier_outcome(p, settings.tier_effects.rates(len(pending.clusters)))
            extra.update(
                {
                    "tier_p_same": out.p_same,
                    "tier_eps_same": out.eps_same,
                    "tier_eps_tier": out.eps_tier,
                    "tier_eps_agent": out.eps_agent,
                }
            )
            if same:
                eps = out.eps_same
            else:
                rule = getattr(make_policy(settings, get_tables(config)), "tier_commit", "tier")
                if rule == "lower_error" and out.eps_agent < out.eps_tier:
                    eps = out.eps_agent
                    extra["tier_kept_agent"] = 1.0
                else:
                    committed, eps = answer, out.eps_tier
        elif not same:
            committed = answer
        attempt = next_attempt(state["interventions"], i)
        record = pending.model_copy(
            update={
                "answer": committed,
                "eps": eps,
                "source": "model",
                "attempt": attempt,
                "extra": extra,
            }
        )
        key = samples_key(i, state["draw"])
        return {
            "pending": record,
            "attempt": attempt,
            "tier_answers": {**state.get("tier_answers", {}), key: answer},
        }

    def escalate(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Hand the whole case to a human via ``interrupt``; ends the trajectory."""
        pending = state["pending"]
        payload = {
            "kind": "take_over",
            "instance_id": state["instance_id"],
            "question": state["question"],
            "n_steps": state["n_steps"],
            "step": state["i"],
            "history": [h.answer for h in state["history"]],
            "pending": pending.answer if pending is not None else None,
        }
        answer = str(interrupt(payload))
        return {"final_answer": answer, "escalated": True, "pending": None}

    def finish(self, state: TrajectoryState, config: RunnableConfig) -> dict[str, Any]:
        """Final answer, correctness (analysis only) and exact total cost."""
        settings = get_settings(config)
        instance = self.task.get_instance(state["instance_id"])
        history = state["history"]
        final = state.get("final_answer")
        if final is None and history:
            final = history[-1].answer
        total = state["fixed_cost"] + state["llm_calls"] * settings.costs.llm_call
        return {
            "final_answer": final,
            "final_correct": self.task.is_final_correct(instance, final),
            "fixed_cost": state["fixed_cost"],
            "done": True,
            "total_cost": total,
        }
