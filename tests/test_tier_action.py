"""The ``ask_model`` action on the mock: one answer of a larger model, then a new decision round."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tests.helpers.policies import register_forced
from ucagent.core.graph.build import NODE_NAMES, build_graph
from ucagent.core.graph.human import run_with_human
from ucagent.core.graph.nodes import GraphNodes
from ucagent.core.graph.runtime import (
    CostTable,
    RunSettings,
    TierEffects,
    TierRates,
    init_state,
    make_config,
    recursion_limit_for,
)
from ucagent.core.llm.mock import MockChainLLM
from ucagent.core.records import Action, Cluster, Intervention, StepRecord, Trajectory
from ucagent.core.tables import Tables
from ucagent.experiments.config import ExperimentConfig
from ucagent.experiments.runner import Worker, trajectory_from_state
from ucagent.tasks.base import make_human
from ucagent.tasks.synthetic_chain import SyntheticChainTask, SyntheticConfig

COSTS = CostTable(llm_call=0.01, ask_human=1.0, escalate=10.0, ask_model=0.05)
RATES = TierRates(
    fix=0.5, same_wrong=0.3, other_wrong=0.2, same_right=0.9, differs_right=0.05, breaks=0.05
)
EFFECTS = TierEffects(agree=RATES, disagree=RATES)


class FixedModel(BaseChatModel):
    """A stand-in larger model that always gives the same reply."""

    reply: str
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fixed"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


def _task(n: int = 3) -> SyntheticChainTask:
    return SyntheticChainTask(SyntheticConfig(n_steps=n, ambiguity=0.5, n_instances={"test": 3}))


def _run(policy: str, tier: BaseChatModel | None, n: int = 3, **kw: Any):
    task = _task(n)
    graph = build_graph(task, MockChainLLM(task=task, seed=0), tier_llm=tier)
    settings = RunSettings(policy=policy, K=3, K_prime=5, costs=COSTS, **kw)
    inst = task.get_instance("test-00000-s0")
    config = make_config("t", settings, Tables(), n)
    out = run_with_human(graph, init_state(inst, settings), config, make_human(task, settings))
    return task, inst, out, settings


def test_without_a_tier_model_the_graph_is_the_old_one() -> None:
    task = _task()
    plain = build_graph(task, MockChainLLM(task=task, seed=0))
    assert "ask_model" not in plain.get_graph().nodes
    assert set(NODE_NAMES) <= set(plain.get_graph().nodes)
    tiered = build_graph(task, MockChainLLM(task=task, seed=0), tier_llm=FixedModel(reply="x"))
    assert "ask_model" in tiered.get_graph().nodes


def test_the_recursion_limit_grows_only_with_a_price_for_the_tier() -> None:
    plain = RunSettings(costs=CostTable())
    tiered = RunSettings(costs=COSTS)
    assert recursion_limit_for(3, tiered) - recursion_limit_for(3, plain) == 2 * 2 * 3


def test_asking_the_larger_model_then_proceeding() -> None:
    tier = FixedModel(reply="Answer: something else\nConfidence: 0.8")
    name = register_forced("forced_tier_once", {(1, 0): (Action.ASK_MODEL, None)})
    task, inst, out, settings = _run(name, tier, tier_effects=EFFECTS)
    assert tier.calls == 1
    decisions = [(iv.step, iv.attempt, iv.action) for iv in out["interventions"]]
    assert decisions[:2] == [(1, 0, Action.ASK_MODEL), (1, 1, Action.PROCEED)]
    first = out["history"][0]
    assert first.source == "model" and first.attempt == 1
    assert first.extra["tier_same"] == 0.0 and first.extra["tier_confidence"] == 0.8
    assert first.answer == "something else"  # the forced policy commits the tier's answer
    assert out["tier_answers"] == {"1:0": "something else"}
    # the call is charged at its own price and not among the agent's calls
    assert out["fixed_cost"] == pytest.approx(0.05)
    assert out["llm_calls"] == settings.K * inst.n_steps
    assert out["total_cost"] == pytest.approx(0.05 + settings.K * inst.n_steps * 0.01)
    traj = trajectory_from_state(task, settings, "r", out, inst.instance_id)
    assert traj.tier_answers == {"1:0": "something else"} and traj.count(Action.ASK_MODEL) == 1
    again = Trajectory.from_row(traj.to_row())
    assert again.tier_answers == traj.tier_answers


def test_the_larger_model_is_asked_once_per_step() -> None:
    tier = FixedModel(reply="Answer: z")
    name = register_forced(
        "forced_tier_twice", {(1, 0): (Action.ASK_MODEL, None), (1, 1): (Action.ASK_MODEL, None)}
    )
    _, _, out, _ = _run(name, tier, tier_effects=EFFECTS)
    assert tier.calls == 1
    second = out["interventions"][1]
    assert second.action == Action.PROCEED and second.numbers.get("infeasible") == 1.0


def test_without_a_tier_model_the_action_is_infeasible() -> None:
    name = register_forced("forced_tier_none", {(1, 0): (Action.ASK_MODEL, None)})
    _, _, out, _ = _run(name, None, tier_effects=EFFECTS)
    first = out["interventions"][0]
    assert first.action == Action.PROCEED and first.numbers.get("infeasible") == 1.0
    assert out["fixed_cost"] == 0.0


def test_after_the_larger_model_the_expert_can_still_be_asked() -> None:
    tier = FixedModel(reply="Answer: zz")
    name = register_forced(
        "forced_tier_then_check",
        {(1, 0): (Action.ASK_MODEL, None), (1, 1): (Action.ASK_HUMAN, None)},
    )
    task, inst, out, _ = _run(name, tier, tier_effects=EFFECTS)
    first = out["history"][0]
    assert first.source == "human"
    assert first.answer == task.local_truth(inst, 1, task.initial_context(inst))
    assert out["fixed_cost"] == pytest.approx(0.05 + 1.0)


def _pending(answer: str, eps: float) -> StepRecord:
    return StepRecord(
        step=1,
        attempt=0,
        context="",
        answer=answer,
        u=0.4,
        entropy=0.5,
        eps=eps,
        clusters=[
            Cluster(representative=answer, members=[0, 1], proportion=0.6),
            Cluster(representative="other", members=[2], proportion=0.4),
        ],
        samples_key="1:0",
        n_samples=3,
    )


def _node_state(pending: StepRecord) -> dict[str, Any]:
    return {
        "instance_id": "test-00000-s0",
        "n_steps": 3,
        "i": 1,
        "attempt": 0,
        "draw": 0,
        "current": "",
        "prompt": [],
        "pending": pending,
        "interventions": [Intervention(step=1, attempt=0, action=Action.ASK_MODEL)],
        "tier_answers": {},
    }


@pytest.mark.parametrize(
    ("policy", "eps", "kept"),
    [
        ("marginal_tier", 0.05, True),  # the agent's answer has the lower posterior error
        ("marginal_tier", 0.6, False),
        ("cascade_verify", 0.05, False),  # a cascade commits the larger model's answer
    ],
)
def test_which_answer_is_committed_after_a_disagreement(
    policy: str, eps: float, kept: bool
) -> None:
    task = _task()
    nodes = GraphNodes(task, MockChainLLM(task=task, seed=0), FixedModel(reply="Answer: qqq"))
    settings = RunSettings(policy=policy, knob=0.1, K=3, costs=COSTS, tier_effects=EFFECTS)
    config = make_config("t", settings, Tables(), 3)
    update = nodes.ask_model(_node_state(_pending("a", eps)), config)  # type: ignore[arg-type]
    record = update["pending"]
    assert record.source == "model" and update["attempt"] == 1
    assert (record.answer == "a") == kept
    expected = record.extra["tier_eps_agent"] if kept else record.extra["tier_eps_tier"]
    assert record.eps == pytest.approx(expected)


def test_an_agreeing_answer_keeps_the_agents_string() -> None:
    task = _task()
    nodes = GraphNodes(task, MockChainLLM(task=task, seed=0), FixedModel(reply="Answer: a"))
    settings = RunSettings(policy="cascade_verify", knob=0.1, costs=COSTS, tier_effects=EFFECTS)
    update = nodes.ask_model(
        _node_state(_pending("a", 0.4)),  # type: ignore[arg-type]
        make_config("t", settings, Tables(), 3),
    )
    record = update["pending"]
    assert record.answer == "a" and record.extra["tier_same"] == 1.0
    assert record.eps == pytest.approx(0.12 / 0.66)


def test_a_worker_builds_the_tier_model_from_the_config() -> None:
    base = {
        "run_id": "t",
        "task": {"name": "synthetic_chain", "n_steps": 3, "n_instances": {"test": 2}},
        "control": {"policy": "none", "costs": {"ask_model": 0.05}},
    }
    plain = Worker.from_config(ExperimentConfig.model_validate(base))
    assert "ask_model" not in plain.graph.get_graph().nodes
    tiered = Worker.from_config(
        ExperimentConfig.model_validate({**base, "llm": {"tier": {"backend": "mock"}}})
    )
    assert "ask_model" in tiered.graph.get_graph().nodes


def test_the_cascade_runs_end_to_end_on_the_mock() -> None:
    base = {
        "run_id": "t",
        "task": {"name": "synthetic_chain", "n_steps": 3, "n_instances": {"test": 4}},
        "llm": {"K": 3, "tier": {"backend": "mock"}},
        "control": {"policy": "cascade_verify", "knob": -1.0, "costs": {"ask_model": 0.05}},
        "risk": {"tier_effects": EFFECTS.model_dump()},
    }
    worker = Worker.from_config(ExperimentConfig.model_validate(base))
    traj = worker.run_instance(next(iter(worker.task.instances("test"))).instance_id)
    # a negative knob: every step goes to the larger model first
    assert traj.count(Action.ASK_MODEL) == traj.n_steps
    assert all(s.source in ("model", "human") for s in traj.steps)


def test_a_resample_cannot_lead_to_a_second_call_of_the_larger_model() -> None:
    # Found by the review of 2026-12-02: only the pending record's source was read, so a
    # resample after ask_model made a second call (and a second price) possible.
    tier = FixedModel(reply="Answer: z")
    name = register_forced(
        "forced_tier_resample_tier",
        {
            (1, 0): (Action.ASK_MODEL, None),
            (1, 1): (Action.RESAMPLE, None),
            (1, 2): (Action.ASK_MODEL, None),
        },
    )
    _, _, out, _ = _run(name, tier, tier_effects=EFFECTS)
    assert tier.calls == 1
    third = [iv for iv in out["interventions"] if iv.step == 1][2]
    assert third.action == Action.PROCEED and third.numbers.get("infeasible") == 1.0
    assert out["fixed_cost"] == pytest.approx(0.05)
