"""A step decided again after a review: the route, the cap, the guards, what stays as it was."""

from __future__ import annotations

from typing import Any

import pytest

from tests.helpers.configs import small_config
from tests.helpers.policies import register_forced, register_two_reviews
from ucagent.core.graph.build import build_graph
from ucagent.core.graph.human import OracleResumer, run_with_human
from ucagent.core.graph.runtime import ReviewerRates, RunSettings, init_state, make_config
from ucagent.core.graph.session import InteractiveSession
from ucagent.core.llm.mock import MockChainLLM
from ucagent.core.records import Action
from ucagent.core.risk.effects import review_posterior
from ucagent.core.tables import Tables
from ucagent.experiments.runner import Worker, trajectory_from_state
from ucagent.tasks.base import make_human
from ucagent.tasks.synthetic_chain import SyntheticChainTask, SyntheticConfig

INSTANCE = "test-00000-s0"
ASK = (Action.ASK_HUMAN, None)
ALWAYS_MISS = ReviewerRates(miss=1.0)
NEVER_MISS = ReviewerRates(miss=0.0)


class Recording:
    """A human interface that keeps the payloads it was shown and the replies it gave."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.payloads, self.replies = inner, [], []

    def check_step(self, payload: dict[str, Any]) -> Any:
        self.payloads.append(payload)
        self.replies.append(self.inner.check_step(payload))
        return self.replies[-1]

    def take_over(self, payload: dict[str, Any]) -> str:
        return str(self.inner.take_over(payload))


def _task(n: int = 3) -> SyntheticChainTask:
    return SyntheticChainTask(SyntheticConfig(n_steps=n, ambiguity=0.5, n_instances={"test": 3}))


def _run(policy: str, *, route: bool = True, n: int = 3, human: Any = None, **kw: Any):
    task = _task(n)
    graph = build_graph(task, MockChainLLM(task=task, seed=0), review_again=route)
    settings = RunSettings(policy=policy, K=3, K_prime=5, **kw)
    inst = task.get_instance(INSTANCE)
    config = make_config("t", settings, Tables(), n)
    rec = Recording(human or make_human(task, settings))
    out = run_with_human(graph, init_state(inst, settings), config, rec)
    return task, inst, out, settings, rec


def _decisions(out: dict[str, Any], step: int = 1) -> list[tuple[int, Action]]:
    return [(iv.attempt, iv.action) for iv in out["interventions"] if iv.step == step]


def _edges(graph: Any) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in graph.get_graph().edges}


# --- the graph -------------------------------------------------------------------------------


def test_the_default_graph_has_no_route_back_from_a_review() -> None:
    task = _task()
    plain = build_graph(task, MockChainLLM(task=task, seed=0))
    assert ("ask_human", "control") not in _edges(plain)
    again = build_graph(task, MockChainLLM(task=task, seed=0), review_again=True)
    assert ("ask_human", "control") in _edges(again)
    assert _edges(again) - _edges(plain) == {("ask_human", "control")}


def test_a_worker_builds_the_route_for_a_two_review_policy_only() -> None:
    two = Worker.from_config(small_config(control={"policy": "marginal_review", "knob": 0.1}))
    one = Worker.from_config(small_config(control={"policy": "per_step_eps", "knob": 0.1}))
    assert ("ask_human", "control") in _edges(two.graph)
    assert ("ask_human", "control") not in _edges(one.graph)


# --- the recorded path -------------------------------------------------------------------------


def test_without_a_reviewer_model_a_review_commits_as_before() -> None:
    name = register_forced("rv_plain_ask", {(1, 0): ASK})
    task, inst, out, _, rec = _run(name, route=False, p_h=0.3)
    first = out["history"][0]
    assert first.source == "human" and first.eps == 0.3 and first.attempt == 0
    assert first.answer == task.local_truth(inst, 1, task.initial_context(inst))
    assert not {"reviews", "review_accepted", "eps_before_review"} & set(first.extra)
    assert "review" not in rec.payloads[0] and isinstance(rec.replies[0], str)


def test_a_miss_rate_of_zero_gives_the_runs_of_the_perfect_reviewer() -> None:
    plain = Worker.from_config(small_config(control={"policy": "random_ask", "knob": 0.0}))
    new = Worker.from_config(
        small_config(
            control={"policy": "random_ask", "knob": 0.0},
            oracle={"reviewer": {"miss": 0.0}},
        )
    )
    for k in range(6):
        a = plain.run_instance(f"test-0000{k}-s0")
        b = new.run_instance(f"test-0000{k}-s0")
        assert a.final_answer == b.final_answer and a.final_correct == b.final_correct
        assert a.total_cost == b.total_cost
        assert [(s.answer, s.eps, s.source, s.locally_correct) for s in a.steps] == [
            (s.answer, s.eps, s.source, s.locally_correct) for s in b.steps
        ]
        assert [(i.step, i.attempt, i.action) for i in a.interventions] == [
            (i.step, i.attempt, i.action) for i in b.interventions
        ]
        assert all(s.extra.get("reviews") == 1.0 for s in b.steps)


# --- a second review ---------------------------------------------------------------------------


def test_a_missed_error_is_put_to_a_second_reviewer_who_draws_afresh() -> None:
    name = register_two_reviews("rv_two", {(1, 0): ASK, (1, 1): ASK})
    belief = ReviewerRates(miss=0.5)
    task, inst, out, settings, rec = _run(
        name, force_answers={1: "zzz"}, reviewer=ALWAYS_MISS, reviewer_belief=belief
    )
    assert _decisions(out) == [(0, Action.ASK_HUMAN), (1, Action.ASK_HUMAN)]
    assert [p["attempt"] for p in rec.payloads] == [0, 1]
    assert "review" not in rec.payloads[0] and rec.payloads[1]["review"] == 1
    assert rec.payloads[1]["committed"] == "zzz"
    first = out["history"][0]
    assert first.source == "human" and first.answer == "zzz" and first.attempt == 1
    assert first.extra["reviews"] == 2.0 and first.extra["review_accepted"] == 1.0
    prior = first.extra["eps_before_review"]
    once = review_posterior(prior, belief, accepted=True)
    assert first.eps == pytest.approx(review_posterior(once, belief, accepted=True, done=1))
    assert out["fixed_cost"] == pytest.approx(2.0)
    # the step is still wrong, and labelled so although a reviewer answered it
    traj = trajectory_from_state(task, settings, "r", out, inst.instance_id)
    assert traj.steps[0].source == "human" and traj.steps[0].locally_correct is False
    assert traj.count(Action.ASK_HUMAN) == 2


def test_a_corrected_answer_is_accepted_by_the_second_reviewer() -> None:
    name = register_two_reviews("rv_two_fix", {(1, 0): ASK, (1, 1): ASK})
    task, inst, out, _, rec = _run(
        name, force_answers={1: "zzz"}, reviewer=NEVER_MISS, reviewer_belief=ReviewerRates(miss=0.5)
    )
    truth = task.local_truth(inst, 1, task.initial_context(inst))
    assert rec.replies == [
        {"answer": truth, "accepted": False},
        {"answer": truth, "accepted": True},
    ]
    first = out["history"][0]
    assert first.answer == truth and first.eps == 0.0 and first.extra["reviews"] == 2.0


def test_after_a_review_the_policy_may_proceed() -> None:
    name = register_two_reviews("rv_two_then_go", {(1, 0): ASK})
    _, _, out, _, rec = _run(name, force_answers={1: "zzz"}, reviewer=ALWAYS_MISS)
    assert _decisions(out) == [(0, Action.ASK_HUMAN), (1, Action.PROCEED)]
    first = out["history"][0]
    assert first.source == "human" and first.attempt == 1 and first.extra["reviews"] == 1.0
    assert first.eps == 0.0  # no model of the reviewer: the error after a review is p_h
    assert len(rec.payloads) == 1 and out["fixed_cost"] == pytest.approx(1.0)


def test_the_cap_commits_the_step_after_the_second_review() -> None:
    name = register_two_reviews("rv_three_asks", {(1, 0): ASK, (1, 1): ASK, (1, 2): ASK})
    _, _, out, _, rec = _run(name, force_answers={1: "zzz"}, reviewer=ALWAYS_MISS)
    assert _decisions(out) == [(0, Action.ASK_HUMAN), (1, Action.ASK_HUMAN)]
    assert len(rec.payloads) == 2 and out["history"][0].extra["reviews"] == 2.0


def test_a_two_review_policy_on_a_graph_without_the_route_reviews_once() -> None:
    name = register_two_reviews("rv_no_route", {(1, 0): ASK, (1, 1): ASK})
    _, _, out, _, rec = _run(name, route=False, force_answers={1: "zzz"}, reviewer=ALWAYS_MISS)
    assert _decisions(out) == [(0, Action.ASK_HUMAN)]
    assert len(rec.payloads) == 1 and out["history"][0].extra["reviews"] == 1.0


def test_a_one_review_policy_on_a_graph_with_the_route_reviews_once() -> None:
    name = register_forced("rv_one_on_route", {(1, 0): ASK, (1, 1): ASK})
    _, _, out, _, rec = _run(name, force_answers={1: "zzz"}, reviewer=ALWAYS_MISS)
    assert _decisions(out) == [(0, Action.ASK_HUMAN)] and len(rec.payloads) == 1


@pytest.mark.parametrize(
    "forbidden",
    [(Action.RESAMPLE, None), (Action.ASK_MODEL, None)],
)
def test_after_a_review_the_reviewers_answer_cannot_be_thrown_away(forbidden) -> None:
    name = register_two_reviews(f"rv_guard_{forbidden[0].value}", {(1, 0): ASK, (1, 1): forbidden})
    _, _, out, _, _ = _run(name, force_answers={1: "zzz"}, reviewer=ALWAYS_MISS)
    second = out["interventions"][1]
    assert second.action == Action.PROCEED and second.numbers.get("infeasible") == 1.0
    assert out["history"][0].source == "human" and out["llm_calls"] == 3 * 3


def test_after_a_review_no_backtrack() -> None:
    name = register_two_reviews("rv_guard_backtrack", {(2, 0): ASK, (2, 1): (Action.BACKTRACK, 1)})
    _, _, out, _, _ = _run(name, force_answers={2: "zzz"}, reviewer=ALWAYS_MISS)
    at_two = [iv for iv in out["interventions"] if iv.step == 2]
    assert [iv.action for iv in at_two] == [Action.ASK_HUMAN, Action.PROCEED]
    assert at_two[1].numbers.get("infeasible") == 1.0 and out["backtrack_count"] == 0


def test_two_reviews_at_every_step_of_a_long_chain_stay_within_the_recursion_limit() -> None:
    script = {(i, a): ASK for i in (1, 2, 3, 4) for a in (0, 1)}
    name = register_two_reviews("rv_long", script)
    _, _, out, _, rec = _run(name, n=4, reviewer=ReviewerRates(miss=0.5))
    assert len(out["history"]) == 4 and len(rec.payloads) == 8
    assert all(h.extra["reviews"] == 2.0 for h in out["history"])


# --- a plain string reply, and the session ---------------------------------------------------


def test_a_string_reply_is_an_acceptance_when_it_repeats_the_answer() -> None:
    name = register_forced("rv_string", {(1, 0): ASK, (2, 0): ASK})
    belief = ReviewerRates(miss=0.5)
    keeps = OracleResumer(lambda p: str(p["committed"]), lambda p: "x")
    _, _, out, _, _ = _run(name, route=False, human=keeps, reviewer_belief=belief)
    first = out["history"][0]
    assert first.extra["review_accepted"] == 1.0
    assert first.eps == pytest.approx(
        review_posterior(first.extra["eps_before_review"], belief, True)
    )
    changes = OracleResumer(lambda p: "another answer", lambda p: "x")
    _, _, out, _, _ = _run(name, route=False, human=changes, reviewer_belief=belief)
    assert out["history"][0].extra["review_accepted"] == 0.0 and out["history"][0].eps == 0.0


def test_the_session_passes_a_reviewers_verdict_on() -> None:
    worker = Worker.from_config(
        small_config(
            llm={"K": 3, "K_prime": 6},
            control={"policy": "random_ask", "knob": 0.0},
            oracle={"reviewer": {"miss": 1.0}},
        )
    )
    session = InteractiveSession(worker.graph, worker.settings, worker.tables)
    pause = session.start(worker.task.get_instance(INSTANCE))
    for _ in range(40):
        if pause.kind == "done":
            break
        if pause.kind == "control":
            pause = session.accept()
        else:
            reply = worker.human.check_step(pause.payload)
            assert isinstance(reply, dict)
            pause = session.answer(reply)
    assert pause.kind == "done"
    assert all(
        h.source == "human" and "review_accepted" in h.extra for h in session.values["history"]
    )
