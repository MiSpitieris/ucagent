"""A fallible reviewer: its rates, the simulated reviewer, the error it leaves, the config keys."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tests.helpers.configs import small_config
from ucagent.core.graph.runtime import ReviewerRates, RunSettings
from ucagent.core.records import StepRecord
from ucagent.core.risk.effects import (
    REVIEW_PRIOR_CAP,
    ask_effect,
    review_posterior,
    review_residual,
    reviews_done,
)
from ucagent.experiments.config import ExperimentConfig, OracleConfig, RiskConfig
from ucagent.tasks.base import LocalOracle, make_human
from ucagent.tasks.synthetic_chain import SyntheticChainTask, SyntheticConfig


def _task(n_instances: int = 5) -> SyntheticChainTask:
    return SyntheticChainTask(
        SyntheticConfig(n_steps=3, ambiguity=1.0, n_instances={"test": n_instances})
    )


def _payload(inst, step: int, current: str, committed: str, **more) -> dict:
    return {
        "instance_id": inst.instance_id,
        "step": step,
        "attempt": 0,
        "current": current,
        "committed": committed,
        **more,
    }


def _step(eps: float, **kw) -> StepRecord:
    return StepRecord(step=1, attempt=0, context="", answer="a", u=0.4, entropy=0.5, eps=eps, **kw)


# --- the rates -----------------------------------------------------------------------------


def test_the_miss_rate_of_a_later_review() -> None:
    independent = ReviewerRates(miss=0.2)
    assert independent.miss_at(0) == 0.2 and independent.miss_at(1) == 0.2
    correlated = ReviewerRates(miss=0.2, repeat_miss=0.5)
    assert correlated.miss_at(0) == 0.2 and correlated.miss_at(1) == 0.5


def test_rates_outside_the_unit_interval_are_refused() -> None:
    with pytest.raises(ValidationError):
        ReviewerRates(miss=1.2)
    with pytest.raises(ValidationError):
        ReviewerRates(spoil=-0.1)


# --- the error a review leaves ---------------------------------------------------------------


def test_hand_computed_residual_and_posteriors() -> None:
    misses = ReviewerRates(miss=0.2)
    assert review_residual(0.5, misses) == pytest.approx(0.1)
    assert review_posterior(0.5, misses, accepted=True) == pytest.approx(0.1 / 0.6)
    assert review_posterior(0.5, misses, accepted=False) == 0.0
    both = ReviewerRates(miss=0.2, spoil=0.05)
    assert review_residual(0.5, both) == pytest.approx(0.1 + 0.025)
    assert review_posterior(0.5, both, accepted=True) == pytest.approx(0.1 / (0.1 + 0.475))
    assert review_posterior(0.5, both, accepted=False) == pytest.approx(0.025 / (0.4 + 0.025))
    again = ReviewerRates(miss=0.2, repeat_miss=0.5)
    assert review_residual(0.4, again, done=1) == pytest.approx(0.2)
    assert review_posterior(0.4, again, accepted=True, done=1) == pytest.approx(0.2 / 0.8)


def test_a_reviewer_believed_perfect_leaves_no_error() -> None:
    perfect = ReviewerRates()
    for eps in (0.0, 0.3, 1.0):
        assert review_residual(eps, perfect) == 0.0
        assert review_posterior(eps, perfect, accepted=True) == 0.0
        assert review_posterior(eps, perfect, accepted=False) == 0.0


def test_the_prior_is_capped_so_an_acceptance_never_leaves_a_certain_error() -> None:
    misses = ReviewerRates(miss=0.2)
    cap = REVIEW_PRIOR_CAP
    expected = cap * 0.2 / (cap * 0.2 + (1 - cap))
    assert review_posterior(1.0, misses, accepted=True) == pytest.approx(expected)
    assert expected < 1.0


@given(
    st.floats(0.0, REVIEW_PRIOR_CAP),
    st.floats(0.0, 1.0),
    st.floats(0.0, 1.0),
)
def test_the_posteriors_average_to_the_residual(eps: float, miss: float, spoil: float) -> None:
    rates = ReviewerRates(miss=miss, spoil=spoil)
    p_accept = eps * miss + (1 - eps) * (1 - spoil)
    accepted = review_posterior(eps, rates, accepted=True)
    changed = review_posterior(eps, rates, accepted=False)
    assert 0.0 <= accepted <= 1.0 and 0.0 <= changed <= 1.0
    mean = p_accept * accepted + (1 - p_accept) * changed
    assert mean == pytest.approx(review_residual(eps, rates), abs=1e-9)


def test_reviews_done_reads_the_step() -> None:
    assert reviews_done(_step(0.3)) == 0
    assert reviews_done(_step(0.3, extra={"reviews": 2.0})) == 2


def test_the_value_of_a_review_under_a_believed_miss_rate() -> None:
    step = _step(0.3, w=0.9, G=0.95)
    plain = ask_effect(step, 0.8, RunSettings())
    assert plain.delta == pytest.approx(0.8 * 0.95 * 0.9 * 0.3)
    believed = ask_effect(step, 0.8, RunSettings(reviewer_belief=ReviewerRates(miss=0.25)))
    assert believed.delta == pytest.approx(0.8 * 0.95 * 0.9 * 0.3 * 0.75)
    # a later review of the step is valued at the later miss rate
    later = _step(0.3, w=0.9, G=0.95, extra={"reviews": 1.0}, source="human")
    belief = ReviewerRates(miss=0.25, repeat_miss=0.5)
    assert ask_effect(later, 0.8, RunSettings(reviewer_belief=belief)).delta == pytest.approx(
        0.8 * 0.95 * 0.9 * 0.3 * 0.5
    )
    # with spoils a review of a confident step has a negative value
    spoils = RunSettings(reviewer_belief=ReviewerRates(miss=0.2, spoil=0.1))
    assert ask_effect(_step(0.02), 1.0, spoils).delta < 0


# --- the simulated reviewer ------------------------------------------------------------------


def test_a_right_answer_is_accepted_and_comes_back_as_the_local_truth() -> None:
    task = _task()
    inst = task.get_instance("test-00000-s0")
    current = task.initial_context(inst)
    truth = task.local_truth(inst, 1, current)
    oracle = LocalOracle(task, reviewer=ReviewerRates(miss=1.0))
    assert oracle(_payload(inst, 1, current, truth)) == {"answer": truth, "accepted": True}


def test_a_wrong_answer_is_kept_on_a_miss_and_corrected_otherwise() -> None:
    task = _task()
    inst = task.get_instance("test-00000-s0")
    current = task.initial_context(inst)
    truth = task.local_truth(inst, 1, current)
    always = LocalOracle(task, reviewer=ReviewerRates(miss=1.0))
    assert always(_payload(inst, 1, current, "zzz")) == {"answer": "zzz", "accepted": True}
    never = LocalOracle(task, reviewer=ReviewerRates(miss=0.0))
    assert never(_payload(inst, 1, current, "zzz")) == {"answer": truth, "accepted": False}


def test_a_spoiled_right_answer_is_changed_to_a_wrong_one() -> None:
    task = _task()
    inst = task.get_instance("test-00000-s0")
    current = task.initial_context(inst)
    truth = task.local_truth(inst, 1, current)
    reply = LocalOracle(task, reviewer=ReviewerRates(spoil=1.0))(_payload(inst, 1, current, truth))
    assert isinstance(reply, dict)
    assert reply["accepted"] is False and reply["answer"] != truth


def _missed(task: SyntheticChainTask, rates: ReviewerRates, seed: int = 0) -> set[tuple[str, int]]:
    oracle = LocalOracle(task, seed=seed, reviewer=rates)
    out = set()
    for inst in task.instances("test"):
        for step in (1, 2, 3):
            reply = oracle(_payload(inst, step, task.initial_context(inst), "zzz"))
            assert isinstance(reply, dict)
            if reply["accepted"]:
                out.add((inst.instance_id, step))
    return out


def test_a_higher_miss_rate_adds_misses_and_removes_none() -> None:
    task = _task(n_instances=100)
    low, mid, high = (_missed(task, ReviewerRates(miss=m)) for m in (0.1, 0.2, 0.5))
    assert low <= mid <= high
    assert len(low) / 300 == pytest.approx(0.1, abs=0.06)
    assert len(high) / 300 == pytest.approx(0.5, abs=0.09)


def test_the_reviewer_seed_draws_another_reviewer() -> None:
    task = _task(n_instances=100)
    base = _missed(task, ReviewerRates(miss=0.3))
    assert _missed(task, ReviewerRates(miss=0.3, seed=0)) == base  # unset: the run's seed
    assert _missed(task, ReviewerRates(miss=0.3), seed=1) == _missed(
        task, ReviewerRates(miss=0.3, seed=1)
    )
    other = _missed(task, ReviewerRates(miss=0.3, seed=1))
    assert other != base and len(other) / 300 == pytest.approx(0.3, abs=0.09)


def test_a_later_review_misses_at_its_own_rate() -> None:
    task = _task()
    inst = task.get_instance("test-00000-s0")
    current = task.initial_context(inst)
    rates = ReviewerRates(miss=0.0, repeat_miss=1.0)
    oracle = LocalOracle(task, reviewer=rates)
    first = oracle(_payload(inst, 1, current, "zzz"))
    later = oracle(_payload(inst, 1, current, "zzz", review=1))
    assert isinstance(first, dict) and isinstance(later, dict)
    assert first["accepted"] is False and later == {"answer": "zzz", "accepted": True}


def test_the_decision_round_draws_afresh() -> None:
    task = _task(n_instances=60)
    oracle = LocalOracle(task, reviewer=ReviewerRates(miss=0.5))
    differ = 0
    for inst in task.instances("test"):
        current = task.initial_context(inst)
        first = oracle(_payload(inst, 1, current, "zzz"))
        second = oracle({**_payload(inst, 1, current, "zzz"), "attempt": 1})
        assert isinstance(first, dict) and isinstance(second, dict)
        differ += first["accepted"] != second["accepted"]
    assert 10 <= differ <= 50  # independent draws differ about half the time


def test_make_human_hands_the_reviewer_to_the_oracle() -> None:
    task = _task()
    inst = task.get_instance("test-00000-s0")
    current = task.initial_context(inst)
    settings = RunSettings(reviewer=ReviewerRates(miss=1.0))
    reply = make_human(task, settings).check_step(_payload(inst, 1, current, "zzz"))
    assert reply == {"answer": "zzz", "accepted": True}
    plain = make_human(task, RunSettings()).check_step(_payload(inst, 1, current, "zzz"))
    assert plain == task.local_truth(inst, 1, current)


# --- the config keys -------------------------------------------------------------------------


def test_the_default_dumps_have_no_reviewer_key() -> None:
    assert "reviewer" not in OracleConfig().model_dump()
    assert set(OracleConfig().model_dump()) == {"scope", "p_h", "p_e"}
    assert "reviewer" not in RiskConfig().model_dump()
    dumped = RunSettings().model_dump()
    assert "reviewer" not in dumped and "reviewer_belief" not in dumped
    assert set(ReviewerRates().model_dump()) == {"miss", "spoil"}


def test_the_keys_map_into_the_settings_and_round_trip() -> None:
    cfg = small_config(
        oracle={"reviewer": {"miss": 0.2, "seed": 3}},
        risk={"reviewer": {"miss": 0.1, "repeat_miss": 0.5}},
    )
    settings = cfg.to_run_settings()
    assert settings.reviewer == ReviewerRates(miss=0.2, seed=3)
    assert settings.reviewer_belief == ReviewerRates(miss=0.1, repeat_miss=0.5)
    again = ExperimentConfig.model_validate(cfg.model_dump(mode="json"))
    assert again == cfg
    assert cfg.model_dump(mode="json")["oracle"]["reviewer"] == {
        "miss": 0.2,
        "spoil": 0.0,
        "seed": 3,
    }
    updated = small_config().with_updates(oracle={"reviewer": {"miss": 0.3}})
    assert updated.oracle.reviewer == ReviewerRates(miss=0.3)
    assert updated.oracle.scope == "local" and updated.risk.reviewer is None


def test_the_reviewer_replaces_p_h_and_needs_the_local_scope() -> None:
    with pytest.raises(ValidationError):
        OracleConfig(p_h=0.1, reviewer=ReviewerRates(miss=0.2))
    with pytest.raises(ValidationError):
        OracleConfig(scope="global", reviewer=ReviewerRates(miss=0.2))
    with pytest.raises(ValidationError):
        RunSettings(p_h=0.1, reviewer=ReviewerRates(miss=0.2))
    with pytest.raises(ValidationError):
        RunSettings(oracle_scope="global", reviewer=ReviewerRates(miss=0.2))
