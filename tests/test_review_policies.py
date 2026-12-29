"""The policies that review a step once or twice: the controller, the gate again, the bands."""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from ucagent.core.control.base import POLICIES, make_policy, max_reviews_of
from ucagent.core.graph.runtime import ReviewerRates, RunSettings
from ucagent.core.records import Action, StepRecord
from ucagent.core.risk.effects import REVIEW_PRIOR_CAP, review_posterior
from ucagent.core.tables import Tables
from ucagent.experiments.io import read_trajectories
from ucagent.experiments.suite import SuiteConfig, load_manifest, run_suite

TWO_REVIEWS = ("marginal_review", "gate_review", "review_band1", "review_band2", "review_band4")


def _state(survival: float = 1.0) -> dict[str, Any]:
    return {"survival": survival, "n_steps": 2, "instance_id": "q", "i": 1}


def _step(eps: float, *, w: float = 1.0, G: float = 1.0, **kw: Any) -> StepRecord:
    return StepRecord(
        step=1, attempt=0, context="", answer="a", u=0.4, entropy=0.5, eps=eps, w=w, G=G, **kw
    )


def _reviewed(eps: float, prior: float, accepted: bool, reviews: int = 1, **kw: Any) -> StepRecord:
    extra = {
        "reviews": float(reviews),
        "review_accepted": float(accepted),
        "eps_before_review": prior,
    }
    return _step(eps, source="human", extra=extra, **kw)


def _decide(policy: str, knob: float, step: StepRecord, survival: float = 1.0, **kw: Any) -> Action:
    settings = RunSettings(policy=policy, knob=knob, **kw)
    return make_policy(settings, Tables()).decide(_state(survival), step).action  # type: ignore[arg-type]


def test_which_policies_may_review_twice() -> None:
    assert {name for name in POLICIES if max_reviews_of(name) > 1} >= set(TWO_REVIEWS)
    for name in ("marginal_review1", "per_step_eps", "random_ask", "marginal", "none"):
        assert max_reviews_of(name) == 1
    assert max_reviews_of("not a policy") == 1


def test_the_one_review_controller_weighs_the_reduction_against_the_price() -> None:
    assert _decide("marginal_review1", 0.2, _step(0.3)) == Action.ASK_HUMAN
    assert _decide("marginal_review1", 0.2, _step(0.1)) == Action.PROCEED
    # sunk risk and the chain's terms lower the value: 0.5 * 0.9 * 0.8 * 0.5 = 0.18 < 0.2
    assert (
        _decide("marginal_review1", 0.2, _step(0.5, w=0.8, G=0.9), survival=0.5) == Action.PROCEED
    )
    # a reviewer believed to miss half leaves half of the error: 0.3 * 0.5 < 0.2 < 0.5 * 0.5
    belief = ReviewerRates(miss=0.5)
    assert _decide("marginal_review1", 0.2, _step(0.3), reviewer_belief=belief) == Action.PROCEED
    assert _decide("marginal_review1", 0.2, _step(0.5), reviewer_belief=belief) == Action.ASK_HUMAN
    # one review per step, whatever is left
    again = _reviewed(0.9, prior=0.9, accepted=True)
    assert _decide("marginal_review1", 0.0, again, reviewer_belief=belief) == Action.PROCEED


def test_the_controller_asks_again_while_a_review_still_pays() -> None:
    belief = ReviewerRates(miss=0.5)
    left = _reviewed(0.6, prior=0.9, accepted=True)
    assert _decide("marginal_review", 0.2, left, reviewer_belief=belief) == Action.ASK_HUMAN
    assert _decide("marginal_review", 0.4, left, reviewer_belief=belief) == Action.PROCEED
    twice = _reviewed(0.6, prior=0.9, accepted=True, reviews=2)
    assert _decide("marginal_review", 0.0, twice, reviewer_belief=belief) == Action.PROCEED
    # a later review is valued at its own miss rate: 0.6 * (1 - 0.9) < 0.2
    correlated = ReviewerRates(miss=0.5, repeat_miss=0.9)
    assert _decide("marginal_review", 0.2, left, reviewer_belief=correlated) == Action.PROCEED
    # without a model of the reviewer a reviewed step has no error left to review
    assert (
        _decide("marginal_review", 0.0, _reviewed(0.0, prior=0.9, accepted=True)) == Action.PROCEED
    )


def test_at_knob_zero_the_controller_reviews_every_step_and_every_acceptance() -> None:
    belief = ReviewerRates(miss=0.2)
    assert _decide("marginal_review", 0.0, _step(0.01), reviewer_belief=belief) == Action.ASK_HUMAN
    accepted = _reviewed(review_posterior(0.01, belief, True), prior=0.01, accepted=True)
    assert _decide("marginal_review", 0.0, accepted, reviewer_belief=belief) == Action.ASK_HUMAN
    changed = _reviewed(review_posterior(0.01, belief, False), prior=0.01, accepted=False)
    assert _decide("marginal_review", 0.0, changed, reviewer_belief=belief) == Action.PROCEED
    # an acceptance of a step at the top of the calibration map leaves the chain alive
    top = review_posterior(1.0, belief, True)
    assert top < 1.0
    later = _step(0.01)
    assert (
        _decide("marginal_review", 0.0, later, survival=1.0 - top, reviewer_belief=belief)
        == Action.ASK_HUMAN
    )


@pytest.mark.parametrize("miss", [0.1, 0.2, 0.3])
def test_the_controller_is_a_two_threshold_rule(miss: float) -> None:
    """With S = G = w = 1: review above t, review an acceptance above t / (m + t (1 - m))."""
    belief = ReviewerRates(miss=miss)
    for tau in (0.02, 0.1, 0.3):
        t = tau / (1 - miss)
        second = t / (miss + t * (1 - miss))
        for k in range(1, 99):
            eps = k / 100
            if min(abs(eps - t), abs(eps - second)) < 1e-6 or eps > REVIEW_PRIOR_CAP:
                continue
            first = _decide("marginal_review", tau, _step(eps), reviewer_belief=belief)
            assert (first == Action.ASK_HUMAN) == (eps > t)
            left = _reviewed(review_posterior(eps, belief, True), prior=eps, accepted=True)
            again = _decide("marginal_review", tau, left, reviewer_belief=belief)
            assert (again == Action.ASK_HUMAN) == (eps > second)


def test_the_gate_applied_again_thresholds_the_error_that_is_left() -> None:
    assert _decide("gate_review", 0.2, _step(0.5, w=0.5)) == Action.ASK_HUMAN
    assert _decide("gate_review", 0.2, _step(0.3, w=0.5)) == Action.PROCEED
    assert _decide("gate_review", 0.2, _reviewed(0.3, prior=0.9, accepted=True)) == Action.ASK_HUMAN
    assert _decide("gate_review", 0.2, _reviewed(0.1, prior=0.9, accepted=True)) == Action.PROCEED
    twice = _reviewed(0.9, prior=0.9, accepted=True, reviews=2)
    assert _decide("gate_review", 0.2, twice) == Action.PROCEED


def test_the_bands_read_the_agents_error_and_the_verdict() -> None:
    for name in ("review_band1", "review_band2", "review_band4"):
        assert _decide(name, 0.3, _step(0.5)) == Action.ASK_HUMAN
        assert _decide(name, 0.3, _step(0.2)) == Action.PROCEED
    accepted = _reviewed(0.01, prior=0.5, accepted=True)
    assert _decide("review_band1", 0.3, accepted) == Action.ASK_HUMAN
    assert _decide("review_band2", 0.3, accepted) == Action.PROCEED  # 0.5 < 2 * 0.3
    assert _decide("review_band2", 0.2, accepted) == Action.ASK_HUMAN  # 0.5 > 2 * 0.2
    assert _decide("review_band4", 0.2, accepted) == Action.PROCEED  # 0.5 < 4 * 0.2
    assert _decide("review_band4", 0.1, accepted) == Action.ASK_HUMAN
    changed = _reviewed(0.9, prior=0.5, accepted=False)
    twice = _reviewed(0.9, prior=0.5, accepted=True, reviews=2)
    for name in ("review_band1", "review_band2", "review_band4"):
        assert _decide(name, 0.0, changed) == Action.PROCEED
        assert _decide(name, 0.0, twice) == Action.PROCEED
        assert _decide(name, 0.0, accepted) == Action.ASK_HUMAN


def _suite(tmp_path, miss: float) -> SuiteConfig:
    reviewer = {"miss": miss}
    data = {
        "suite_id": f"rv{int(100 * miss)}",
        "base": {
            "run_id": "rv",
            "task": {
                "n_steps": 3,
                "ambiguity": 0.8,
                "n_instances": {"train": 20, "calib": 10, "test": 40},
            },
            "llm": {"K": 3, "K_prime": 6},
            "control": {"alpha": 0.2},
            "oracle": {"reviewer": reviewer},
            "risk": {"reviewer": reviewer},
            "limits": {"max_concurrency": 2},
        },
        "policies": {
            "random_ask": {"kind": "linear", "min": 0.0, "max": 0.0, "points": 1},
            "review_band1": {"kind": "linear", "min": 0.0, "max": 0.0, "points": 1},
            "marginal_review": {"kind": "linear", "min": 0.0, "max": 0.0, "points": 1},
        },
        "seeds": [0],
        "splits": ["test"],
    }
    path = tmp_path / f"suite{int(100 * miss)}.yaml"
    path.write_text(yaml.safe_dump(data))
    return SuiteConfig.from_yaml(path)


def _trajectories(root, policy: str) -> list[Any]:
    manifest = load_manifest(root)
    return read_trajectories(manifest[manifest["policy"] == policy].iloc[0]["path"])


def _wrong(root, policy: str) -> set[str]:
    return {t.instance_id for t in _trajectories(root, policy) if not t.final_correct}


def _second_reviews(root, policy: str) -> int:
    """Reviews asked in a later decision round of a step."""
    return sum(
        iv.action == Action.ASK_HUMAN and iv.attempt > 0
        for t in _trajectories(root, policy)
        for iv in t.interventions
    )


def test_a_suite_with_a_fallible_reviewer_end_to_end(tmp_path) -> None:
    roots = {
        miss: run_suite(_suite(tmp_path, miss), workers=2, results_dir=tmp_path / "results")
        for miss in (0.3, 0.6)
    }
    low, high = _wrong(roots[0.3], "random_ask"), _wrong(roots[0.6], "random_ask")
    # every step reviewed once: the wrong answers are the reviewer's misses, nested in the rate
    assert low <= high and len(high) > len(low) > 0
    for miss, root in roots.items():
        once = _wrong(root, "random_ask")
        for policy in ("review_band1", "marginal_review"):
            twice = _wrong(root, policy)
            assert twice <= once and len(twice) < len(once), (miss, policy)
        manifest = load_manifest(root).set_index("policy")
        assert manifest["interventions_ask_human"]["random_ask"] == pytest.approx(3.0)
        assert _second_reviews(root, "random_ask") == 0
        # the mock's calibrated error is 0 for some steps, which no threshold above 0 reviews
        assert _second_reviews(root, "review_band1") > 0
        assert _second_reviews(root, "marginal_review") > 0
