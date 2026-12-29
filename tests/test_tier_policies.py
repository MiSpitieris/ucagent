"""The larger model as a middle tier: its value, the controller and the cascades (no model call)."""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest
import yaml

from ucagent.core.control.base import make_policy
from ucagent.core.graph.runtime import CostTable, RunSettings, TierEffects, TierRates
from ucagent.core.records import Action, Cluster, StepRecord
from ucagent.core.risk.effects import tier_outcome, tier_plan_value
from ucagent.core.tables import Tables
from ucagent.experiments.config import ExperimentConfig, RiskConfig

ROOT = Path(__file__).resolve().parents[1]

RATES = TierRates(
    fix=0.5, same_wrong=0.3, other_wrong=0.2, same_right=0.9, differs_right=0.05, breaks=0.05
)
EFFECTS = TierEffects(agree=RATES, disagree=RATES)
COSTS = CostTable(llm_call=0.01, ask_human=1.0, escalate=10.0, ask_model=0.05)


def _settings(policy: str, knob: float, **kw: object) -> RunSettings:
    return RunSettings(
        policy=policy,
        knob=knob,
        costs=COSTS,
        tier_effects=EFFECTS,
        **kw,  # type: ignore[arg-type]
    )


def _step(eps: float, *, clusters: int = 2, source: str = "llm", same: bool = True) -> StepRecord:
    shares = [1.0] if clusters == 1 else [0.6, 0.4]
    return StepRecord(
        step=1,
        attempt=0,
        context="",
        answer="a",
        u=0.0,
        entropy=0.0,
        eps=eps,
        clusters=[
            Cluster(representative=str(k), members=[k], proportion=p) for k, p in enumerate(shares)
        ],
        source=source,  # type: ignore[arg-type]
        extra={"tier_same": float(same)} if source == "model" else {},
    )


def _state(survival: float = 1.0) -> dict:
    return {"survival": survival, "n_steps": 2, "i": 1, "instance_id": "x"}


def test_tier_outcome_by_hand() -> None:
    out = tier_outcome(0.4, RATES)
    assert out.p_same == pytest.approx(0.4 * 0.3 + 0.6 * 0.9)
    assert out.eps_same == pytest.approx(0.12 / 0.66)
    assert out.eps_tier == pytest.approx((0.4 * 0.2 + 0.6 * 0.05) / 0.34)
    assert out.eps_agent == pytest.approx(0.4 * 0.7 / 0.34)


def test_tier_outcome_at_the_edges() -> None:
    assert tier_outcome(0.0, RATES).eps_same == 0.0
    sure = tier_outcome(1.0, RATES)
    assert sure.eps_same == pytest.approx(1.0) and sure.eps_agent == pytest.approx(1.0)
    always_same = TierRates(
        fix=0.0, same_wrong=1.0, other_wrong=0.0, same_right=1.0, differs_right=0.0, breaks=0.0
    )
    out = tier_outcome(0.3, always_same)
    assert out.p_same == pytest.approx(1.0) and out.eps_same == pytest.approx(0.3)


def test_the_two_stage_value_by_hand() -> None:
    def plan(tau: float):
        return tier_plan_value(0.4, 1.0, RATES, tau, price_model=0.05, price_expert=1.0, p_h=0.0)

    low = plan(0.1)  # the expert follows either answer: nothing left, the call is extra
    assert low.expert_after_same and low.expert_after_differs
    assert low.delta == pytest.approx(0.4)
    assert low.cost == pytest.approx(0.05 + 1.0)
    assert low.value == pytest.approx(0.4 - 0.1 * 1.05)
    mid = plan(0.3)  # the expert only after a differing answer
    assert not mid.expert_after_same and mid.expert_after_differs
    residual = 0.66 * (0.12 / 0.66)
    assert mid.delta == pytest.approx(0.4 - residual)
    assert mid.cost == pytest.approx(0.05 + 0.34)
    assert mid.value == pytest.approx(0.4 - residual - 0.3 * 0.39)
    high = plan(0.5)  # no expert: the larger model's answer stands
    assert not high.expert_after_same and not high.expert_after_differs
    assert high.eps_differs == pytest.approx(min((0.08 + 0.03) / 0.34, 0.28 / 0.34))


def test_the_controller_chooses_by_value() -> None:
    tables = Tables()
    for tau, expected in [(0.1, Action.ASK_HUMAN), (0.3, Action.ASK_MODEL), (4.0, Action.PROCEED)]:
        policy = make_policy(_settings("marginal_tier", tau), tables)
        decision = policy.decide(_state(), _step(0.4))  # type: ignore[arg-type]
        assert decision.action == expected, (tau, decision.reason)
    numbers = (
        make_policy(_settings("marginal_tier", 0.3), tables)
        .decide(
            _state(),
            _step(0.4),  # type: ignore[arg-type]
        )
        .numbers
    )
    assert numbers["net_ask_model"] > numbers["net_ask_human"]


def test_the_controller_after_the_larger_model_compares_proceed_and_the_expert() -> None:
    tables = Tables()
    after = _step(0.2, source="model")
    check = make_policy(_settings("marginal_tier", 0.1), tables).decide(_state(), after)  # type: ignore[arg-type]
    assert check.action == Action.ASK_HUMAN and "net_ask_model" not in check.numbers
    keep = make_policy(_settings("marginal_tier", 0.3), tables).decide(_state(), after)  # type: ignore[arg-type]
    assert keep.action == Action.PROCEED


def test_the_controller_needs_rates_and_a_price() -> None:
    with pytest.raises(ValueError):
        make_policy(RunSettings(policy="marginal_tier", knob=0.1), Tables())


def test_the_controller_uses_the_survival_and_the_future_factor() -> None:
    tables = Tables()
    policy = make_policy(_settings("marginal_tier", 0.3), tables)
    sunk = policy.decide(_state(survival=0.2), _step(0.4))  # type: ignore[arg-type]
    plain = policy.decide(_state(), _step(0.4))  # type: ignore[arg-type]
    assert sunk.numbers["net_ask_human"] < plain.numbers["net_ask_human"]


def test_any_intervention_is_monotone_in_the_knob() -> None:
    rng = random.Random(0)
    tables = Tables()
    knobs = [0.02 * k for k in range(1, 41)]
    for _ in range(200):
        eps, clusters, survival = rng.random(), rng.choice([1, 2]), rng.uniform(0.3, 1.0)
        acts = [
            make_policy(_settings("marginal_tier", k), tables)
            .decide(_state(survival), _step(eps, clusters=clusters))  # type: ignore[arg-type]
            .action
            != Action.PROCEED
            for k in knobs
        ]
        assert acts == sorted(acts, reverse=True), (eps, clusters, survival)


@pytest.mark.parametrize(
    ("policy", "eps", "source", "same", "expected"),
    [
        ("cascade_verify", 0.3, "llm", True, Action.ASK_MODEL),
        ("cascade_verify", 0.1, "llm", True, Action.PROCEED),
        ("cascade_verify", 0.9, "llm", True, Action.ASK_MODEL),
        ("cascade_verify", 0.3, "model", True, Action.PROCEED),
        ("cascade_verify", 0.3, "model", False, Action.ASK_HUMAN),
        ("cascade_band2", 0.5, "llm", True, Action.ASK_HUMAN),
        ("cascade_band2", 0.3, "llm", True, Action.ASK_MODEL),
        ("cascade_band2", 0.3, "model", False, Action.ASK_HUMAN),
        ("cascade_band4", 0.9, "llm", True, Action.ASK_HUMAN),
        ("cascade_band4", 0.5, "llm", True, Action.ASK_MODEL),
        ("cascade_band4", 0.5, "model", False, Action.ASK_HUMAN),
        ("gate_tier", 0.9, "llm", True, Action.ASK_MODEL),
        ("gate_tier", 0.3, "model", False, Action.PROCEED),
    ],
)
def test_the_cascades(policy: str, eps: float, source: str, same: bool, expected: Action) -> None:
    decision = make_policy(_settings(policy, 0.2), Tables()).decide(
        _state(),
        _step(eps, source=source, same=same),  # type: ignore[arg-type]
    )
    assert decision.action == expected, decision.reason


def test_commit_rules_of_the_policies() -> None:
    tables = Tables()
    assert make_policy(_settings("marginal_tier", 0.1), tables).tier_commit == "lower_error"  # type: ignore[attr-defined]
    for name in ("cascade_verify", "cascade_band2", "cascade_band4", "gate_tier"):
        assert make_policy(_settings(name, 0.1), tables).tier_commit == "tier"  # type: ignore[attr-defined]


def test_rates_must_sum_to_one() -> None:
    with pytest.raises(ValueError):
        TierRates(
            fix=0.5,
            same_wrong=0.3,
            other_wrong=0.3,
            same_right=0.9,
            differs_right=0.05,
            breaks=0.05,
        )


def test_a_config_with_a_tier_maps_into_the_run_settings() -> None:
    cfg = ExperimentConfig.model_validate(
        {
            "run_id": "t",
            "llm": {"tier": {"backend": "mock"}},
            "control": {"costs": {"ask_model": 0.05}},
            "risk": {"tier_effects": EFFECTS.model_dump()},
        }
    )
    settings = cfg.to_run_settings()
    assert settings.costs.ask_model == 0.05 and settings.tier_effects == EFFECTS
    dumped = yaml.safe_load(cfg.to_yaml())
    assert dumped["llm"]["tier"]["backend"] == "mock"
    assert ExperimentConfig.model_validate(dumped) == cfg


def test_a_config_without_a_tier_dumps_no_tier_keys() -> None:
    text = ExperimentConfig.model_validate({"run_id": "t"}).to_yaml()
    for key in ("tier", "ask_model", "tier_effects"):
        assert key not in text
    assert RiskConfig().tier_effects is None


def test_the_stored_finqa_suite_reads_and_dumps_as_before() -> None:
    results = Path(os.environ.get("UCAGENT_RESULTS_DIR", ROOT / "results"))
    stored = results / "fx_finqa2_confagree" / "suite.yaml"
    if not stored.exists():
        pytest.skip("the recorded suite is not here")
    from ucagent.experiments.suite import SuiteConfig

    data = yaml.safe_load(stored.read_text(encoding="utf-8"))
    again = SuiteConfig.model_validate(data).model_dump(mode="json")
    assert yaml.safe_load(yaml.safe_dump(again)) == data


def test_rates_off_by_more_than_rounding_are_refused() -> None:
    with pytest.raises(ValueError):
        TierRates(
            fix=0.5,
            same_wrong=0.3,
            other_wrong=0.2 + 1e-7,
            same_right=0.9,
            differs_right=0.05,
            breaks=0.05,
        )


def test_posteriors_stay_probabilities_at_the_edges() -> None:
    nearly = TierRates(
        fix=0.0,
        same_wrong=1.0 - 1e-10,
        other_wrong=1e-10,
        same_right=1.0 - 1e-10,
        differs_right=0.0,
        breaks=1e-10,
    )
    for p in (0.0, 1e-12, 0.5, 1.0 - 1e-12, 1.0):
        out = tier_outcome(p, nearly)
        for value in (out.p_same, out.eps_same, out.eps_tier, out.eps_agent):
            assert 0.0 <= value <= 1.0
