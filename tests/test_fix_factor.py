"""The opt-in fix factor (``risk.fix_factor``): defaults unchanged, the formulas with it, the
validation, the tables, the controller's recorded numbers and the reading of a resample."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import yaml

import ucagent.core.control  # noqa: F401
from ucagent.core.control.base import make_policy
from ucagent.core.graph.runtime import CostTable, RunSettings, init_state
from ucagent.core.protocols import Instance
from ucagent.core.records import StepRecord
from ucagent.core.risk.effects import ask_effect, candidate_effects, resample_effect
from ucagent.core.risk.propagation import project
from ucagent.core.tables import Tables
from ucagent.experiments.config import ExperimentConfig, RiskConfig
from ucagent.experiments.runner import build_tables

ROOT = Path(__file__).resolve().parents[1]
F = 18 / 37


def _settings(policy: str = "marginal", knob: float = 0.1) -> RunSettings:
    return RunSettings(
        policy=policy,
        knob=knob,
        K=5,
        K_prime=10,
        alpha=0.2,
        costs=CostTable(ask_human=1.0, escalate=10.0, llm_call=0.01, resample=0.0),
    )


def _step(eps: float = 0.3, G: float = 0.853, u: float = 0.4) -> StepRecord:
    return StepRecord(
        step=1, attempt=0, context="", answer="a", u=u, entropy=u, eps=eps, w=1.0, G=G, n_samples=5
    )


def _state(settings: RunSettings) -> dict:
    instance = Instance(instance_id="i", split="test", index=0, question="q", n_steps=2)
    return init_state(instance, settings)


def test_the_default_configuration_dumps_without_the_new_key() -> None:
    cfg = ExperimentConfig.model_validate({"run_id": "t"})
    assert "fix_factor" not in cfg.model_dump()["risk"]
    assert "fix_factor" not in cfg.to_yaml()
    assert set(RiskConfig().model_dump()) == {"propagation", "influence", "influence_estimator"}
    with_f = ExperimentConfig.model_validate({"run_id": "t", "risk": {"fix_factor": {"2:1": F}}})
    assert with_f.model_dump()["risk"]["fix_factor"] == {"2:1": F}


def test_a_stored_suite_reads_and_dumps_as_before() -> None:
    results = Path(os.environ.get("UCAGENT_RESULTS_DIR", ROOT / "results"))
    stored = results / "fx_musique_confirm2d_confagree" / "suite.yaml"
    if not stored.exists():
        pytest.skip("the recorded suite is not here")
    from ucagent.experiments.suite import SuiteConfig

    data = yaml.safe_load(stored.read_text(encoding="utf-8"))
    again = SuiteConfig.model_validate(data).model_dump(mode="json")
    assert yaml.safe_load(yaml.safe_dump(again)) == data


@pytest.mark.parametrize(
    "bad",
    [{"3:4": 0.5}, {"x": 0.5}, {"0:0": 0.5}, {"2:1": 1.5}, {"2:1": -0.1}, {121: 0.5}],
)
def test_the_validation_refuses_bad_positions_and_factors(bad: dict) -> None:
    with pytest.raises(ValueError):
        RiskConfig.model_validate({"fix_factor": bad})


def test_an_unquoted_key_in_yaml_is_refused() -> None:
    loaded = yaml.safe_load("fix_factor: {2:1: 0.5}")  # YAML 1.1 reads 2:1 as 121
    with pytest.raises(ValueError):
        RiskConfig.model_validate(loaded)
    assert RiskConfig.model_validate(yaml.safe_load('fix_factor: {"2:1": 0.5}')).fix_factor


def test_build_tables_reads_the_factor() -> None:
    plain = build_tables(ExperimentConfig.model_validate({"run_id": "t"}))
    assert plain.fix_factor == {} and plain.fix(2, 1) is None
    tables = build_tables(
        ExperimentConfig.model_validate({"run_id": "t", "risk": {"fix_factor": {"2:1": F}}})
    )
    assert tables.fix(2, 1) == F and tables.fix(2, 2) is None


def test_without_a_factor_the_deltas_are_the_old_expressions() -> None:
    settings = _settings()
    step = _step()
    old = project(1.0, step.eps, step.w, step.G) - project(1.0, settings.p_h, step.w, step.G)
    assert ask_effect(step, 1.0, settings).delta == old  # bit for bit
    tables = Tables(resample_effect={(10, 0): 0.1}, resample_bucket_edges=[0.0, 1.0])
    effect = resample_effect(step, _state(settings), settings, tables)
    assert effect is not None
    ehat = tables.ehat_r(step.u, 10)
    assert ehat is not None
    assert effect.delta == project(1.0, step.eps, 1.0, step.G) - project(1.0, ehat, 1.0, step.G)


def test_with_a_factor_it_replaces_w_g() -> None:
    settings = _settings()
    step = _step(eps=0.3)
    ask = ask_effect(step, 0.9, settings, F)
    assert ask.delta == pytest.approx(0.9 * F * (0.3 - settings.p_h))
    assert ask.projection == pytest.approx(project(0.9, 0.3, 1.0, 0.853) - ask.delta)
    assert ask.committed_projection == project(0.9, settings.p_h, 1.0, 1.0)  # unchanged
    tables = Tables(
        resample_effect={(10, 0): 0.1}, resample_bucket_edges=[0.0, 1.0], fix_factor={(2, 1): F}
    )
    state = _state(settings)
    res = resample_effect(step, state, settings, tables)
    assert res is not None and res.delta == pytest.approx(state["survival"] * F * (0.3 - 0.1))
    names = {e.action.value: e for e in candidate_effects(step, state, settings, tables)}
    assert names["ask_human"].delta == pytest.approx(state["survival"] * F * 0.3)
    assert names["escalate"].delta == pytest.approx(project(1.0, 0.3, 1.0, 0.853) - settings.p_e)


def test_the_projection_is_clipped_when_the_factor_exceeds_w_g() -> None:
    step = StepRecord(
        step=1,
        attempt=0,
        context="",
        answer="a",
        u=0.4,
        entropy=0.4,
        eps=0.9,
        w=0.1,
        G=0.2,
        n_samples=5,
    )
    assert ask_effect(step, 1.0, _settings(), 1.0).projection == 0.0


def test_the_controller_records_the_factor_only_when_given() -> None:
    settings = _settings()
    step = _step()
    plain = make_policy(settings, Tables()).decide(_state(settings), step)
    assert "F" not in plain.numbers
    tables = Tables(fix_factor={(2, 1): F})
    fixed = make_policy(settings, tables).decide(_state(settings), step)
    assert fixed.numbers["F"] == F
    assert fixed.numbers["delta_ask_human"] == pytest.approx(F * step.eps)


def test_rule_actions_reads_a_resample_with_the_factor() -> None:
    spec = importlib.util.spec_from_file_location(
        "rule_actions", ROOT / "scripts" / "rule_actions.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    plain = {"S_prev": 1.0, "G": 0.8, "w": 1.0, "eps": 0.3, "delta_resample": 0.8 * 0.2}
    assert mod.expected_after(plain) == pytest.approx(0.1)
    fixed = {**plain, "F": F, "delta_resample": F * 0.2}
    assert mod.expected_after(fixed) == pytest.approx(0.1)
