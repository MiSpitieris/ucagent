"""``scripts/gate_rule_checks.py`` on toy trajectories (no model call, no recorded run)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from ucagent.core.records import Action, Intervention, Trajectory

ROOT = Path(__file__).resolve().parents[1]


def _module():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "gate_rule_checks", ROOT / "scripts/gate_rule_checks.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


grc = _module()


def _trajectory(iid: str, actions: list[tuple[int, int, Action]], right: bool) -> Trajectory:
    return Trajectory(
        run_id="r",
        instance_id=iid,
        split="calib",
        seed=0,
        n_steps=2,
        policy="p",
        knob=0.1,
        estimator="e",
        K=5,
        K_prime=10,
        steps=[],
        interventions=[Intervention(step=s, attempt=a, action=act) for s, a, act in actions],
        final_answer="x",
        final_correct=right,
        escalated=False,
        total_cost=0.0,
        fixed_cost=0.0,
        llm_calls=0,
        u_final=None,
        risk_naive_final=0.0,
        risk_weighted_final=0.0,
        survival_final=1.0,
    )


GATE = [
    _trajectory("a", [(1, 0, Action.ASK_HUMAN), (2, 0, Action.PROCEED)], True),
    _trajectory("b", [(1, 0, Action.PROCEED), (2, 0, Action.ASK_HUMAN)], True),
    _trajectory("c", [(1, 0, Action.PROCEED), (2, 0, Action.PROCEED)], False),
]
RULE = [
    _trajectory("a", [(1, 0, Action.ASK_HUMAN), (2, 0, Action.PROCEED)], True),
    _trajectory(
        "b",
        [(1, 0, Action.PROCEED), (2, 0, Action.BACKTRACK), (1, 1, Action.ASK_HUMAN)],
        True,
    ),
    _trajectory("c", [(1, 0, Action.ASK_HUMAN), (2, 0, Action.PROCEED)], True),
]


def test_spend_counts_checks_by_position_and_the_other_actions() -> None:
    assert grc.spend(GATE) == {"checks_first": 1, "checks_later": 1, "errors": 1}
    assert grc.spend(RULE) == {"checks_first": 3, "backtrack": 1, "errors": 0}


def test_first_step_decisions_are_compared_at_the_first_round_only() -> None:
    # question b: the rule's check at step 1 comes after a backtrack, in its second round there
    assert grc.compare(GATE, RULE) == {"both": 1, "gate only": 0, "rule only": 1, "neither": 1}


def test_the_latex_table_has_one_row_per_benchmark() -> None:
    row = {
        "label": "MuSiQue",
        "n": 3,
        "lengths": {2: 3},
        "gate": {"knob": 0.1, **grc.spend(GATE)},
        "rule": {"knob": 0.1, **grc.spend(RULE)},
        "first_step": grc.compare(GATE, RULE),
    }
    text = grc.latex([row])
    assert "MuSiQue & 3 & 1 & 1 & 3 & 0 & 1 & 2 \\\\" in text
    assert text.startswith("% written by scripts/gate_rule_checks.py")
