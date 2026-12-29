"""``scripts/tier_cascade.py`` without model calls: the effect table, selection, the bootstrap."""

from __future__ import annotations

import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("UCAGENT_RESULTS_DIR", ROOT / "results"))


def _module():
    spec = importlib.util.spec_from_file_location("tier_cascade", ROOT / "scripts/tier_cascade.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tc = _module()


def test_the_effect_table_is_the_dirichlet_posterior_mean() -> None:
    counts = {
        "wrong_agree": Counter(fix=9, same_wrong=29, other_wrong=2),
        "right_agree": Counter(same_right=40),
        "wrong_disagree": Counter(fix=53, same_wrong=20, other_wrong=20),
        "right_disagree": Counter(same_right=36, differs_right=1, breaks=3),
    }
    table = tc.effect_table(counts)
    assert table["agree"]["fix"] == pytest.approx(9.5 / 41.5)
    assert table["agree"]["breaks"] == pytest.approx(0.5 / 41.5)
    assert table["disagree"]["same_wrong"] == pytest.approx(20.5 / 94.5)
    assert table["disagree"]["breaks"] == pytest.approx(3.5 / 41.5)
    for rates in table.values():
        assert rates["fix"] + rates["same_wrong"] + rates["other_wrong"] == pytest.approx(1.0)
        assert rates["same_right"] + rates["differs_right"] + rates["breaks"] == pytest.approx(1.0)


def test_the_pilot_records_give_the_registered_counts() -> None:
    path = RESULTS / "tier_pilot/records.jsonl"
    if not path.exists():
        pytest.skip("the tier pilot's records are not here")
    counts = tc.pilot_counts(path)
    assert counts["wrong_agree"] == Counter(fix=9, same_wrong=29, other_wrong=2)
    assert counts["wrong_disagree"] == Counter(fix=53, same_wrong=20, other_wrong=20)
    assert counts["right_disagree"] == Counter(same_right=36, differs_right=1, breaks=3)
    assert counts["right_agree"] == Counter(same_right=40)


def test_selection_reproduces_the_recorded_gate() -> None:
    suite = RESULTS / "fx_finqa2_confagree"
    if not (suite / "manifest.csv").exists():
        pytest.skip("the recorded FinQA suite is not here")
    sel = tc.select_on_calibration(suite, "per_step_eps", 0.10)
    assert sel["feasible"] and sel["knob"] == pytest.approx(0.38) and sel["calib_errors"] == 9


def test_the_paired_bootstrap_on_a_toy() -> None:
    a = pd.Series({"q1": 1.0, "q2": 2.0, "q3": 3.0, "q4": 4.0})
    b = pd.Series({"q1": 0.0, "q2": 1.0, "q3": 2.0, "q4": 3.0})
    mean, lo, hi = tc.paired_bootstrap(a, b, {"q1": "p", "q2": "p", "q3": "r", "q4": "s"})
    assert mean == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_the_bound_of_the_held_out_error() -> None:
    assert tc.bound(0.10, 200) == pytest.approx(0.1424, abs=1e-4)
    assert tc.bound(0.05, 200) == pytest.approx(0.0808, abs=1e-4)


def test_the_configs_carry_the_table(tmp_path: Path) -> None:
    if not (RESULTS / "tier_pilot/records.jsonl").exists():
        pytest.skip("the tier pilot's records are not here")
    old = Path.cwd()
    try:
        os.chdir(RESULTS.parent)
        paths = tc.write_configs(tmp_path)
        assert {p.name for p in paths} == {
            "tier_finqa2_identity.yaml",
            "tier_finqa2_calib.yaml",
            "tier_finqa2_p001_calib.yaml",
            "tier_finqa2_p02_calib.yaml",
        }
        assert tc.check_configs(tmp_path) == []
    finally:
        os.chdir(old)


def test_sweep_suites_reuse_the_registered_prices() -> None:
    assert tc.sweep_suite(0.05) == "tier_finqa2_calib"
    assert tc.sweep_suite(0.01) == "tier_finqa2_p001_calib"
    assert tc.sweep_suite(0.2) == "tier_finqa2_p02_calib"
    assert tc.sweep_suite(0.002) == "tier_finqa2_sw0p002_calib"
    assert tc.sweep_suite(0.5) == "tier_finqa2_sw0p5_calib"
    assert len({tc.sweep_suite(p) for p in tc.SWEEP}) == len(tc.SWEEP)


def test_the_learn_then_test_choice_on_a_toy() -> None:
    knobs, grid = [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]
    # at 0.05 with 200 questions the test allows five errors
    assert tc.ltt_choice(knobs, [0, 5, 30], 200, 0.05, grid) == 1
    assert tc.ltt_choice(knobs, [0, 6, 30], 200, 0.05, grid) == 0
    # the walk stops at the first failure, although a later knob has fewer errors
    assert tc.ltt_choice(knobs, [0, 6, 2], 200, 0.05, grid) == 0
    assert tc.ltt_choice(knobs, [6, 0, 0], 200, 0.05, grid) is None


def test_the_sweep_configs(tmp_path: Path) -> None:
    if not (RESULTS / "tier_pilot/records.jsonl").exists():
        pytest.skip("the tier pilot's records are not here")
    import yaml

    old = Path.cwd()
    try:
        os.chdir(RESULTS.parent)
        paths = tc.write_sweep_configs(tmp_path)
    finally:
        os.chdir(old)
    names = {p.name for p in paths}
    assert "tier_finqa2_band4_calib.yaml" in names and len(names) == len(tc.SWEEP) - 3 + 1
    for path in paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["splits"] == ["calib"] and data["fit_artifact"] is False
        price = data["base"]["control"]["costs"]["ask_model"]
        if "band4" in path.name:
            assert list(data["policies"]) == ["cascade_band4"] and price == 0.05
        else:
            assert list(data["policies"]) == ["marginal_tier"]
            assert tc.sweep_suite(price) == data["suite_id"]
