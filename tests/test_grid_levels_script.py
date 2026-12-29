"""``scripts/grid_levels.py``: thresholds at every value, and a selection a grid passed over."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("grid_levels", ROOT / "scripts/grid_levels.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gl = _module()


def table(settings: dict[float, tuple[float, int]]) -> pd.DataFrame:
    """Settings as ``{knob: (cost, wrong answers of 200)}``."""
    rows = [{"knob": k, "n": 200, "cost": c, "wrong": w} for k, (c, w) in settings.items()]
    return pd.DataFrame(rows).set_index("knob").sort_index()


def test_one_threshold_checks_everything_and_one_lies_just_above_each_value():
    got = gl.thresholds([0.08, 0.03, 0.03, 0.0])
    assert got[0] < 0
    assert got[1:] == pytest.approx([0.03, 0.08], abs=1e-8)
    assert all(t > v for t, v in zip(got[1:], [0.03, 0.08], strict=True))


def test_the_fitted_errors_are_read_before_a_check_overwrites_them(tmp_path: Path):
    steps = [{"eps": 0.1, "source": "llm"}, {"eps": 0.0, "source": "human"}]
    actions = [{"numbers": {}}, {"numbers": {"eps": 0.4}}]
    run = tmp_path / "run.parquet"
    pd.DataFrame(
        {"steps_json": [json.dumps(steps)], "interventions_json": [json.dumps(actions)]}
    ).to_parquet(run)
    pd.DataFrame({"policy": ["per_step_eps"], "path": [str(run)]}).to_csv(
        tmp_path / "manifest.csv", index=False
    )
    assert gl.fitted_errors(tmp_path) == {0.1, 0.4}


# A gate whose fitted error takes the values 0.03, 0.081 and 0.099. A threshold of 0.08 checks the
# last two, one of 0.10 checks neither, and nothing in the grid checks 0.099 alone.
FINE = {-1e-6: (2.1, 0), 0.03 + 1e-9: (1.2, 5), 0.081 + 1e-9: (0.8, 13), 0.099 + 1e-9: (0.6, 16)}
GRID = {0.02: (2.1, 0), 0.04: (1.2, 5), 0.06: (1.2, 5), 0.08: (1.2, 5), 0.10: (0.6, 16)}


def test_a_setting_the_grid_passes_over_is_found():
    fine = {"calib": table(FINE), "test": table(FINE)}
    got = gl.compare({"calib": table(GRID)}, fine, 0.1)  # 14 wrong answers are allowed
    assert got["moves"]
    assert got["registered"]["test_cost"] == 1.2
    assert got["fine"]["test_cost"] == 0.8
    assert got["fine"]["calib_errors"] == 13


def test_a_selection_that_does_the_same_does_not_move():
    fine = {"calib": table(FINE), "test": table(FINE)}
    assert not gl.compare({"calib": table(GRID)}, fine, 0.05)["moves"]


def test_the_walk_stops_at_the_first_failure():
    assert gl.select(table({0.1: (2.0, 3), 0.2: (1.5, 15), 0.3: (1.0, 2)}), 0.1) == 0.1
    assert gl.select(table({0.1: (2.0, 15)}), 0.1) is None


def test_a_replay_that_does_not_repeat_the_recorded_run_is_an_error():
    fine = {"calib": table(FINE), "test": table(FINE)}
    wrong = GRID | {0.08: (1.2, 6)}
    with pytest.raises(ValueError, match="does not repeat"):
        gl.compare({"calib": table(wrong)}, fine, 0.1)


def test_a_threshold_on_a_value_lets_that_step_pass():
    # The gate checks above its threshold, so 0.4 on the value 0.4 does what the replay just above
    # 0.4 does. Rounding can also leave a threshold a hair below its value, which checks the step.
    fine = {-1e-6: (2.1, 0), 0.07 + 1e-9: (0.5, 5), 0.4 + 1e-9: (0.2, 9)}
    both = {"calib": table(fine), "test": table(fine)}
    on, below = {0.38: (0.5, 5), 0.4: (0.2, 9)}, {0.38: (0.5, 5), 0.39999999999999997: (0.5, 5)}
    assert gl.compare({"calib": table(on)}, both, 0.1)["registered"]["test_cost"] == 0.2
    assert gl.compare({"calib": table(below)}, both, 0.1)["registered"]["test_cost"] == 0.5
