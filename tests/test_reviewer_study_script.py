"""``scripts/reviewer_study.py`` end to end on the mock: configs, selection, test runs, report."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from ucagent.experiments.suite import SuiteConfig, run_suite

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location(
        "reviewer_study", ROOT / "scripts/reviewer_study.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rs = _module()


def test_the_registered_design() -> None:
    study = rs.STUDY
    assert [b.key for b in study.benches] == ["musique", "twowiki", "twowiki2", "finqa"]
    assert [v.label for v in study.variants("1")] == [
        "m00",
        "m10",
        "m20",
        "m30",
        "m20s1",
        "m20s2",
        "m20s3",
        "m20s4",
    ]
    assert [v.label for v in study.variants("2")] == [
        "m10",
        "m20",
        "m30",
        "m20s1",
        "m20s2",
        "m20s3",
        "m20s4",
        "m20r50",
    ]
    assert [v.label for v in study.variants("b")] == ["m20b00", "m20b10", "m20b40"]
    assert study.draw_labels() == ["m20", "m20s1", "m20s2", "m20s3", "m20s4"]
    # the one-review arms are told nothing about the reviewer; a draw is never a belief
    draw = study.var("2", "m20s3")
    assert draw.overrides("1") == {"oracle": {"reviewer": {"miss": 0.2, "seed": 3}}}
    assert draw.overrides("2")["risk"] == {"reviewer": {"miss": 0.2}}
    again = study.var("2", "m20r50")
    assert again.overrides("2") == {
        "oracle": {"reviewer": {"miss": 0.2, "repeat_miss": 0.5}},
        "risk": {"reviewer": {"miss": 0.2, "repeat_miss": 0.5}},
    }
    assert study.var("b", "m20b40").overrides("b") == {
        "oracle": {"reviewer": {"miss": 0.2}},
        "risk": {"reviewer": {"miss": 0.4}},
    }


def test_the_calibration_configs_keep_the_recorded_base() -> None:
    study = rs.STUDY
    for bench in study.benches:
        recorded = rs.recorded_config(bench)
        for kind in ("1", "2", "b"):
            data = rs.calibration_config(study, bench, kind)
            suite = SuiteConfig.model_validate(data)  # the keys are known to the config models
            assert data["fit_artifact"] is False and data["splits"] == ["calib"]
            assert data["base"]["task"] == recorded["base"]["task"]
            assert data["base"]["llm"] == recorded["base"]["llm"]
            assert data["base"]["control"] == recorded["base"]["control"]
            assert data["base"]["limits"] == recorded["base"]["limits"]
            assert data["base"]["limits"]["max_llm_calls"] < 116250  # below the counter
            assert data["base"]["uq"]["artifact"].endswith(f"{bench.recorded}/artifacts/seed0.json")
            assert [v.label for v in suite.variants] == [v.label for v in study.variants(kind)]
            assert all(p["knob"] == 0.0 and p["label"] == "k0" for p in data["extra_points"])
        one = rs.calibration_config(study, bench, "1")
        assert one["policies"]["per_step_eps"] == recorded["policies"]["per_step_eps"]
        assert one["policies"]["marginal_review1"] == recorded["policies"]["marginal"]
        assert one["policies"]["random_ask"] == recorded["policies"]["random_ask"]
        assert {p["policy"] for p in one["extra_points"]} == {"per_step_eps", "marginal_review1"}
        two = rs.calibration_config(study, bench, "2")
        assert set(two["policies"]) == set(rs.TWO)
        assert {p["policy"] for p in two["extra_points"]} == set(rs.TWO)
        identity = rs.identity_config(study, bench)
        assert identity["policies"] == recorded["policies"] and "variants" not in identity


def _recorded(tmp_path: Path) -> Path:
    """A small 'recorded' suite on the synthetic chain, with a fitted artifact."""
    grid = {"kind": "linear", "min": 0.1, "max": 0.5, "points": 3}
    data = {
        "kind": "suite",
        "suite_id": "rec_syn",
        "base": {
            "run_id": "rec_syn",
            "task": {
                "n_steps": 2,
                "ambiguity": 0.8,
                "n_instances": {"train": 40, "calib": 40, "test": 40},
            },
            "llm": {"K": 3, "K_prime": 6},
            "control": {"alpha": 0.2},
            "limits": {"max_concurrency": 2},
        },
        "policies": {
            "none": None,
            "per_step_eps": dict(grid),
            "marginal": dict(grid),
            "random_ask": {"kind": "linear", "min": 0.0, "max": 1.0, "points": 3},
        },
        "seeds": [0],
        "splits": ["calib", "test"],
    }
    path = tmp_path / "configs" / "rec_syn.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    run_suite(SuiteConfig.from_yaml(path), workers=2, results_dir=tmp_path / "results")
    return path


def test_the_study_end_to_end_on_the_mock(tmp_path, monkeypatch) -> None:
    config = _recorded(tmp_path)
    results = tmp_path / "results"
    study = rs.Study(
        benches=(rs.Bench("syn", "Synthetic chain", str(config), "rec_syn", "synthetic_chain"),),
        results=results,
        configs=tmp_path / "configs",
        out=results / "reviewer_study",
        rates=(0.3, 0.6),
        primary=0.3,
        draws=(0, 1),
        targets=(0.3, 0.1),
        cost_target=0.3,
        reach_target=0.1,
        beliefs=(0.0, 0.6),
        resamples=20,
        bootstrap=100,
        replay_check=False,
    )
    bench = study.benches[0]
    written = rs.write_configs(study)
    assert rs.check_configs(study) == []
    assert {p.name for p in written} == {
        "rvid_syn.yaml",
        "rv1_syn_calib.yaml",
        "rv2_syn_calib.yaml",
        "rvb_syn_calib.yaml",
    }

    reached = rs.states(study)
    assert reached["holds"] is True
    assert reached["benchmarks"]["syn"]["calib"]["questions"] == 40

    for kind in ("1", "2", "b"):
        path = study.configs / f"{study.suite(bench, kind)}.yaml"
        run_suite(SuiteConfig.from_yaml(path), workers=2, results_dir=results)

    identity = rs.t0(study)
    assert identity["holds"] is True
    assert identity["benchmarks"]["syn"]["perfect_reviewer"]["runs_compared"] == 6

    chosen = rs.write_selection(study)
    assert all(c["runs"] > 0 for c in chosen)
    assert len(chosen) == 2 * (4 * 3 + 4 * 5 + 2 * 1)  # targets x (reviewers x arms) per suite
    test_path = study.configs / "rv_syn_test.yaml"
    test_data = yaml.safe_load(test_path.read_text())
    assert test_data["splits"] == ["test"] and test_data["policies"] == {}
    points = {(p["policy"], p["label"], p["knob"]) for p in test_data["extra_points"]}
    assert len(points) == len(test_data["extra_points"])
    assert {("random_ask", v.label, 0.0) for v in study.variants("1")} <= points
    for point in test_data["extra_points"]:
        told = "risk" in point["overrides"]
        assert told == (point["policy"] in rs.TWO)
    run_suite(SuiteConfig.from_yaml(test_path), workers=2, results_dir=results)

    out = rs.readout(study)
    text = rs.report(study, out)
    assert (study.out / "readout.json").exists() and (study.out / "report.md").exists()
    assert "## Synthetic chain" in text and "| m30 |" in text
    assert list(out["predictions"]) == [f"R{k}" for k in range(1, 14)]
    assert list(out["claims"]) == ["claim1", "claim2", "claim3"]
    verdicts = {v["verdict"] for v in out["predictions"].values()}
    assert verdicts <= {"holds", "fails", "not evaluated"}
    assert out["predictions"]["R1"]["verdict"] == "holds"
    b = out["benchmarks"]["syn"]
    # the reviewer who never misses leaves no wrong answer where every step is reviewed
    perfect = b["reviewer"]["m00"]
    assert perfect["misses"] == 0 and perfect["calib_errors"] == 0
    assert perfect["test_errors_all_reviewed"] == 0
    # a fallible one misses about its rate, and more at the higher rate
    low, high = b["reviewer"]["m30"], b["reviewer"]["m60"]
    assert 0 < low["misses"] <= high["misses"] and low["calib_errors"] <= high["calib_errors"]
    assert low["share"] == pytest.approx(0.3, abs=0.25)
    # believing the reviewer perfect, the controller never asks for a second review
    zero = [r for r in b["sensitivity"]["belief"] if r["belief"] == 0.0]
    assert zero and all(r["second_reviews_on_calibration"] == 0 for r in zero)
    # the checks made after the report: the draws at the set rate, R11's cells by direction
    after = rs.checks(study)
    shares = after["draws"]["syn"]
    assert shares["steps"] == 160 and set(shares["share_below_primary_rate"]) == {"0", "1"}
    assert all(0.15 < v < 0.45 for v in shares["share_below_primary_rate"].values())
    counted = sum(sum(cell.values()) for cell in after["r11_by_target"].values())
    assert counted == out["predictions"]["R11"]["cells"]
    # the paper's table and numbers are written from the readout
    numbers = rs.paper(study, tmp_path / "tables")
    table = (tmp_path / "tables" / "table_reviewer.tex").read_text()
    assert table.startswith("% written by scripts/reviewer_study.py --paper")
    assert table.count("\\\\") == 2 + len(study.benches) and "Synthetic chain" in table
    assert numbers["predictions"]["all"] == 13
    assert numbers["runs"]["test"] == len(test_data["extra_points"])
    for cell in out["cells"]:
        if cell.get("feasible") and "test_cost" in cell:
            assert cell["n_test"] == 40 and 0.0 <= cell["test_error"] <= 1.0
            if cell["policy"] in rs.ONE:
                assert cell["test_second"] == 0.0
