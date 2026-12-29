"""What the registered grids of settings pass over, and what that changes (no model call).

Usage, from a checkout with the benchmark data, the run records and the reply cache::

    python scripts/grid_levels.py --configs build/grid_levels
    ls build/grid_levels/*.yaml | UCAGENT_MAX_LLM_CALLS=1 xargs -P 8 -I{} \
        ucagent suite -c {} --workers 3 --results-dir build/grid_levels/results
    python scripts/grid_levels.py --report build/grid_levels/results \
        --out docs/paper_supplement/grid_levels.json

The calibrated gate checks a step whose fitted error lies above a threshold, and the registered
grids move that threshold in steps of 0.02. The fitted error takes only 3 to 18 values per
score, so one step of a grid can pass over a value, and with it over a setting that would have
passed calibration. The replays here give the gate every value, with the exact reviewer and with
the five drawn experts who miss one wrong answer in five, and random review 51 settings instead
of 11. Learn-then-Test then selects as in the paper.

Every replay reads the saved replies. A limit of one call lies below every recorded counter, so a
prompt the cache lacks stops a run instead of calling the model. The third 2Wiki split is left
out: some of its prompts were never asked.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ucagent.core.control.ltt import calibrate_knob

GATE, RANDOM = "per_step_eps", "random_ask"
SCORES = ("confagree", "verbalized", "entropy", "disagreement")
MAIN = "confagree"
EXPERTS = ("m20", "m20s1", "m20s2", "m20s3", "m20s4")  # five drawn experts, miss rate 0.2
TARGETS = (0.2, 0.1, 0.05)
DELTA = 0.1
JUST_ABOVE = 1e-9  # a threshold at a value plus this checks the steps above the value only


@dataclass(frozen=True)
class Bench:
    """One test set: its label, its four recorded suites, its key in the reviewer study."""

    label: str
    suite: str
    review: str


BENCHES = (
    Bench("MuSiQue", "musique_confirm2d_{}", "musique"),
    Bench("2Wiki, split 1", "twowiki_{}", "twowiki"),
    Bench("2Wiki, split 2", "twowiki_split2_{}", "twowiki2"),
    Bench("FinQA", "finqa2_{}", "finqa"),
)


# --- the replays ------------------------------------------------------------------------------


def thresholds(values: Sequence[float]) -> list[float]:
    """One threshold just above every value, after one below zero that checks every step."""
    out = [-1e-6]
    for value in sorted(values):
        if value > 0 and value - out[-1] > 2 * JUST_ABOVE:
            out.append(value + JUST_ABOVE)
    return out


def fitted_errors(suite_dir: Path) -> set[float]:
    """Every value the fitted step error takes in a suite's recorded runs."""
    manifest = pd.read_csv(suite_dir / "manifest.csv")
    values: set[float] = set()
    for path in manifest.loc[manifest["policy"].isin(["none", GATE, RANDOM]), "path"]:
        runs = pd.read_parquet(path, columns=["steps_json", "interventions_json"])
        for steps, actions in zip(runs["steps_json"], runs["interventions_json"], strict=True):
            values |= {s["eps"] for s in json.loads(steps) if s["source"] == "llm"}
            values |= {a["numbers"]["eps"] for a in json.loads(actions) if "eps" in a["numbers"]}
    return values


def replay(
    suite_id: str,
    config: Path,
    artifact: Path,
    policy: str,
    knobs: Sequence[float],
    variants: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """A recorded suite with its own fitted maps, at the given settings of one policy."""
    base = yaml.safe_load(config.read_text(encoding="utf-8"))["base"]
    base["run_id"] = suite_id
    base.setdefault("uq", {})["artifact"] = str(artifact.resolve())
    base.setdefault("limits", {})["max_llm_calls"] = 1
    out: dict[str, Any] = {
        "kind": "suite",
        "suite_id": suite_id,
        "base": base,
        "policies": {"none": None},
        "seeds": [0],
        "splits": ["calib", "test"],
        "extra_points": [{"policy": policy, "label": "level", "knob": float(k)} for k in knobs],
        "fit_artifact": False,
    }
    if variants:
        out["variants"] = [dict(v) for v in variants]
    return out


def suites(results: Path, configs: Path) -> dict[str, dict[str, Any]]:
    """Every replay, by suite id."""
    out: dict[str, dict[str, Any]] = {}
    for bench in BENCHES:
        for score in SCORES:
            suite = bench.suite.format(score)
            every = thresholds(sorted(fitted_errors(results / suite)))
            artifact = results / suite / "artifacts/seed0.json"
            name = f"gl_gate_{suite}"
            out[name] = replay(name, configs / f"{suite}.yaml", artifact, GATE, every)
            if score != MAIN:
                continue
            name, shares = f"gl_random_{suite}", [k / 50 for k in range(51)]
            out[name] = replay(name, configs / f"{suite}.yaml", artifact, RANDOM, shares)
            name, config = f"gl_review_{bench.review}", configs / f"rv1_{bench.review}_calib.yaml"
            data = yaml.safe_load(config.read_text(encoding="utf-8"))
            fitted = results / Path(data["base"]["uq"]["artifact"]).relative_to("results")
            experts = [v for v in data["variants"] if v["label"] in EXPERTS]
            out[name] = replay(name, config, fitted, GATE, every, experts)
    return out


# --- the readout ------------------------------------------------------------------------------


def runs(suite_dir: Path, policy: str, variant: str | None = None) -> dict[str, pd.DataFrame]:
    """Per split, the cost and the wrong answers at every setting of one policy."""
    m = pd.read_csv(suite_dir / "manifest.csv")
    m = m[(m["policy"] == policy) & m["knob"].notna()]
    if variant is not None:
        m = m[m["variant"] == variant]
    m = m.assign(cost=m["total_cost"], wrong=(m["final_error"] * m["n"]).round().astype(int))
    return {
        str(split): g.drop_duplicates("knob").set_index("knob")[["n", "cost", "wrong"]].sort_index()
        for split, g in m.groupby("split")
    }


def select(calib: pd.DataFrame, alpha: float) -> float | None:
    """Learn-then-Test over the settings of ``calib``, from the one that checks most."""
    points = [(float(k), int(r["n"]), int(r["wrong"])) for k, r in calib.iterrows()]
    res = calibrate_knob("gate", points, alpha=alpha, delta=DELTA, pvalue="binomial", seed=0)
    return float(res.knob_star) if res.feasible and res.knob_star is not None else None


def same_setting(calib: pd.DataFrame, knob: float, recorded: Any) -> float:
    """The replayed setting that a registered threshold amounts to.

    The gate checks a step whose fitted error lies above the threshold, so a threshold between two
    values does what the replay just above the lower one does. A threshold on a value, up to
    rounding, can fall on either side of it, and the recorded run says on which. Raises if no such
    replay repeats the recorded calibration run.
    """
    near = [float(k) for k in calib.index if k <= knob + 2 * JUST_ABOVE][-2:]
    if len(near) == 2 and near[1] < knob - 2 * JUST_ABOVE:
        near = near[1:]
    for k in reversed(near):
        again = calib.loc[k]
        if abs(recorded["cost"] - again["cost"]) < 1e-9 and recorded["wrong"] == again["wrong"]:
            return k
    raise ValueError(f"the replay at {knob} does not repeat the recorded run")


def reading(fine: Mapping[str, pd.DataFrame], knob: float | None) -> dict[str, Any] | None:
    """A selection as calibration errors, test cost and test errors."""
    if knob is None:
        return None
    test, calib = fine["test"].loc[knob], fine["calib"].loc[knob]
    return {
        "knob": knob,
        "calib_errors": int(calib["wrong"]),
        "test_cost": round(float(test["cost"]), 4),
        "test_error": round(100 * float(test["wrong"]) / float(test["n"]), 2),
    }


def compare(
    registered: Mapping[str, pd.DataFrame], fine: Mapping[str, pd.DataFrame], alpha: float
) -> dict[str, Any]:
    """One selection on the registered settings and one on the fine ones, both read in ``fine``.

    Raises if a registered calibration run and the replay it amounts to disagree.
    """
    same = {
        float(str(knob)): same_setting(fine["calib"], float(str(knob)), row)
        for knob, row in registered["calib"].iterrows()
    }
    old, new = select(registered["calib"], alpha), select(fine["calib"], alpha)
    before = reading(fine, None if old is None else same[old])
    after = reading(fine, new)
    moves = (before is None) != (after is None) or (
        before is not None and after is not None and before["knob"] != after["knob"]
    )
    return {"target": alpha, "registered": before, "fine": after, "moves": moves}


def report(replays: Path, results: Path) -> dict[str, Any]:
    """Every selection on both sets of settings, and what they do to the paper's two savings."""
    study = json.loads((results / "reviewer_study/paper.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    savings: list[dict[str, Any]] = []
    for bench in BENCHES:
        main = bench.suite.format(MAIN)
        jobs = [
            ("gate", s, GATE, bench.suite.format(s), "gl_gate_" + bench.suite.format(s), None)
            for s in SCORES
        ]
        jobs.append(("random review", None, RANDOM, main, f"gl_random_{main}", None))
        jobs += [
            ("gate", MAIN, GATE, f"rv1_{bench.review}_calib", f"gl_review_{bench.review}", e)
            for e in EXPERTS
        ]
        here = []
        for name, score, policy, recorded, suite_id, expert in jobs:
            registered = runs(results / recorded, policy, expert)
            fine = runs(replays / suite_id, policy, expert)
            head = {"bench": bench.label, "policy": name, "score": score, "expert": expert}
            here += [head | compare(registered, fine, alpha) for alpha in TARGETS]
        rows += here
        controller = study["benchmarks"][bench.review]["controller_cost_by_draw"]
        savings.append({"bench": bench.label} | saving(here, controller))
    return {"rows": rows, "savings": savings}


def saving(
    rows: Sequence[Mapping[str, Any]], controller: Sequence[float], alpha: float = 0.1
) -> dict[str, Any]:
    """The paper's savings at ``alpha`` on one test set, in per cent, with both sets of settings.

    The gate against random review with an exact reviewer, and the two-check controller, as
    recorded, against the one-check gate, over the experts for whom the gate has a selection.
    """
    out: dict[str, Any] = {}
    for grid in ("registered", "fine"):
        cost = {
            (r["policy"], r["expert"]): r[grid]["test_cost"]
            for r in rows
            if r["target"] == alpha and r["score"] in (MAIN, None) and r[grid] is not None
        }
        both = [
            (cost[("gate", e)], c)
            for e, c in zip(EXPERTS, controller, strict=True)
            if ("gate", e) in cost
        ]
        gate, rule = sum(g for g, _ in both) / len(both), sum(c for _, c in both) / len(both)
        out[grid] = {
            "gate_below_random": round(
                100 * (1 - cost[("gate", None)] / cost[("random review", None)]), 1
            ),
            "one_check_gate": round(gate, 4),
            "two_check_controller": round(rule, 4),
            "controller_below_gate": round(100 * (1 - rule / gate), 1),
            "experts": len(both),
        }
    return out


def show(data: Mapping[str, Any]) -> str:
    """The selections that move, then the savings, as text."""

    def cell(x: Mapping[str, Any] | None) -> str:
        if x is None:
            return "nothing selected"
        return f"cost {x['test_cost']:.2f}, {x['test_error']:.1f} % wrong"

    moved = [r for r in data["rows"] if r["moves"]]
    lines = [f"{len(moved)} of {len(data['rows'])} selections move:"]
    for r in moved:
        who = f"{r['bench']}, {r['policy']}, {r['score'] or '-'}, {r['expert'] or 'exact reviewer'}"
        lines.append(f"  {who}, target {r['target']}: {cell(r['registered'])} -> {cell(r['fine'])}")
    lines.append("savings at the 0.1 target, registered settings -> every value:")
    for s in data["savings"]:
        a, b = s["registered"], s["fine"]
        lines.append(
            f"  {s['bench']}: gate below random review by {a['gate_below_random']} -> "
            f"{b['gate_below_random']} %; two-check controller below the one-check gate by "
            f"{a['controller_below_gate']} -> {b['controller_below_gate']} %, "
            f"over {a['experts']} experts"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--results", type=Path, default=Path("results"), help="the recorded suites")
    ap.add_argument("--configs-dir", type=Path, default=Path("configs"))
    ap.add_argument("--configs", type=Path, help="write the replay suites into this folder")
    ap.add_argument("--report", type=Path, help="read the replays in this folder")
    ap.add_argument("--out", type=Path, help="also write the report as JSON")
    args = ap.parse_args(argv)
    if args.configs:
        args.configs.mkdir(parents=True, exist_ok=True)
        written = suites(args.results, args.configs_dir)
        for suite_id, data in written.items():
            text = yaml.safe_dump(data, sort_keys=False)
            (args.configs / f"{suite_id}.yaml").write_text(text, encoding="utf-8")
        print(f"{len(written)} suites written to {args.configs}")
    if args.report:
        data = report(args.report, args.results)
        print(show(data))
        if args.out:
            args.out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
