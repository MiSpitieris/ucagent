"""Every number the paper quotes, recomputed from the run records, and checked against the text.

Usage::

    python scripts/paper_numbers.py                               # write results/paper/numbers.json
    python scripts/paper_numbers.py --check docs/preprint/ucagent_paper.tex

The paper claims that every measured number in it is printed by a script from the run records.
This checks that claim rather than restating it. It makes no model call.

Two passes:

- **Claims.** Each quantity the main text quotes is recomputed here from the records, or read
  from the JSON a study's own ``--paper`` stage wrote, and carries the source it came from.
  ``--check`` reports any claim whose value no longer matches the text.
- **Unaccounted numbers.** Every numeric token of the main text that no claim explains is
  listed. That list is the honest part: a claim can only check what someone thought to write
  down, so what remains has to be read by a person, or traced to the script named beside it.

A number that appears in a table is not re-checked here: the table file is written by its own
script, named in ``results/paper/numbers.json`` under ``tables``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprint_benchmarks as pb
import preprint_results as pr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ucagent.core.records import Action
from ucagent.experiments.io import read_trajectories

MUSIQUE = "fx_musique_confirm2d_confagree"
ASRUN = "musique_confirm2_confagree"
GATE, RANDOM, RULE = "per_step_eps", "random_ask", "marginal"

#: The test sets of ``tab:scores``, by the key their claims carry.
TEST_SETS = dict(
    zip(("musique", "twowiki", "twowiki2", "filtered", "finqa"), pb.BENCHMARKS, strict=True)
)

#: What the spacing of the grids changes, as ``scripts/grid_levels.py --report`` wrote it.
GRID_CHECK = Path(__file__).resolve().parents[1] / "docs/paper_supplement/grid_levels.json"

#: Which script writes each table the paper inputs. Checked for existence, not for content:
#: each of these files carries its own "written by" line.
TABLES = {
    "table_operating.tex": "scripts/preprint_benchmarks.py --table-operating",
    "table_scores.tex": "scripts/preprint_benchmarks.py --table-scores",
    "table_baselines.tex": "scripts/preprint_benchmarks.py --table-baselines",
    "table_benchmarks.tex": "scripts/preprint_benchmarks.py --table",
    "table_tier_prices.tex": "scripts/tier_cascade.py --paper",
    "table_reviewer.tex": "scripts/reviewer_study.py --paper",
    "table_robustness.tex": "scripts/robustness.py --table",
    "fig_richer.pdf": "scripts/paper_figure.py",
}

#: Numbers the main text quotes that another script prints, as ``(script, what, rechecked)``.
#: ``rechecked`` records whether that script was run again on 2026-12-02 and returned the value
#: the paper gives; the rest are carried from the run that first measured them and are reported
#: as unrechecked rather than silently passed.
FROM_OTHER_SCRIPTS = {
    "376": ("scripts/preprint_results.py", "labelled on-track MuSiQue test hops", True),
    "0.98": ("scripts/randomized_gate.py", "median selected cost over 100 seeds (0.982)", True),
    "0.805": ("scripts/randomized_gate.py", "cost at the recorded seed, 18 of 200 wrong", True),
    "779": ("scripts/rule_actions.py --labels", "distinct batch expansions", True),
    "0.85": (
        "scripts/rule_actions.py --future and scripts/preprint_results.py",
        "two quantities print alike: the MuSiQue first-hop future factor (0.8534) and the "
        "largest controller-gate cost gap over the 64 cells (0.85, MuSiQue with entropy at 0.1)",
        True,
    ),
    "0.95": ("artifacts/seed0.json", "FinQA first-step future factor, entry 2:1", True),
    "198": (
        "scripts/gate_rule_checks.py",
        "same first-step decision, the smallest of the five",
        True,
    ),
    "185": ("scripts/gate_rule_checks.py", "FinQA calibration questions with two steps", True),
    "25": ("scripts/rule_actions.py --labels", "expansions that turned a wrong answer right", True),
    "18": ("scripts/rule_actions.py --labels", "expansions that turned a right answer wrong", True),
    "213": (
        "scripts/tier_cascade.py --effects",
        "training steps behind the larger model's rates",
        True,
    ),
    "64": ("scripts/preprint_benchmarks.py", "cells in which both are selected", True),
    "16": ("scripts/preprint_benchmarks.py", "cells in which the controller is cheaper", True),
    "24": (
        "scripts/preprint_benchmarks.py",
        "cells in which the gate is cheaper, and cells equal",
        True,
    ),
    "79": ("scripts/robustness.py", "MuSiQue calibration questions sharing a constituent", True),
    "39": ("scripts/robustness.py", "FinQA calibration questions sharing a report page", True),
    "59": (
        "scripts/tier_cascade.py --prices",
        "resamples in which the controller is cheaper",
        True,
    ),
    "32": (
        "scripts/tier_cascade.py --review",
        "test steps the larger model corrected, of 43",
        True,
    ),
    "43": (
        "scripts/tier_cascade.py --review",
        "test steps consulted where the samples disagreed",
        True,
    ),
    "12": (
        "scripts/tier_cascade.py --review",
        "unanimous wrong steps consulted, 7 of them repeated",
        True,
    ),
    "0.08": ("scripts/preprint_benchmarks.py", "controller minus gate, 2Wiki split 1", True),
    "0.09": ("scripts/preprint_benchmarks.py", "controller minus gate, 2Wiki split 2", True),
    "0.408": ("scripts/real_results.py", "FinQA: last-step score ranking final failure", True),
    "0.840": ("scripts/real_results.py", "FinQA: propagated risk ranking final failure", True),
    "0.847": ("scripts/real_results.py", "FinQA: largest step score ranking final failure", True),
    "0.007": ("scripts/real_results.py", "FinQA: propagated minus largest step, paired", True),
    "0.032": ("scripts/real_results.py", "its interval, lower end", True),
    "0.023": ("scripts/real_results.py", "its interval, upper end", True),
    "0.016": ("scripts/real_results.py", "MuSiQue: propagated minus last step, paired", True),
    "0.058": ("scripts/real_results.py", "its interval, lower end", True),
    "0.027": ("scripts/real_results.py", "its interval, upper end", True),
    "0.089": ("binomial CDF", "chance a pipeline at risk 0.02 passes the 0.02 target", True),
    "0.40": ("binomial CDF", "chance a pipeline at risk 0.01 passes the 0.02 target", True),
}

#: Numbers of the design rather than of a result: they are fixed in the configurations and in
#: Table 1, not measured, so nothing in the records can disagree with them.
DESIGN_CONSTANTS = {
    "200": "calibration and test questions per split",
    "600": "training questions behind the local maps and action effects",
    "400": "resamples in the clustered bootstrap",
    "100": "seeds of the intervention coins in the randomised-tie replay",
    "0.05": "price of one answer of the larger model, and the stricter target",
    "0.2": "price of one answer of the larger model in the sensitivity run, and the loose target",
    "2.0": "the licence version of the 2WikiMultiHopQA mirror (Apache 2.0)",
    "95": "the confidence level of a reported interval, in per cent",
}


@dataclass
class Claim:
    """One quantity the text quotes, with what the records say it is."""

    key: str
    shown: str
    value: float | int | str
    source: str
    command: str = ""
    note: str = ""
    found: bool | None = field(default=None)


def _rows(results: Path, suite: str, policy: str, alpha: float) -> dict[str, Any] | None:
    """Knob, errors, cost and checks of one selection, on both splits, from the records."""
    suite_dir = results / suite
    sel = pr.select(suite_dir, policy, alpha)
    if not sel.feasible or sel.knob is None:
        return None
    grid = pr._grid(suite_dir)
    sub = grid[(grid["policy"] == policy) & ((grid["knob"] - float(sel.knob)).abs() < 1e-12)]
    out: dict[str, Any] = {"knob": float(sel.knob)}
    for split in ("calib", "test"):
        row = sub[sub["split"] == split].iloc[0]
        trajectories = read_trajectories(Path(str(row["path"])))
        out[split] = {
            "n": len(trajectories),
            "wrong": sum(not t.final_correct for t in trajectories),
            "cost": float(row["total_cost"]),
            "checks": sum(
                iv.action == Action.ASK_HUMAN for t in trajectories for iv in t.interventions
            ),
            "path": str(row["path"]),
        }
    return out


def _labels(results: Path, suite: str, policy: str, alpha: float) -> dict[str, bool]:
    suite_dir = results / suite
    sel = pr.select(suite_dir, policy, alpha)
    grid = pr._grid(suite_dir)
    sub = grid[(grid["policy"] == policy) & (grid["split"] == "test")]
    sub = sub[(sub["knob"] - float(sel.knob)).abs() < 1e-12]
    return {
        t.instance_id: bool(t.final_correct) for t in read_trajectories(Path(str(sub.iloc[0].path)))
    }


def act_one(results: Path) -> list[Claim]:
    """Everything Act I quotes that a selection in the records decides."""
    out: list[Claim] = []
    gate = _rows(results, MUSIQUE, GATE, 0.1)
    rand = _rows(results, MUSIQUE, RANDOM, 0.1)
    assert gate and rand
    cmd = "scripts/preprint_benchmarks.py"
    src = f"results/{MUSIQUE}"
    saved = rand["test"]["checks"] - gate["test"]["checks"]
    cut = 100 * (rand["test"]["cost"] - gate["test"]["cost"]) / rand["test"]["cost"]
    for key, shown, value in (
        ("act1.checks_saved", str(saved), saved),
        ("act1.gate.checks", str(gate["test"]["checks"]), gate["test"]["checks"]),
        ("act1.gate.test_wrong", str(gate["test"]["wrong"]), gate["test"]["wrong"]),
        ("act1.random.checks", str(rand["test"]["checks"]), rand["test"]["checks"]),
        ("act1.random.test_wrong", str(rand["test"]["wrong"]), rand["test"]["wrong"]),
        ("act1.gate.cost", f"{gate['test']['cost']:.2f}", gate["test"]["cost"]),
        ("act1.random.cost", f"{rand['test']['cost']:.2f}", rand["test"]["cost"]),
        ("act1.cut_percent", f"{cut:.0f}", cut),
        (
            "act1.gate.test_error",
            f"{100 * gate['test']['wrong'] / gate['test']['n']:.1f}",
            100 * gate["test"]["wrong"] / gate["test"]["n"],
        ),
        (
            "act1.random.test_error",
            f"{100 * rand['test']['wrong'] / rand['test']['n']:.1f}",
            100 * rand["test"]["wrong"] / rand["test"]["n"],
        ),
        ("act1.gate.calib_wrong", str(gate["calib"]["wrong"]), gate["calib"]["wrong"]),
        ("act1.random.calib_wrong", str(rand["calib"]["wrong"]), rand["calib"]["wrong"]),
    ):
        out.append(Claim(key, shown, value, src, cmd))
    a, b = _labels(results, MUSIQUE, GATE, 0.1), _labels(results, MUSIQUE, RANDOM, 0.1)
    shared = set(a) & set(b)
    gate_only = sum(1 for i in shared if not a[i] and b[i])
    random_only = sum(1 for i in shared if a[i] and not b[i])
    out.append(Claim("act1.gate_wrong_alone", str(gate_only), gate_only, src, cmd))
    out.append(Claim("act1.random_wrong_alone", str(random_only), random_only, src, cmd))
    old_gate = _rows(results, ASRUN, GATE, 0.1)
    old_rand = _rows(results, ASRUN, RANDOM, 0.1)
    assert old_gate and old_rand
    out.append(
        Claim(
            "act1.asrun.gate.cost",
            f"{old_gate['test']['cost']:.2f}",
            old_gate["test"]["cost"],
            f"results/{ASRUN}",
            cmd,
            "the run as first made, before the label correction",
        )
    )
    for key, value, n in (
        ("act1.asrun.gate.error", old_gate["test"]["wrong"], old_gate["test"]["n"]),
        ("act1.asrun.random.error", old_rand["test"]["wrong"], old_rand["test"]["n"]),
    ):
        out.append(Claim(key, f"{100 * value / n:.1f}", 100 * value / n, f"results/{ASRUN}", cmd))
    manifest = pd.read_csv(results / "fx_twowiki_split3_confagree" / "manifest.csv")
    row = manifest[(manifest["policy"] == "none") & (manifest["split"] == "test")].iloc[0]
    out.append(
        Claim(
            "act1.filtered.uncontrolled_error",
            f"{100 * float(row['final_error']):.1f}",
            100 * float(row["final_error"]),
            "results/fx_twowiki_split3_confagree",
            cmd,
        )
    )
    out.append(
        Claim(
            "act1.filtered.uncontrolled_cost",
            f"{float(row['total_cost']):.2f}",
            float(row["total_cost"]),
            "results/fx_twowiki_split3_confagree",
            cmd,
        )
    )
    return out


def act_one_scores(results: Path) -> list[Claim]:
    """What a better ranking is worth: two scores' AUROC, the cost of their gates, the floors."""
    out: list[Claim] = []
    cmd = "scripts/preprint_benchmarks.py"
    for key, bench in TEST_SETS.items():
        ranks: list[float] = []
        costs: list[float] = []
        for score in pb.SCORE_PAIR:
            suite = bench.pattern.format(score)
            src, tag = f"results/{suite}", f"act1.{key}.{score}"
            ranks.append(pb.step_auroc(results / suite))
            out.append(Claim(f"{tag}.auroc", f"{ranks[-1]:.3f}", ranks[-1], src, cmd))
            for alpha in (a for a in (0.1, 0.05) if a in bench.targets):
                sel = pr.select(results / suite, GATE, alpha)
                if not sel.feasible or sel.test_cost is None or sel.test_error is None:
                    continue
                at, cost, error = f"{100 * alpha:g}", sel.test_cost, 100 * sel.test_error
                out.append(Claim(f"{tag}.cost_at_{at}", f"{cost:.2f}", cost, src, cmd))
                if alpha == 0.1:
                    costs.append(cost)
                out.append(Claim(f"{tag}.error_at_{at}", f"{error:.1f}", error, src, cmd))
        gap = ranks[0] - ranks[1]
        out.append(Claim(f"act1.{key}.auroc_difference", f"{gap:.2f}", gap, src, cmd))
        if len(costs) == 2:  # how many times the first score's gate the second one's costs
            ratio = costs[1] / costs[0]
            out.append(Claim(f"act1.{key}.cost_ratio_at_10", f"{ratio:.3g}", ratio, src, cmd))
        entropy = results / bench.pattern.format(pb.AGREEMENT_ONLY)
        floor = pb.floor_point(pb.grid_points(entropy), pb.every_step(entropy, "calib")[0])
        assert floor is not None
        out.append(Claim(f"act1.{key}.floor", str(floor.errors), floor.errors, src, cmd))
    for alpha in (0.1, 0.05):
        allowed = pb.allowance(alpha, 200, 0.1)
        key = f"act1.allowed_at_{100 * alpha:g}"
        out.append(Claim(key, str(allowed), allowed, "binomial test, delta 0.1", cmd))
    suite = TEST_SETS["musique"].pattern.format("verbalized")
    rank = pb.step_auroc(results / suite)
    out.append(Claim("act1.musique.verbalized.auroc", f"{rank:.3f}", rank, f"results/{suite}", cmd))
    return out


def grid_check() -> list[Claim]:
    """The selections and the saving that move when the gate is given every threshold."""
    data = json.loads(GRID_CHECK.read_text(encoding="utf-8"))
    src, cmd = "docs/paper_supplement/grid_levels.json", "scripts/grid_levels.py --report"
    rows = {(r["bench"], r["score"], r["expert"]): r for r in data["rows"] if r["target"] == 0.1}
    out: list[Claim] = []
    for key, row in (
        ("grid.musique.verbalized", rows[("MuSiQue", "verbalized", None)]),
        ("grid.finqa.fifth_expert", rows[("FinQA", "confagree", "m20s4")]),
    ):
        for which in ("registered", "fine"):
            cost = row[which]["test_cost"]
            out.append(Claim(f"{key}.{which}.cost", f"{cost:.2f}", cost, src, cmd))
    finqa = next(s for s in data["savings"] if s["bench"] == "FinQA")
    saving = finqa["fine"]["controller_below_gate"]
    out.append(Claim("grid.finqa.saving", f"{saving:.0f}", saving, src, cmd))
    return out


def act_two(results: Path) -> list[Claim]:
    """Act II, from the numbers the three-tier study's own --paper stage wrote."""
    data = json.loads((results / "tier_cascade" / "paper.json").read_text(encoding="utf-8"))
    rows = {float(e["price"]): e for e in data["held_out"] if abs(float(e["alpha"]) - 0.1) < 1e-9}
    src, cmd = "results/tier_cascade/paper.json", "scripts/tier_cascade.py --paper"
    out: list[Claim] = []
    base = rows[0.05]
    gate_cost = float(base["gate"]["cost"])
    out.append(Claim("act2.gate.cost", f"{gate_cost:.2f}", gate_cost, src, cmd))
    for price in sorted(rows):
        e = rows[price]
        cost = float(e["controller"]["cost"])
        cut = 100 * (gate_cost - cost) / gate_cost
        tag = f"{price:g}".replace(".", "p")
        out.append(Claim(f"act2.controller.{tag}.cost", f"{cost:.2f}", cost, src, cmd))
        out.append(Claim(f"act2.controller.{tag}.saving", f"{cut:.0f}", cut, src, cmd))
        out.append(
            Claim(
                f"act2.controller.{tag}.wrong",
                str(round(200 * float(e["controller"]["error"]))),
                round(200 * float(e["controller"]["error"])),
                src,
                cmd,
            )
        )
        for what in ("expert", "tier"):
            count = round(200 * float(e["controller"][what]))
            out.append(Claim(f"act2.controller.{tag}.{what}", str(count), count, src, cmd))
    band = float(base["band2"]["cost"])
    out.append(Claim("act2.cascade.cost", f"{band:.2f}", band, src, cmd))
    out.append(
        Claim(
            "act2.cascade.wrong",
            str(round(200 * float(base["band2"]["error"]))),
            round(200 * float(base["band2"]["error"])),
            src,
            cmd,
        )
    )
    out.append(
        Claim(
            "act2.gate.wrong",
            str(round(200 * float(base["gate"]["error"]))),
            round(200 * float(base["gate"]["error"])),
            src,
            cmd,
        )
    )
    for what, arm in (("gate.expert", "gate"), ("cascade.expert", "band2")):
        count = round(200 * float(base[arm]["expert"]))
        out.append(Claim(f"act2.{what}", str(count), count, src, cmd))
    strict = {
        float(e["price"]): e for e in data["held_out"] if abs(float(e["alpha"]) - 0.05) < 1e-9
    }
    if 0.05 in strict:
        e = strict[0.05]
        for name, arm in (("controller", "controller"), ("gate", "gate")):
            cost = float(e[arm]["cost"])
            out.append(Claim(f"act2.strict.{name}.cost", f"{cost:.2f}", cost, src, cmd))
        err = 100 * float(e["controller"]["error"])
        out.append(Claim("act2.strict.controller.error", f"{err:.1f}", err, src, cmd))
    return out


def act_three(results: Path) -> list[Claim]:
    """Act III, from the numbers the fallible-reviewer study's own --paper stage wrote."""
    data = json.loads((results / "reviewer_study" / "paper.json").read_text(encoding="utf-8"))
    src, cmd = "results/reviewer_study/paper.json", "scripts/reviewer_study.py --paper"
    out: list[Claim] = []
    for key, b in data["benchmarks"].items():
        n = float(b["n_test"])
        saving = 100 * float(b["saving"])
        out.append(Claim(f"act3.{key}.saving", f"{saving:.0f}", saving, src, cmd))
        out.append(
            Claim(
                f"act3.{key}.controller.error",
                f"{100 * float(b['controller_wrong']) / n:.1f}",
                100 * float(b["controller_wrong"]) / n,
                src,
                cmd,
            )
        )
        out.append(
            Claim(
                f"act3.{key}.gate.error",
                f"{100 * float(b['gate_wrong']) / n:.1f}",
                100 * float(b["gate_wrong"]) / n,
                src,
                cmd,
            )
        )
    reach_gate = sum(int(b["gate_selected_at_reach"]) for b in data["benchmarks"].values())
    reach_rule = sum(int(b["controller_selected_at_reach"]) for b in data["benchmarks"].values())
    out.append(Claim("act3.reach.gate", str(reach_gate), reach_gate, src, cmd))
    out.append(Claim("act3.reach.controller", str(reach_rule), reach_rule, src, cmd))
    for key, b in data["benchmarks"].items():
        kept = b["perfect_knob_wrong"]["primary_by_draw"]
        n = float(b["n_test"])
        lo, hi = 100 * min(kept) / n, 100 * max(kept) / n
        out.append(Claim(f"act3.{key}.stale_knob.lo", f"{lo:.1f}", lo, src, cmd))
        out.append(Claim(f"act3.{key}.stale_knob.hi", f"{hi:.1f}", hi, src, cmd))
        costs = [c for c in b["gate_cost_by_draw"] if c is not None]
        out.append(Claim(f"act3.{key}.gate.cost_lo", f"{min(costs):.2f}", min(costs), src, cmd))
        out.append(Claim(f"act3.{key}.gate.cost_hi", f"{max(costs):.2f}", max(costs), src, cmd))
        rule = b["controller_cost_by_draw"]
        out.append(Claim(f"act3.{key}.controller.cost_lo", f"{min(rule):.2f}", min(rule), src, cmd))
        out.append(Claim(f"act3.{key}.controller.cost_hi", f"{max(rule):.2f}", max(rule), src, cmd))
        for name in ("band 2", "gate applied again", "best simple rule"):
            diff = b["controller_minus"][name]["diff"]
            if diff is not None:
                tag = name.replace(" ", "_")
                out.append(
                    Claim(f"act3.{key}.minus_{tag}", f"{abs(diff):.3f}", abs(diff), src, cmd)
                )
    return out


def act_three_detail(results: Path) -> list[Claim]:
    """Act III details: per-expert costs, the 5% selections and the check-every-step floor."""
    paper = json.loads((results / "reviewer_study" / "paper.json").read_text(encoding="utf-8"))
    src, cmd = "results/reviewer_study/paper.json", "scripts/reviewer_study.py --paper"
    out: list[Claim] = []
    for key, b in paper["benchmarks"].items():
        diff = float(b["difference"]["diff"])
        out.append(Claim(f"act3.{key}.minus_gate", f"{abs(diff):.3f}", abs(diff), src, cmd))
        gate, rule = b["gate_cost_by_draw"], b["controller_cost_by_draw"]
        pairs = [(g - r) for g, r in zip(gate, rule, strict=True) if g is not None]
        for i, d in enumerate(pairs):
            out.append(Claim(f"act3.{key}.gate_minus_controller.{i}", f"{d:.3f}", d, src, cmd))
        if pairs and min(pairs) >= 0 and sum(pairs) > 0:  # a share needs one sign
            top = sorted(pairs, reverse=True)[:2]
            share = 100 * sum(top) / sum(pairs)
            out.append(Claim(f"act3.{key}.top_two_share", f"{share:.1f}", share, src, cmd))
    read = json.loads((results / "reviewer_study" / "readout.json").read_text(encoding="utf-8"))
    src, cmd = "results/reviewer_study/readout.json", "scripts/reviewer_study.py"
    draws = ("m20", "m20s1", "m20s2", "m20s3", "m20s4")
    second = [
        c["test_second"]
        for c in read["cells"]
        if c["bench"] == "twowiki"
        and c["variant"] in draws
        and c["policy"] == "marginal_review"
        and abs(float(c["alpha"]) - 0.05) < 1e-12
    ]
    low = min(second)
    out.append(Claim("act3.twowiki.reach.second_checks_min", f"{low:.3f}", low, src, cmd))
    floor = [r for b in read["benchmarks"].values() for v, r in b["reviewer"].items() if v in draws]
    within = [r for r in floor if r["test_errors_all_reviewed"] <= 10]
    failed = [r for r in within if r["calib_errors"] > 5]
    out.append(Claim("act3.floor.within_10", str(len(within)), len(within), src, cmd))
    out.append(Claim("act3.floor.within_10_failed", str(len(failed)), len(failed), src, cmd))
    return out


def collect(results: Path) -> dict[str, Any]:
    """Every claim, with the tables and the numbers only another script can reproduce."""
    claims = act_one(results) + act_one_scores(results) + act_two(results) + act_three(results)
    claims += act_three_detail(results) + grid_check()
    return {
        "claims": [asdict(c) for c in claims],
        "tables": TABLES,
        "from_other_scripts": FROM_OTHER_SCRIPTS,
        "design_constants": DESIGN_CONSTANTS,
    }


def body(tex: str) -> str:
    """The main text a reader sees: no preamble, no appendix, no comments, no figure source."""
    text = tex.split("\\appendix")[0]
    text = text.split("\\begin{abstract}", 1)[-1]
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", text, flags=re.S)
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))


NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


def check(tex_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Report which claims the text quotes, and which of its numbers nothing explains.

    A claim the text does not quote is not an error: the records hold more than the paper
    says. What needs a reader is the other direction, a number in the text that no claim and
    no named script accounts for.
    """
    text = body(tex_path.read_text(encoding="utf-8"))
    found = set(NUMBER.findall(text))
    for claim in data["claims"]:
        claim["found"] = claim["shown"] in found
    quoted = [c for c in data["claims"] if c["found"]]
    unquoted = [c["key"] for c in data["claims"] if not c["found"]]
    explained = (
        {c["shown"] for c in data["claims"]}
        | set(data["from_other_scripts"])
        | set(data["design_constants"])
    )
    rechecked = sum(1 for v in data["from_other_scripts"].values() if v[2])
    # a number written to fewer decimals than the claim, e.g. 0.33 for 0.325, still counts
    for c in data["claims"]:
        try:
            value = float(c["value"])
        except (TypeError, ValueError):
            continue
        explained |= {f"{value:.{k}f}" for k in (0, 1, 2, 3)}
        explained.add(str(int(value)) if float(value).is_integer() else "")
    unaccounted = sorted(found - explained, key=lambda s: (len(s), s))
    return {
        "claims": len(data["claims"]),
        "quoted_and_verified": len(quoted),
        "computed_but_not_quoted": unquoted,
        "from_other_scripts": len(data["from_other_scripts"]),
        "of_those_rechecked": rechecked,
        "not_rechecked": sorted(k for k, v in data["from_other_scripts"].items() if not v[2]),
        "unaccounted": unaccounted,
    }


#: Which suites each part of the paper reads. The suite directories hold the per-run records
#: (``manifest.csv``, ``suite.yaml``, ``runs/*/trajectories.parquet``, ``artifacts/seed0.json``).
SUITES = {
    "Act I": [
        "fx_musique_confirm2d_{confagree,disagreement,entropy,verbalized}",
        "fx_twowiki{,_split2,_split3}_{confagree,disagreement,entropy,verbalized}",
        "fx_finqa2_{confagree,disagreement,entropy,verbalized}",
        "musique_confirm2_* and finqa_* (the runs as first made)",
    ],
    "Act II": ["tier_finqa2_{calib,test,p001_*,p02_*,sw0p*,band4_calib,identity}"],
    "Act III": ["rv{1,2,b}_{musique,twowiki,twowiki2,finqa}_calib", "rv_*_test", "rvid_*"],
    "Grid check": ["gl_{gate,random,review}_*, replayed from the reply cache by grid_levels.py"],
}


def results_map(data: dict[str, Any]) -> dict[str, Any]:
    """From each part of the paper to the records, the command and the output it comes from."""
    by_group: dict[str, list[dict[str, str]]] = {}
    for claim in data["claims"]:
        group = claim["key"].split(".")[0]
        by_group.setdefault(group, []).append(
            {
                "key": claim["key"],
                "value": claim["shown"],
                "records": claim["source"],
                "command": claim["command"],
            }
        )
    return {
        "what_this_is": (
            "Every quantity the paper's main text quotes, with the records it comes from and "
            "the command that writes it. Written by scripts/paper_numbers.py --map."
        ),
        "suites_by_part": SUITES,
        "tables_and_figures": data["tables"],
        "numbers_by_part": by_group,
        "numbers_from_other_scripts": {
            k: {"script": v[0], "what": v[1], "rechecked_2026_12_02": v[2]}
            for k, v in data["from_other_scripts"].items()
        },
        "design_constants": data["design_constants"],
        "checks": {
            "numbers": "scripts/paper_numbers.py --check docs/preprint/ucagent_paper.tex",
            "bibliography": "scripts/check_bibliography.py docs/preprint/ucagent_paper.tex",
            "replays": "scripts/replay_check.py <recorded suite> <replayed suite> --changed",
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--check", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/paper/numbers.json"))
    parser.add_argument("--map", type=Path, default=None)
    args = parser.parse_args(argv)
    data = collect(args.results)
    if args.map is not None:
        args.map.parent.mkdir(parents=True, exist_ok=True)
        args.map.write_text(json.dumps(results_map(data), indent=1), encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    if args.check is None:
        print(json.dumps({"claims": len(data["claims"]), "written": str(args.out)}, indent=1))
        return 0
    report = check(args.check, data)
    print(json.dumps(report, indent=1))
    return 1 if report["unaccounted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
