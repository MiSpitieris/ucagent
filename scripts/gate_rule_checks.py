"""Where the calibrated gate and the value-of-intervention rule spend their checks (no model call).

Usage::

    python scripts/gate_rule_checks.py [--results results] [--table <file.tex>]

For every reported benchmark, with confidence-weighted agreement, the two controllers are read
at their Learn-then-Test selections for the target 0.1, on the 200 calibration questions (the
questions the selections were made on). Printed per benchmark:

- the questions by chain length;
- each controller's knob, calibration errors, and checks at the first step and at later steps;
- the rule's resamples, backtracks and handovers;
- the first-step decisions side by side. At the first step both controllers see the same
  samples of the same prompt, so the two decisions can be compared question by question:
  both check, only the gate, only the rule, or neither.

This is the evidence behind the paper's account of why the richer rule is hard to tell from the
gate on these benchmarks: on two-step chains, with one useful action at one price, the rule's
decision reduces to the gate's threshold.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprint_benchmarks as pb
import preprint_results as pr
from ucagent.core.records import Action, Trajectory
from ucagent.experiments.io import read_trajectories

TARGET = 0.1
SUFFIX = "confagree"
LABELS = {
    "MuSiQue": "MuSiQue",
    "2WikiMultiHopQA, split 1": "2Wiki, split 1",
    "2WikiMultiHopQA, split 2": "2Wiki, split 2",
    "2WikiMultiHopQA, split 3 (filtered)": "2Wiki, filtered",
    "FinQA": "FinQA",
}


def run_at(suite_dir: Path, policy: str, knob: float, split: str = "calib") -> list[Trajectory]:
    """The trajectories of one controller's grid run at a knob."""
    grid = pr._grid(suite_dir)
    sub = grid[(grid["policy"] == policy) & (grid["split"] == split)]
    sub = sub[(sub["knob"] - knob).abs() <= 1e-12]
    if len(sub) != 1:
        raise SystemExit(f"{suite_dir.name}: {len(sub)} runs of {policy} at knob {knob}")
    return read_trajectories(Path(str(sub.iloc[0]["path"])))


def spend(trajectories: Sequence[Trajectory]) -> dict[str, int]:
    """Checks at the first step and later, and the other interventions, summed over questions."""
    out: Counter[str] = Counter()
    for t in trajectories:
        for iv in t.interventions:
            if iv.action == Action.ASK_HUMAN:
                out["checks_first" if iv.step == 1 else "checks_later"] += 1
            elif iv.action != Action.PROCEED:
                out[iv.action.value] += 1
        out["errors"] += 0 if t.final_correct else 1
    return dict(out)


def first_step_checked(trajectories: Sequence[Trajectory]) -> dict[str, bool]:
    """Per question: did the controller ask for a check at its first decision of step 1?"""
    out = {}
    for t in trajectories:
        first = [iv for iv in t.interventions if iv.step == 1 and iv.attempt == 0]
        out[t.instance_id] = bool(first) and first[0].action == Action.ASK_HUMAN
    return out


def compare(gate: Sequence[Trajectory], rule: Sequence[Trajectory]) -> dict[str, int]:
    """First-step decisions of the two controllers on the same questions."""
    a, b = first_step_checked(gate), first_step_checked(rule)
    if set(a) != set(b):
        raise SystemExit("the two controllers ran different questions")
    out = Counter(
        "both" if a[i] and b[i] else "gate only" if a[i] else "rule only" if b[i] else "neither"
        for i in a
    )
    return {k: out[k] for k in ("both", "gate only", "rule only", "neither")}


def benchmark_row(results: Path, bench: pb.Benchmark) -> dict[str, Any]:
    """Everything printed for one benchmark."""
    suite_dir = results / bench.pattern.format(SUFFIX)
    gate_sel = pr.select(suite_dir, pb.GATE, TARGET)
    rule_sel = pr.select(suite_dir, pb.RULE, TARGET)
    if not (gate_sel.feasible and rule_sel.feasible):
        raise SystemExit(f"{suite_dir.name}: a controller has no selection at {TARGET}")
    gate = run_at(suite_dir, pb.GATE, float(gate_sel.knob))
    rule = run_at(suite_dir, pb.RULE, float(rule_sel.knob))
    lengths = Counter(t.n_steps for t in gate)
    return {
        "label": bench.label,
        "n": len(gate),
        "lengths": dict(sorted(lengths.items())),
        "gate": {"knob": float(gate_sel.knob), **spend(gate)},
        "rule": {"knob": float(rule_sel.knob), **spend(rule)},
        "first_step": compare(gate, rule),
    }


def markdown(rows: Sequence[dict[str, Any]]) -> list[str]:
    """The table printed to the terminal."""
    out = [
        f"### The gate and the rule at their selections for {TARGET} "
        "(calibration questions, confidence-weighted agreement)",
        "",
        "| benchmark | chain lengths | gate: checks first / later, errors | "
        "rule: checks first / later, errors | rule: resamples, backtracks, handovers | "
        "first step: both / gate only / rule only / neither |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        g, u, f = r["gate"], r["rule"], r["first_step"]
        out.append(
            f"| {r['label']} | {r['lengths']} | "
            f"{g.get('checks_first', 0)} / {g.get('checks_later', 0)}, {g['errors']} | "
            f"{u.get('checks_first', 0)} / {u.get('checks_later', 0)}, {u['errors']} | "
            f"{u.get('resample', 0)}, {u.get('backtrack', 0)}, {u.get('escalate', 0)} | "
            f"{f['both']} / {f['gate only']} / {f['rule only']} / {f['neither']} |"
        )
    return out


def latex(rows: Sequence[dict[str, Any]]) -> str:
    """The table of the paper."""
    lines = [
        "% written by scripts/gate_rule_checks.py; do not edit by hand",
        "\\begin{tabular}{@{}l r rr rr r r@{}}",
        "\\toprule",
        "&&\\multicolumn{2}{c}{Checks by the gate}&\\multicolumn{2}{c}{Checks by the controller}"
        "&&\\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
        "Benchmark & Two-step & first step & later & first step & later & "
        "Controller's other actions & Same first-step decision \\\\",
        "\\midrule",
    ]
    for r in rows:
        g, u, f = r["gate"], r["rule"], r["first_step"]
        other = u.get("resample", 0) + u.get("backtrack", 0) + u.get("escalate", 0)
        lines.append(
            f"{LABELS.get(r['label'], r['label'])} & {r['lengths'].get(2, 0)} & "
            f"{g.get('checks_first', 0)} & {g.get('checks_later', 0)} & "
            f"{u.get('checks_first', 0)} & {u.get('checks_later', 0)} & {other} & "
            f"{f['both'] + f['neither']} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--table", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = [benchmark_row(args.results, b) for b in pb.BENCHMARKS]
    print("\n".join(markdown(rows)))
    if args.table is not None:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(latex(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
