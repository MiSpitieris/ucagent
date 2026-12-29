"""Reviewers who make mistakes: one review per step, and a second reviewer (no model call).

Usage, in this order (docs/next_steps/PREDICTIONS_REVIEWER.md is the registration)::

    python scripts/reviewer_study.py --configs    # the identity and calibration configs
    python scripts/reviewer_study.py --states     # every prompt the study can reach is recorded
    python scripts/reviewer_study.py --t0         # recorded suites replay; miss rate 0 is a no-op
    python scripts/reviewer_study.py --select     # calibration selections; writes the test configs
    python scripts/reviewer_study.py --report     # the readout: tables, predictions, claims
    python scripts/reviewer_study.py --checks     # three checks made after the report was read
    python scripts/reviewer_study.py --paper --tables-dir docs/figures/framework

The benchmark runs of the paper assume a reviewer who is always right. Here the simulated
reviewer overlooks a wrong answer with probability ``m`` (``oracle.reviewer``,
``tasks.base.LocalOracle``); a right answer is always accepted.

Part A, one review per step: random review, the calibrated gate and the controller with the
review as its only action (``marginal_review1``), none of them told that the reviewer errs.

Part B, at most two reviews per step: the controller that knows ``m`` (``marginal_review``),
the gate applied again to the error left (``gate_review``, a check), and three hand-built
rules that need no ``m`` (``review_band1``, ``review_band2``, ``review_band4``).

Every run is replayed from the response cache. With "proceed" and "review" as the only actions
a committed answer is the agent's own or the reviewer's correct one, and ``--states`` checks
that every prompt such histories reach has recorded samples. The replays are started with
``UCAGENT_MAX_LLM_CALLS`` at the current counter, and the configs keep their recorded call
limits, which are below it, so a request the cache lacks stops a run instead of calling the
model.

Knobs: the recorded grids, and knob 0 (review every step the policy may) as an extra point
that Learn-then-Test walks first. Selection on the calibration questions, at the targets 0.2,
0.1 and 0.05 with delta 0.1; the test questions are run at the selected knobs only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robustness
import tier_cascade as tc

DELTA = 0.1
GATE, RANDOM, RULE1, RULE2, CHECK = (
    "per_step_eps",
    "random_ask",
    "marginal_review1",
    "marginal_review",
    "gate_review",
)
BANDS = ("review_band1", "review_band2", "review_band4")
ONE = (RANDOM, GATE, RULE1)
TWO = (*BANDS, CHECK, RULE2)
SIMPLE = (GATE, *BANDS)  # rules that need no model of the reviewer
ARM_LABEL = {
    RANDOM: "random review",
    GATE: "gate",
    RULE1: "controller, one review",
    "review_band1": "band 1",
    "review_band2": "band 2",
    "review_band4": "band 4",
    CHECK: "gate applied again",
    RULE2: "controller, two reviews",
}
ZERO = "k0"  # label of the extra point at knob 0


@dataclass(frozen=True)
class Bench:
    """One benchmark: the tracked config of its recorded suite and where that suite's runs are."""

    key: str
    label: str
    config: str
    recorded: str
    task: str


@dataclass(frozen=True)
class Var:
    """One reviewer: its miss rate, its draw, and what a two-review controller believes."""

    label: str
    miss: float
    seed: int = 0
    repeat: float | None = None
    belief: float | None = None  # None: the controller believes the truth

    def oracle(self) -> dict[str, Any]:
        """``oracle.reviewer``: what the simulated reviewer does."""
        out: dict[str, Any] = {"miss": self.miss}
        if self.repeat is not None:
            out["repeat_miss"] = self.repeat
        if self.seed:
            out["seed"] = self.seed
        return out

    def risk(self) -> dict[str, Any]:
        """``risk.reviewer``: what the controller believes (never a draw)."""
        if self.belief is not None:
            return {"miss": self.belief}
        out: dict[str, Any] = {"miss": self.miss}
        if self.repeat is not None:
            out["repeat_miss"] = self.repeat
        return out

    def overrides(self, kind: str) -> dict[str, dict[str, Any]]:
        """Config overrides of a run; the one-review arms get no model of the reviewer."""
        out: dict[str, dict[str, Any]] = {"oracle": {"reviewer": self.oracle()}}
        if kind != "1":
            out["risk"] = {"reviewer": self.risk()}
        return out


def tag(rate: float) -> str:
    return f"m{round(100 * rate):02d}"


@dataclass(frozen=True)
class Study:
    """The whole design. The default is the registered study; tests build a small one."""

    benches: tuple[Bench, ...]
    results: Path = Path("results")
    configs: Path = Path("configs")
    out: Path = Path("results/reviewer_study")
    rates: tuple[float, ...] = (0.1, 0.2, 0.3)
    primary: float = 0.2
    draws: tuple[int, ...] = (0, 1, 2, 3, 4)
    targets: tuple[float, ...] = (0.2, 0.1, 0.05)
    cost_target: float = 0.1
    reach_target: float = 0.05
    repeat_miss: float = 0.5
    beliefs: tuple[float, ...] = (0.0, 0.1, 0.4)
    resamples: int = 400
    bootstrap: int = 2000
    prefix: str = "rv"
    replay_check: bool = True
    arms_one: tuple[str, ...] = ONE
    arms_two: tuple[str, ...] = TWO

    # --- variants and suite names ---------------------------------------------------------

    def draw_labels(self) -> list[str]:
        """The variants of the primary rate, one per reviewer draw."""
        return [tag(self.primary) + (f"s{s}" if s else "") for s in self.draws]

    def variants(self, kind: str) -> list[Var]:
        """The reviewers of one calibration suite (``1``, ``2`` or ``b``)."""
        rates = [Var(tag(m), m) for m in self.rates]
        draws = [Var(f"{tag(self.primary)}s{s}", self.primary, seed=s) for s in self.draws if s]
        if kind == "1":
            return [Var(tag(0.0), 0.0), *rates, *draws]
        if kind == "2":
            again = Var(self.repeat_label(), self.primary, repeat=self.repeat_miss)
            return [*rates, *draws, again]
        return [
            Var(f"{tag(self.primary)}b{round(100 * b):02d}", self.primary, belief=b)
            for b in self.beliefs
        ]

    def repeat_label(self) -> str:
        return f"{tag(self.primary)}r{round(100 * self.repeat_miss):02d}"

    def belief_label(self, belief: float) -> str:
        return f"{tag(self.primary)}b{round(100 * belief):02d}"

    def var(self, kind: str, label: str) -> Var:
        return next(v for v in self.variants(kind) if v.label == label)

    def suite(self, bench: Bench, kind: str) -> str:
        """Suite id: ``id`` the identity replay, ``1``/``2``/``b`` calibration, ``test``."""
        if kind == "id":
            return f"{self.prefix}id_{bench.key}"
        if kind == "test":
            return f"{self.prefix}_{bench.key}_test"
        return f"{self.prefix}{kind}_{bench.key}_calib"

    def kind_of(self, policy: str) -> str:
        return "1" if policy in (*self.arms_one, "none") else "2"


STUDY = Study(
    benches=(
        Bench(
            "musique",
            "MuSiQue",
            "configs/fx_musique_confirm2d_confagree.yaml",
            "fx_musique_confirm2d_confagree",
            "musique",
        ),
        Bench(
            "twowiki",
            "2Wiki, split 1",
            "configs/fx_twowiki_confagree.yaml",
            "fx_twowiki_confagree",
            "twowiki",
        ),
        Bench(
            "twowiki2",
            "2Wiki, split 2",
            "configs/fx_twowiki_split2_confagree.yaml",
            "fx_twowiki_split2_confagree",
            "twowiki",
        ),
        Bench("finqa", "FinQA", "configs/fx_finqa2_confagree.yaml", "fx_finqa2_confagree", "finqa"),
    )
)


# --- configs ------------------------------------------------------------------------------

HEADER = (
    "# Written by scripts/reviewer_study.py; registered in docs/next_steps/"
    "PREDICTIONS_REVIEWER.md before any run.\n"
    "# Replayed from the response cache with no model call allowed.\n"
)


REPO = Path(__file__).resolve().parents[1]


def recorded_config(bench: Bench) -> dict[str, Any]:
    """The tracked config of the recorded suite, read from this script's checkout."""
    path = Path(bench.config)
    data = yaml.safe_load((path if path.is_absolute() else REPO / path).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def arm_grids(study: Study, bench: Bench, kind: str) -> dict[str, Any]:
    """The policies of a calibration suite, on the grids of the recorded gate and controller."""
    policies = recorded_config(bench)["policies"]
    gate, rule, random_ = policies[GATE], policies["marginal"], policies[RANDOM]
    if kind == "1":
        grids = {"none": None, RANDOM: dict(random_), GATE: dict(gate), RULE1: dict(rule)}
        return {p: g for p, g in grids.items() if p == "none" or p in study.arms_one}
    if kind == "2":
        return {p: dict(rule if p == RULE2 else gate) for p in study.arms_two}
    return {RULE2: dict(rule)}


def zero_points(policies: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Knob 0 for every thresholded arm whose grid does not start there."""
    return [
        {"policy": p, "label": ZERO, "knob": 0.0}
        for p, g in policies.items()
        if g is not None and float(g["min"]) > 0.0
    ]


def calibration_config(study: Study, bench: Bench, kind: str) -> dict[str, Any]:
    """A calibration suite: the recorded base and artifact, new arms, one variant per reviewer."""
    data = recorded_config(bench)
    suite_id = study.suite(bench, kind)
    base = data["base"]
    base["run_id"] = suite_id
    base.setdefault("uq", {})["artifact"] = str(
        study.results / bench.recorded / "artifacts/seed0.json"
    )
    policies = arm_grids(study, bench, kind)
    return {
        "kind": "suite",
        "suite_id": suite_id,
        "base": base,
        "policies": policies,
        "seeds": [0],
        "splits": ["calib"],
        "extra_points": zero_points(policies),
        "variants": [
            {"label": v.label, "overrides": v.overrides(kind)} for v in study.variants(kind)
        ],
        "fit_artifact": False,
    }


def identity_config(study: Study, bench: Bench) -> dict[str, Any]:
    """The recorded suite under a new id: every controller has to replay identically."""
    data = recorded_config(bench)
    data["suite_id"] = data["base"]["run_id"] = study.suite(bench, "id")
    return data


def all_configs(study: Study) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for bench in study.benches:
        out[study.suite(bench, "id")] = identity_config(study, bench)
        for kind in ("1", "2", "b"):
            out[study.suite(bench, kind)] = calibration_config(study, bench, kind)
    return out


def write_configs(study: Study) -> list[Path]:
    paths = []
    for suite_id, data in all_configs(study).items():
        path = study.configs / f"{suite_id}.yaml"
        path.write_text(HEADER + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        paths.append(path)
    return paths


def check_configs(study: Study) -> list[str]:
    """Problems: a stored config that is not what this script writes, or a recorded suite
    that was not run from the tracked config this study builds on."""
    from ucagent.experiments.suite import SuiteConfig

    problems = []
    for bench in study.benches:
        path = Path(bench.config)
        tracked = SuiteConfig.from_yaml(path if path.is_absolute() else REPO / path)
        stored = study.results / bench.recorded / "suite.yaml"
        if not stored.exists():
            problems.append(f"{stored} is missing")
        elif yaml.safe_load(stored.read_text(encoding="utf-8")) != tracked.model_dump(mode="json"):
            problems.append(f"{stored} was not run from {bench.config}")
    for suite_id, data in all_configs(study).items():
        path = study.configs / f"{suite_id}.yaml"
        if not path.exists():
            problems.append(f"{path} is missing")
        elif yaml.safe_load(path.read_text(encoding="utf-8")) != data:
            problems.append(f"{path} differs from what --configs writes")
    return problems


# --- every prompt the study can reach has recorded samples ----------------------------------


def _same_prompts(base: Mapping[str, Any], ref: Mapping[str, Any]) -> bool:
    """Two suites send the same prompts to the same model with the same cache keys."""
    a, b = base.get("llm", {}), ref.get("llm", {})
    keys = ("backend", "temperature", "model_kwargs")
    return base.get("task") == ref.get("task") and all(a.get(k) == b.get(k) for k in keys)


def recorded_batches(
    study: Study, bench: Bench, k_samples: int
) -> tuple[dict[tuple[str, int, tuple[str, ...]], tuple[list[str], list[Any]]], dict[str, str]]:
    """The first ``K`` recorded samples of every step prompt any suite of the benchmark drew.

    A prompt is identified by its question, step and the answers committed before it. Only
    first draws are read (a backtrack's redone steps have other prompts). Also returns the
    split of every question seen.
    """
    ref = yaml.safe_load((study.results / bench.recorded / "suite.yaml").read_text())["base"]
    batches: dict[tuple[str, int, tuple[str, ...]], tuple[list[str], list[Any]]] = {}
    split_of: dict[str, str] = {}
    columns = [
        "instance_id",
        "split",
        "steps_json",
        "samples_json",
        "sample_confidences_json",
    ]
    for d in sorted(study.results.iterdir()):
        if not (d / "manifest.csv").exists() or not (d / "suite.yaml").exists():
            continue
        base = yaml.safe_load((d / "suite.yaml").read_text(encoding="utf-8")).get("base", {})
        if not _same_prompts(base, ref):
            continue
        for path in pd.read_csv(d / "manifest.csv")["path"]:
            p = Path(str(path))
            if not p.exists():
                continue
            frame = pd.read_parquet(p, columns=columns)
            for iid, split, steps_json, samples_json, conf_json in frame.itertuples(index=False):
                split_of[iid] = split
                steps = json.loads(steps_json)
                answers = [s["answer"] for s in steps]
                samples: dict[str, list[str]] | None = None
                for s in steps:
                    step = int(s["step"])
                    key = (iid, step, tuple(answers[: step - 1]))
                    if int(s.get("draw", 0)) != 0 or key in batches:
                        continue
                    if samples is None:
                        samples = json.loads(samples_json)
                        confidences = json.loads(conf_json) if conf_json else {}
                    drawn = samples.get(f"{step}:0", [])
                    if len(drawn) < k_samples:
                        continue
                    conf = confidences.get(f"{step}:0") or [None] * len(drawn)
                    batches[key] = (drawn[:k_samples], conf[:k_samples])
    return batches, split_of


def reachable(
    task: Any,
    estimator: Any,
    instance: Any,
    batches: Mapping[tuple[str, int, tuple[str, ...]], tuple[list[str], list[Any]]],
) -> tuple[int, list[tuple[int, tuple[str, ...]]]]:
    """Step prompts one question can reach with proceed and review, and those not recorded.

    At a recorded prompt the agent's committed answer is estimated from its ``K`` recorded
    samples, as a run would; the step then commits that answer (proceed, or a review that
    misses) or, where the chain is on track, the reviewer's answer.
    """
    from ucagent.core.records import Sample
    from ucagent.core.uq.base import StepContext

    has_local_truth = getattr(task, "has_local_truth", None)
    needed, missing = 0, []
    stack: list[tuple[str, ...]] = [()]
    while stack:
        prefix = stack.pop()
        step = len(prefix) + 1
        if step > instance.n_steps:
            continue
        needed += 1
        batch = batches.get((instance.instance_id, step, prefix))
        if batch is None:
            missing.append((step, prefix))
            continue
        current = prefix[-1] if prefix else task.initial_context(instance)
        samples = [
            Sample(sample_index=j, text=a, answer=a, confidence=c)
            for j, (a, c) in enumerate(zip(*batch, strict=True))
        ]
        context = StepContext(
            instance_id=instance.instance_id,
            step=step,
            attempt=0,
            current=current,
            n_steps=instance.n_steps,
        )
        outs = {estimator.estimate(samples, context).committed}
        if has_local_truth is None or has_local_truth(instance, step, current):
            outs.add(task.local_truth(instance, step, current))
        stack.extend((*prefix, o) for o in sorted(outs))
    return needed, missing


def states(study: Study) -> dict[str, Any]:
    """Per benchmark and split: prompts the study can reach, and how many are not recorded."""
    from ucagent.core.uq.base import make_estimator
    from ucagent.core.uq.equivalence import make_judge
    from ucagent.experiments.config import ExperimentConfig
    from ucagent.experiments.runner import build_task

    out: dict[str, Any] = {"benchmarks": {}}
    for bench in study.benches:
        base = recorded_config(bench)["base"]
        cfg = ExperimentConfig.model_validate(base)
        batches, split_of = recorded_batches(study, bench, cfg.llm.K)
        estimator = make_estimator(cfg.uq.estimator, make_judge(cfg.uq.equivalence, llm=None))
        rows = {}
        for split in ("calib", "test"):
            task = build_task(cfg.model_copy(update={"split": split}))
            ids = sorted(i for i, s in split_of.items() if s == split)
            needed, missing, questions = 0, 0, 0
            examples: list[str] = []
            for iid in ids:
                n, miss = reachable(task, estimator, task.get_instance(iid), batches)
                needed, missing, questions = needed + n, missing + len(miss), questions + 1
                examples += [f"{iid} step {s} after {list(p)}" for s, p in miss][:2]
            rows[split] = {
                "questions": questions,
                "prompts": needed,
                "not_recorded": missing,
                "examples": examples[:5],
            }
        out["benchmarks"][bench.key] = rows
    out["holds"] = all(
        r["not_recorded"] == 0 and r["questions"] > 0
        for rows in out["benchmarks"].values()
        for r in rows.values()
    )
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "states.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# --- reading runs -------------------------------------------------------------------------


def manifest(study: Study, suite_id: str) -> pd.DataFrame:
    frame = pd.read_csv(study.results / suite_id / "manifest.csv")
    frame["variant"] = frame["variant"].astype(str)
    frame["label"] = frame["label"].astype(str)
    return frame


_FRAMES: dict[str, pd.DataFrame] = {}


def per_question(path: str | Path) -> pd.DataFrame:
    """Per question of one run: cost, wrong final answer, first and second reviews."""
    key = str(path)
    if key not in _FRAMES:
        raw = pd.read_parquet(
            key, columns=["instance_id", "total_cost", "final_correct", "interventions_json"]
        )
        first, second = [], []
        for text in raw["interventions_json"]:
            asks = [iv for iv in json.loads(text) if iv["action"] == "ask_human"]
            first.append(sum(int(iv["attempt"]) == 0 for iv in asks))
            second.append(sum(int(iv["attempt"]) > 0 for iv in asks))
        _FRAMES[key] = pd.DataFrame(
            {
                "cost": raw["total_cost"].astype(float).to_numpy(),
                "wrong": (~raw["final_correct"].astype(bool)).astype(float).to_numpy(),
                "first": first,
                "second": second,
            },
            index=raw["instance_id"].astype(str),
        )
    return _FRAMES[key]


def calibration_rows(
    study: Study, bench: Bench, kind: str, variant: str, policy: str
) -> pd.DataFrame:
    """The calibration runs of one arm under one reviewer, knob 0 first."""
    rows = manifest(study, study.suite(bench, kind))
    rows = rows[(rows["variant"] == variant) & (rows["policy"] == policy)]
    rows = rows[(rows["split"] == "calib") & rows["label"].isin(["grid", ZERO])]
    return rows.dropna(subset=["knob"]).sort_values("knob").reset_index(drop=True)


def walked_grid(study: Study, bench: Bench, kind: str, policy: str) -> list[float]:
    """The knobs Learn-then-Test walks: knob 0, then the configured grid."""
    from ucagent.experiments.suite import configured_knobs

    grid = configured_knobs(study.results / study.suite(bench, kind), policy) or []
    return grid if any(abs(g) < 1e-12 for g in grid) else [0.0, *grid]


def select(
    study: Study, bench: Bench, kind: str, variant: str, policy: str, alpha: float
) -> dict[str, Any]:
    """Fixed-sequence Learn-then-Test on one arm's calibration runs under one reviewer."""
    from ucagent.core.control.ltt import calibrate_knob

    rows = calibration_rows(study, bench, kind, variant, policy)
    out: dict[str, Any] = {
        "bench": bench.key,
        "kind": kind,
        "variant": variant,
        "policy": policy,
        "alpha": alpha,
        "feasible": False,
    }
    if rows.empty:
        return {**out, "runs": 0}
    points = [
        (float(k), int(n), round(float(e) * int(n)))
        for k, n, e in zip(rows["knob"], rows["n"], rows["final_error"], strict=True)
    ]
    res = calibrate_knob(
        policy,
        points,
        alpha=alpha,
        delta=DELTA,
        pvalue="binomial",
        seed=0,
        grid=walked_grid(study, bench, kind, policy),
    )
    out["runs"] = len(rows)
    if res.feasible and res.knob_star is not None:
        row = rows[(rows["knob"] - float(res.knob_star)).abs() <= 1e-12].iloc[0]
        out.update(
            feasible=True,
            knob=float(res.knob_star),
            calib_errors=round(float(row["final_error"]) * int(row["n"])),
            n_calib=int(row["n"]),
            calib_cost=float(row["total_cost"]),
            calib_path=str(row["path"]),
        )
    return out


def suite_arms(study: Study, kind: str) -> tuple[str, ...]:
    return {"1": study.arms_one, "2": study.arms_two, "b": (RULE2,)}[kind]


def selections(study: Study) -> list[dict[str, Any]]:
    out = []
    for bench in study.benches:
        for kind in ("1", "2", "b"):
            for var in study.variants(kind):
                for policy in suite_arms(study, kind):
                    for alpha in study.targets:
                        out.append(select(study, bench, kind, var.label, policy, alpha))
    return out


def test_points(
    study: Study, chosen: Sequence[Mapping[str, Any]], bench: Bench
) -> list[dict[str, Any]]:
    """The test runs of one benchmark: each (arm, reviewer, knob) once.

    The selected knobs; the knobs the gate and random review select for a perfect reviewer,
    under every fallible one (what a knob chosen for a perfect reviewer does); and every step
    reviewed once, under every reviewer (the floor of one review).
    """
    points: set[tuple[str, str, str, float]] = set()
    for s in chosen:
        if s["bench"] == bench.key and s["feasible"]:
            points.add((s["kind"], s["variant"], s["policy"], float(s["knob"])))
    perfect = tag(0.0)
    for s in chosen:
        if s["bench"] != bench.key or not s["feasible"] or s["variant"] != perfect:
            continue
        if s["policy"] in (GATE, RANDOM):
            for var in study.variants("1"):
                points.add(("1", var.label, s["policy"], float(s["knob"])))
    for var in study.variants("1"):
        points.add(("1", var.label, RANDOM, 0.0))
    return [
        {
            "policy": policy,
            "label": variant,
            "knob": knob,
            "overrides": study.var(kind, variant).overrides(kind),
        }
        for kind, variant, policy, knob in sorted(points)
    ]


def test_config(study: Study, chosen: Sequence[Mapping[str, Any]], bench: Bench) -> dict[str, Any]:
    data = recorded_config(bench)
    suite_id = study.suite(bench, "test")
    base = data["base"]
    base["run_id"] = suite_id
    base.setdefault("uq", {})["artifact"] = str(
        study.results / bench.recorded / "artifacts/seed0.json"
    )
    return {
        "kind": "suite",
        "suite_id": suite_id,
        "base": base,
        "policies": {},
        "seeds": [0],
        "splits": ["test"],
        "extra_points": test_points(study, chosen, bench),
        "fit_artifact": False,
    }


def write_selection(study: Study) -> list[dict[str, Any]]:
    """Registration B: the selections, and one test config per benchmark."""
    chosen = selections(study)
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "selection.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    for bench in study.benches:
        path = study.configs / f"{study.suite(bench, 'test')}.yaml"
        header = (
            "# Written by scripts/reviewer_study.py --select: the knobs selected on calibration\n"
            "# (registration B), run on the test split only, with no model call allowed.\n"
        )
        data = test_config(study, chosen, bench)
        path.write_text(header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return chosen


def load_selection(study: Study) -> list[dict[str, Any]]:
    data = json.loads((study.out / "selection.json").read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


# --- the identity check ---------------------------------------------------------------------


def _steps(path: str | Path) -> dict[str, tuple[Any, ...]]:
    """Per question of one run: everything a reviewer who never misses must leave unchanged."""
    raw = pd.read_parquet(
        str(path),
        columns=[
            "instance_id",
            "final_answer",
            "final_correct",
            "total_cost",
            "steps_json",
            "interventions_json",
        ],
    )
    out = {}
    for iid, answer, correct, cost, steps, ivs in raw.itertuples(index=False):
        out[str(iid)] = (
            answer,
            bool(correct),
            float(cost),
            tuple((s["answer"], s["eps"], s["source"]) for s in json.loads(steps)),
            tuple((i["step"], i["attempt"], i["action"]) for i in json.loads(ivs)),
        )
    return out


def perfect_reviewer_check(study: Study, bench: Bench) -> dict[str, Any]:
    """Miss rate 0 through the new reviewer against the recorded gate and random review."""
    recorded = pd.read_csv(study.results / bench.recorded / "manifest.csv")
    recorded = recorded[(recorded["split"] == "calib") & (recorded["label"] == "grid")]
    compared, differing = 0, []
    for policy in (GATE, RANDOM):
        if policy not in study.arms_one:
            continue
        new = calibration_rows(study, bench, "1", tag(0.0), policy)
        new = new[new["label"] == "grid"]
        old = recorded[recorded["policy"] == policy]
        for _, row in new.iterrows():
            match = old[(old["knob"] - float(row["knob"])).abs() <= 1e-12]
            if len(match) != 1:
                differing.append(f"{policy} at {row['knob']:g}: {len(match)} recorded runs")
                continue
            compared += 1
            if _steps(match.iloc[0]["path"]) != _steps(row["path"]):
                differing.append(f"{policy} at {row['knob']:g}")
    return {
        "runs_compared": compared,
        "differing": differing,
        "holds": compared > 0 and not differing,
    }


def t0(study: Study) -> dict[str, Any]:
    """Recorded suites replay under the new code; a reviewer who never misses changes nothing."""
    script = Path(__file__).resolve().parent / "replay_check.py"
    out: dict[str, Any] = {"benchmarks": {}}
    for bench in study.benches:
        row: dict[str, Any] = {}
        identity = study.results / study.suite(bench, "id")
        if study.replay_check and (identity / "manifest.csv").exists():
            proc = subprocess.run(
                # --changed with no policy: every recorded controller must replay identically
                [
                    sys.executable,
                    str(script),
                    str(study.results / bench.recorded),
                    str(identity),
                    "--changed",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            row["replay_check_exit"] = proc.returncode
            row["replay_check"] = proc.stdout.splitlines()[-12:]
        one = study.results / study.suite(bench, "1") / "manifest.csv"
        if one.exists():
            row["perfect_reviewer"] = perfect_reviewer_check(study, bench)
        out["benchmarks"][bench.key] = row
    out["holds"] = all(
        row.get("replay_check_exit", 0 if not study.replay_check else None) == 0
        and row.get("perfect_reviewer", {}).get("holds") is True
        for row in out["benchmarks"].values()
    )
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "t0.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# --- the readout ----------------------------------------------------------------------------


def question_clusters(study: Study, bench: Bench, split: str) -> dict[str, Hashable]:
    """Questions that share a sub-question or a report page form a cluster (robustness.py)."""
    from ucagent.experiments.config import ExperimentConfig
    from ucagent.experiments.runner import build_task

    cfg = ExperimentConfig.model_validate({**recorded_config(bench)["base"], "split": split})
    task = build_task(cfg)
    ids = [i.instance_id for i in task.instances(split)]
    try:
        keyfn = robustness.cluster_keys(bench.task)
    except KeyError:
        return {i: i for i in ids}
    groups = robustness.clusters({i: keyfn(task.get_instance(i)) for i in ids})
    return {i: n for n, group in enumerate(groups) for i in group}


def test_row(
    study: Study, bench: Bench, variant: str, policy: str, knob: float
) -> pd.Series | None:
    rows = manifest(study, study.suite(bench, "test"))
    rows = rows[(rows["label"] == variant) & (rows["policy"] == policy)]
    rows = rows[(rows["knob"] - knob).abs() <= 1e-12]
    return rows.iloc[0] if len(rows) == 1 else None


def cell(study: Study, bench: Bench, sel: Mapping[str, Any]) -> dict[str, Any]:
    """One selection with its held-out reading."""
    out = dict(sel)
    out.pop("calib_path", None)
    if not sel["feasible"]:
        return out
    row = test_row(study, bench, sel["variant"], sel["policy"], float(sel["knob"]))
    if row is None:
        return {**out, "test_missing": True}
    frame = per_question(row["path"])
    n = len(frame)
    out.update(
        n_test=n,
        test_errors=int(frame["wrong"].sum()),
        test_error=float(frame["wrong"].mean()),
        test_cost=float(frame["cost"].mean()),
        test_first=float(frame["first"].mean()),
        test_second=float(frame["second"].mean()),
        bound=tc.bound(float(sel["alpha"]), n),
        test_path=str(row["path"]),
    )
    out["above_bound"] = out["test_error"] > out["bound"]
    return out


def cells(study: Study, chosen: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_key = {b.key: b for b in study.benches}
    return [cell(study, by_key[s["bench"]], s) for s in chosen]


class Reader:
    """Looks cells up by benchmark, reviewer, arm and target."""

    def __init__(self, study: Study, rows: Sequence[Mapping[str, Any]]) -> None:
        self.study = study
        self.rows = {(r["bench"], r["variant"], r["policy"], float(r["alpha"])): r for r in rows}

    def get(self, bench: str, variant: str, policy: str, alpha: float) -> Mapping[str, Any]:
        return self.rows.get((bench, variant, policy, float(alpha)), {"feasible": False})

    def selected(self, bench: str, variant: str, policy: str, alpha: float) -> bool:
        row = self.get(bench, variant, policy, alpha)
        return bool(row.get("feasible")) and "test_cost" in row

    def best_simple(self, bench: str, variant: str, alpha: float) -> str | None:
        """The simple rule with the lowest calibration cost among those selected."""
        rows = [(p, self.get(bench, variant, p, alpha)) for p in SIMPLE if p in self.arms()]
        rows = [(p, r) for p, r in rows if r.get("feasible") and "test_cost" in r]
        return min(rows, key=lambda pr: pr[1]["calib_cost"])[0] if rows else None

    def best_two(self, bench: str, variant: str, alpha: float) -> str | None:
        """The two-review arm with the lowest calibration cost among those selected."""
        rows = [(p, self.get(bench, variant, p, alpha)) for p in self.study.arms_two]
        rows = [(p, r) for p, r in rows if r.get("feasible") and "test_cost" in r]
        return min(rows, key=lambda pr: pr[1]["calib_cost"])[0] if rows else None

    def arms(self) -> tuple[str, ...]:
        return (*self.study.arms_one, *self.study.arms_two)


def paired(
    study: Study,
    reader: Reader,
    bench: Bench,
    variants: Sequence[str],
    a: str | None,
    b: str | None,
    alpha: float,
    clusters: Mapping[str, Hashable],
    b_variants: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Held-out cost of arm ``a`` minus arm ``b``, pooled over reviewers where both are selected.

    Per question the difference is averaged over those reviewers; the interval resamples
    question clusters. ``b_variants`` names arm ``b``'s reviewers when they differ from arm
    ``a``'s (the gate under independent misses against an arm under correlated ones).
    """
    b_variants = list(b_variants or variants)
    both = [
        (va, vb)
        for va, vb in zip(variants, b_variants, strict=True)
        if a
        and b
        and reader.selected(bench.key, va, a, alpha)
        and reader.selected(bench.key, vb, b, alpha)
    ]
    out: dict[str, Any] = {
        "a": a,
        "b": b,
        "alpha": alpha,
        "variants": list(variants),
        "both_selected": len(both),
        "only_a": sum(
            bool(a)
            and reader.selected(bench.key, va, a, alpha)
            and not (b and reader.selected(bench.key, vb, b, alpha))
            for va, vb in zip(variants, b_variants, strict=True)
        ),
        "only_b": sum(
            bool(b)
            and reader.selected(bench.key, vb, b, alpha)
            and not (a and reader.selected(bench.key, va, a, alpha))
            for va, vb in zip(variants, b_variants, strict=True)
        ),
    }
    if not both:
        return out
    assert a is not None and b is not None
    cost_a = sum(
        per_question(reader.get(bench.key, va, a, alpha)["test_path"])["cost"] for va, _ in both
    )
    cost_b = sum(
        per_question(reader.get(bench.key, vb, b, alpha)["test_path"])["cost"] for _, vb in both
    )
    wrong_a = sum(
        per_question(reader.get(bench.key, va, a, alpha)["test_path"])["wrong"] for va, _ in both
    )
    wrong_b = sum(
        per_question(reader.get(bench.key, vb, b, alpha)["test_path"])["wrong"] for _, vb in both
    )
    cost_a, cost_b = cost_a / len(both), cost_b / len(both)
    mean, lo, hi = tc.paired_bootstrap(
        cost_a, cost_b, {str(k): str(v) for k, v in clusters.items()}, resamples=study.bootstrap
    )
    out.update(
        cost_a=float(cost_a.mean()),
        cost_b=float(cost_b.mean()),
        diff=mean,
        lo=lo,
        hi=hi,
        wrong_a=float(wrong_a.sum()) / len(both),
        wrong_b=float(wrong_b.sum()) / len(both),
    )
    return out


def calibration_arrays(
    study: Study, bench: Bench, kind: str, variant: str, policy: str
) -> dict[str, Any]:
    """Per question and knob on calibration: cost and wrong final answer (knob 0 first)."""
    rows = calibration_rows(study, bench, kind, variant, policy)
    frames = [per_question(p) for p in rows["path"]]
    ids = sorted(
        frames[0].index
    )  # one order for every arm, whatever order the runs were written in
    return {
        "ids": ids,
        "knobs": rows["knob"].astype(float).to_numpy(),
        "cost": np.array([f.loc[ids, "cost"].to_numpy() for f in frames]),
        "wrong": np.array([f.loc[ids, "wrong"].to_numpy() for f in frames]),
        "grid": walked_grid(study, bench, kind, policy),
    }


def resample_picks(
    study: Study, clusters: Mapping[str, Hashable], ids: Sequence[str]
) -> list[np.ndarray]:
    """Question indices of every resample: clusters drawn with replacement (seeded)."""
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for position, iid in enumerate(ids):
        groups[clusters[iid]].append(position)
    members = [np.array(g) for g in groups.values()]
    rng = np.random.default_rng(0)
    return [
        np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        for _ in range(study.resamples)
    ]


def resampled_costs(
    arrays: Mapping[str, Any], picks: Sequence[np.ndarray], alpha: float
) -> np.ndarray:
    """Calibration cost at the selection redone on every resample (nan: no selection)."""
    out = np.full(len(picks), np.nan)
    for r, pick in enumerate(picks):
        errors = arrays["wrong"][:, pick].sum(axis=1).astype(int)
        choice = tc.ltt_choice(arrays["knobs"], errors, len(pick), alpha, arrays["grid"])
        if choice is not None:
            out[r] = arrays["cost"][choice, pick].mean()
    return out


def resampled(
    study: Study,
    bench: Bench,
    variants: Sequence[str],
    alpha: float,
    clusters: Mapping[str, Hashable],
    simple_variants: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The controller against the gate and against the best simple rule, selection redone.

    Per reviewer and resample of the calibration questions: is the two-review controller
    selected, is it cheaper than the gate (or selected where the gate is not), and is it
    cheaper than the cheapest simple rule of that resample. Shares are over reviewers times
    resamples.
    """
    wins_gate, wins_simple, n = 0, 0, 0
    selected = {
        p: 0 for p in (GATE, RULE2, *BANDS, CHECK) if p in (*study.arms_one, *study.arms_two)
    }
    simple_variants = list(simple_variants or variants)
    for variant, gate_variant in zip(variants, simple_variants, strict=True):
        costs = {}
        picks = None
        for policy in selected:
            kind = study.kind_of(policy)
            arrays = calibration_arrays(
                study, bench, kind, gate_variant if kind == "1" else variant, policy
            )
            if picks is None:
                picks = resample_picks(study, clusters, arrays["ids"])
            costs[policy] = resampled_costs(arrays, picks, alpha)
            selected[policy] += int(np.isfinite(costs[policy]).sum())
        rule, gate = costs[RULE2], costs[GATE]
        simple = np.fmin.reduce(
            [costs[p] for p in SIMPLE if p in costs]
        )  # nan only if none selected
        has = np.isfinite(rule)
        wins_gate += int((has & (~np.isfinite(gate) | (rule < gate - 1e-12))).sum())
        wins_simple += int((has & (~np.isfinite(simple) | (rule < simple - 1e-12))).sum())
        n += len(rule)
    return {
        "alpha": alpha,
        "variants": list(variants),
        "resamples": n,
        "share_cheaper_than_gate": wins_gate / n if n else None,
        "share_cheaper_than_best_simple": wins_simple / n if n else None,
        "share_selected": {p: v / n for p, v in selected.items()} if n else {},
    }


def miss_share(study: Study, bench: Bench, variant: str) -> dict[str, Any]:
    """What the simulated reviewer did where every step is reviewed once (calibration)."""
    rows = calibration_rows(study, bench, "1", variant, RANDOM)
    rows = rows[rows["knob"].abs() <= 1e-12]
    if rows.empty:
        return {}
    raw = pd.read_parquet(str(rows.iloc[0]["path"]), columns=["steps_json", "final_correct"])
    misses = fixes = 0
    for text in raw["steps_json"]:
        for step in json.loads(text):
            if step["source"] != "human":
                continue
            accepted = step["extra"].get("review_accepted", 1.0) >= 0.5
            if not accepted:
                fixes += 1  # reviewers here never spoil: a changed answer was a wrong one
            elif step.get("locally_correct") is False:
                misses += 1
    total = misses + fixes
    return {
        "misses": misses,
        "wrong_answers_reviewed": total,
        "share": misses / total if total else None,
        "calib_errors": int((~raw["final_correct"].astype(bool)).sum()),
    }


def floor_on_test(study: Study, bench: Bench, variant: str) -> int | None:
    row = test_row(study, bench, variant, RANDOM, 0.0)
    return None if row is None else int(per_question(row["path"])["wrong"].sum())


def second_reviews(study: Study, bench: Bench, kind: str, variant: str, policy: str) -> int:
    """Second reviews over a whole calibration grid of one arm."""
    rows = calibration_rows(study, bench, kind, variant, policy)
    return int(sum(per_question(p)["second"].sum() for p in rows["path"]))


def uncontrolled(study: Study, bench: Bench) -> dict[str, int]:
    rows = pd.read_csv(study.results / bench.recorded / "manifest.csv")
    rows = rows[rows["policy"] == "none"]
    return {
        str(r["split"]): round(float(r["final_error"]) * int(r["n"]))
        for _, r in rows.iterrows()
        if r["split"] in ("calib", "test")
    }


def perfect_knob(study: Study, reader: Reader, bench: Bench) -> list[dict[str, Any]]:
    """The knob selected for a perfect reviewer, read under each fallible one."""
    out = []
    for policy in (GATE, RANDOM):
        for alpha in study.targets:
            sel = reader.get(bench.key, tag(0.0), policy, alpha)
            if not sel.get("feasible"):
                continue
            for var in study.variants("1"):
                row = test_row(study, bench, var.label, policy, float(sel["knob"]))
                if row is None:
                    continue
                frame = per_question(row["path"])
                out.append(
                    {
                        "policy": policy,
                        "alpha": alpha,
                        "knob": float(sel["knob"]),
                        "variant": var.label,
                        "test_errors": int(frame["wrong"].sum()),
                        "test_error": float(frame["wrong"].mean()),
                        "n_test": len(frame),
                    }
                )
    return out


def readout(study: Study) -> dict[str, Any]:
    """Everything the report prints, from the run records."""
    chosen = load_selection(study)
    rows = cells(study, chosen)
    reader = Reader(study, rows)
    draws = study.draw_labels()
    out: dict[str, Any] = {
        "cells": [{k: v for k, v in r.items() if k != "test_path"} for r in rows]
    }
    out["benchmarks"] = {}
    for bench in study.benches:
        calib_clusters = question_clusters(study, bench, "calib")
        test_clusters = question_clusters(study, bench, "test")
        b: dict[str, Any] = {"label": bench.label, "uncontrolled": uncontrolled(study, bench)}
        b["reviewer"] = {
            v.label: {
                **miss_share(study, bench, v.label),
                "test_errors_all_reviewed": floor_on_test(study, bench, v.label),
            }
            for v in study.variants("1")
        }
        b["perfect_knob"] = perfect_knob(study, reader, bench)
        groups = {tag(m): [tag(m)] for m in study.rates}
        groups[tag(study.primary) + " pooled"] = draws
        comparisons = []
        for name, variants in groups.items():
            for alpha in study.targets:
                best = [reader.best_simple(bench.key, v, alpha) for v in variants]
                pairs = [
                    ("controller - gate", RULE2, GATE),
                    ("controller - gate applied again", RULE2, CHECK),
                    ("gate - random review", GATE, RANDOM),
                    ("controller, one review - gate", RULE1, GATE),
                    *((f"controller - {ARM_LABEL[p]}", RULE2, p) for p in BANDS),
                ]
                for title, a, other in pairs:
                    if a not in reader.arms() or other not in reader.arms():
                        continue
                    row = paired(study, reader, bench, variants, a, other, alpha, test_clusters)
                    comparisons.append({"reviewers": name, "comparison": title, **row})
                # the best simple rule is chosen per reviewer, on calibration
                if len(variants) == 1:
                    row = paired(
                        study, reader, bench, variants, RULE2, best[0], alpha, test_clusters
                    )
                    comparisons.append(
                        {"reviewers": name, "comparison": "controller - best simple rule", **row}
                    )
                else:
                    comparisons.append(
                        {
                            "reviewers": name,
                            "comparison": "controller - best simple rule",
                            **pooled_best(
                                study, reader, bench, variants, best, alpha, test_clusters
                            ),
                        }
                    )
        b["comparisons"] = comparisons
        b["resampled"] = [
            {"reviewers": name, **resampled(study, bench, variants, alpha, calib_clusters)}
            for name, variants in groups.items()
            for alpha in study.targets
        ]
        b["sensitivity"] = sensitivity(study, reader, bench, test_clusters, calib_clusters)
        out["benchmarks"][bench.key] = b
    out["predictions"] = predictions(study, reader, out)
    out["claims"] = claims(study, reader, out)
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "readout.json").write_text(
        json.dumps(out, indent=1, default=float), encoding="utf-8"
    )
    return out


def pooled_best(
    study: Study,
    reader: Reader,
    bench: Bench,
    variants: Sequence[str],
    best: Sequence[str | None],
    alpha: float,
    clusters: Mapping[str, Hashable],
) -> dict[str, Any]:
    """The controller against each reviewer's best simple rule, pooled over reviewers."""
    both = [
        (v, p)
        for v, p in zip(variants, best, strict=True)
        if p
        and reader.selected(bench.key, v, RULE2, alpha)
        and reader.selected(bench.key, v, p, alpha)
    ]
    out: dict[str, Any] = {
        "a": RULE2,
        "b": "best simple rule",
        "alpha": alpha,
        "variants": list(variants),
        "best": list(best),
        "both_selected": len(both),
        "only_a": sum(
            reader.selected(bench.key, v, RULE2, alpha) and not p
            for v, p in zip(variants, best, strict=True)
        ),
        "only_b": sum(
            bool(p) and not reader.selected(bench.key, v, RULE2, alpha)
            for v, p in zip(variants, best, strict=True)
        ),
    }
    if not both:
        return out
    cost_a = sum(
        per_question(reader.get(bench.key, v, RULE2, alpha)["test_path"])["cost"] for v, _ in both
    )
    cost_b = sum(
        per_question(reader.get(bench.key, v, p, alpha)["test_path"])["cost"] for v, p in both
    )
    cost_a, cost_b = cost_a / len(both), cost_b / len(both)
    mean, lo, hi = tc.paired_bootstrap(
        cost_a, cost_b, {str(k): str(v) for k, v in clusters.items()}, resamples=study.bootstrap
    )
    out.update(cost_a=float(cost_a.mean()), cost_b=float(cost_b.mean()), diff=mean, lo=lo, hi=hi)
    return out


def sensitivity(
    study: Study,
    reader: Reader,
    bench: Bench,
    test_clusters: Mapping[str, Hashable],
    calib_clusters: Mapping[str, Hashable],
) -> dict[str, Any]:
    """A misjudged miss rate, and a second reviewer who repeats the first one's misses."""
    base = tag(study.primary)
    out: dict[str, Any] = {"belief": [], "repeat": []}
    for belief in study.beliefs:
        label = study.belief_label(belief)
        for alpha in study.targets:
            told = reader.get(bench.key, label, RULE2, alpha)
            knows = reader.get(bench.key, base, RULE2, alpha)
            out["belief"].append(
                {
                    "belief": belief,
                    "alpha": alpha,
                    "selected": reader.selected(bench.key, label, RULE2, alpha),
                    "test_cost": told.get("test_cost"),
                    "test_errors": told.get("test_errors"),
                    "above_bound": told.get("above_bound"),
                    "informed_test_cost": knows.get("test_cost"),
                    "second_reviews_on_calibration": second_reviews(
                        study, bench, "b", label, RULE2
                    ),
                }
            )
    again = study.repeat_label()
    for alpha in study.targets:
        for policy in (RULE2, *BANDS):
            if policy not in study.arms_two:
                continue
            independent = paired(study, reader, bench, [base], policy, GATE, alpha, test_clusters)
            correlated = paired(
                study, reader, bench, [again], policy, GATE, alpha, test_clusters, b_variants=[base]
            )
            out["repeat"].append(
                {
                    "policy": policy,
                    "alpha": alpha,
                    "independent": independent,
                    "correlated": correlated,
                }
            )
    return out


# --- predictions and claims -------------------------------------------------------------------


def _verdict(holds: bool | None) -> str:
    return "not evaluated" if holds is None else "holds" if holds else "fails"


def predictions(study: Study, reader: Reader, out: Mapping[str, Any]) -> dict[str, Any]:
    """R1 to R13 of docs/next_steps/PREDICTIONS_REVIEWER.md, each from the readings."""
    benches = {b.key: b for b in study.benches}
    keys = list(benches)
    p0, p1, p2 = tag(0.0), tag(study.rates[0]), tag(study.rates[-1])
    primary = tag(study.primary)
    cost_t, reach_t = study.cost_target, study.reach_target
    res: dict[str, Any] = {}

    def comparison(bench: str, reviewers: str, title: str, alpha: float) -> Mapping[str, Any]:
        for row in out["benchmarks"][bench]["comparisons"]:
            if (
                row["reviewers"] == reviewers
                and row["comparison"] == title
                and row["alpha"] == alpha
            ):
                return row
        return {}

    # R1: identity
    t0_path = study.out / "t0.json"
    t0_data = json.loads(t0_path.read_text(encoding="utf-8")) if t0_path.exists() else {}
    res["R1"] = {
        "holds": t0_data.get("holds"),
        "detail": {
            k: v.get("perfect_reviewer", {}) for k, v in t0_data.get("benchmarks", {}).items()
        },
    }

    # R2: the realised miss share is within three standard errors of the rate
    rows = []
    for key in keys:
        for m in study.rates:
            r = out["benchmarks"][key]["reviewer"].get(tag(m), {})
            n, share = r.get("wrong_answers_reviewed"), r.get("share")
            if not n or share is None:
                rows.append({"bench": key, "rate": m, "ok": None})
                continue
            se = float(np.sqrt(m * (1 - m) / n))
            rows.append(
                {
                    "bench": key,
                    "rate": m,
                    "share": share,
                    "n": n,
                    "se": se,
                    "ok": abs(share - m) <= 3 * se,
                }
            )
    res["R2"] = {
        "holds": all(r["ok"] for r in rows) if all(r["ok"] is not None for r in rows) else None,
        "detail": rows,
    }

    # R3: the guarantee
    selected = [c for c in out["cells"] if c.get("feasible") and "test_error" in c]
    above = [c for c in selected if c["above_bound"]]
    res["R3"] = {
        "holds": (len(above) <= 0.05 * len(selected)) if selected else None,
        "selections": len(selected),
        "above_bound": len(above),
        "which": [
            (c["bench"], c["variant"], c["policy"], c["alpha"], c["test_errors"]) for c in above
        ],
    }

    # R4: a knob chosen for a perfect reviewer, kept under a fallible one
    def kept(bench: str, variant: str) -> float | None:
        for row in out["benchmarks"][bench]["perfect_knob"]:
            if row["policy"] == GATE and row["alpha"] == cost_t and row["variant"] == variant:
                return float(row["test_error"])
        return None

    detail = {k: {tag(m): kept(k, tag(m)) for m in study.rates} for k in keys}
    hard = [k for k in keys if benches[k].task in ("musique", "finqa")]
    soft = [k for k in keys if k not in hard]
    mid, top = tag(study.primary), p2
    known = all(detail[k][v] is not None for k in keys for v in (mid, top))
    res["R4"] = {
        "holds": None
        if not known
        else (
            any(detail[k][mid] > cost_t for k in hard)
            and all(detail[k][top] > cost_t for k in hard)
            and all(
                detail[k][v] <= cost_t
                for k in soft
                for v in (p1, mid)
                if detail[k].get(v) is not None
            )
        ),
        "detail": detail,
    }

    # R5: one review has a floor
    def none_selected(bench: str, variant: str, alpha: float) -> bool:
        return not any(reader.selected(bench, variant, p, alpha) for p in study.arms_one)

    cells_ = [(k, mid) for k in hard] + [(k, top) for k in keys]
    floor = {f"{k} {v}": none_selected(k, v, reach_t) for k, v in cells_}
    res["R5"] = {"holds": sum(floor.values()) >= len(floor) - 1, "detail": floor}

    # R6: selective review still beats random review
    detail6 = {}
    for k in keys:
        row = comparison(k, p1, "gate - random review", cost_t)
        detail6[k] = {"diff": row.get("diff"), "lo": row.get("lo"), "hi": row.get("hi")}
    known6 = all(v["diff"] is not None for v in detail6.values())
    res["R6"] = {
        "holds": all(v["diff"] < 0 for v in detail6.values()) if known6 else None,
        "detail": detail6,
    }

    # R7: with one review the controller ties with the gate
    diffs = []
    for k in keys:
        for v in (p0, *(tag(m) for m in study.rates)):
            for alpha in study.targets:
                if reader.selected(k, v, RULE1, alpha) and reader.selected(k, v, GATE, alpha):
                    a, g = reader.get(k, v, RULE1, alpha), reader.get(k, v, GATE, alpha)
                    diffs.append(
                        {
                            "bench": k,
                            "variant": v,
                            "alpha": alpha,
                            "diff": a["test_cost"] - g["test_cost"],
                        }
                    )
    close = [d for d in diffs if abs(d["diff"]) <= 0.10]
    res["R7"] = {
        "holds": (len(close) >= 0.8 * len(diffs)) if diffs else None,
        "cells": len(diffs),
        "within_0.10": len(close),
        "outside": [d for d in diffs if abs(d["diff"]) > 0.10],
    }

    # R8: reach
    reach = {k: reader.selected(k, primary, RULE2, reach_t) for k in keys}
    res["R8"] = {"holds": sum(reach.values()) >= len(keys) - 1, "detail": reach}

    # R9: cost at the cost target under the weakest reviewer
    detail9 = {}
    for k in keys:
        if benches[k].key not in ("finqa", "twowiki") and len(keys) > 2:
            continue
        best = reader.best_two(k, top, cost_t)
        gate = reader.get(k, top, GATE, cost_t)
        two = reader.get(k, top, best, cost_t) if best else {}
        gate_cost, two_cost = gate.get("test_cost"), two.get("test_cost")
        ok = two_cost is not None and (gate_cost is None or two_cost < 0.5 * gate_cost)
        detail9[k] = {"best": best, "two_review_cost": two_cost, "gate_cost": gate_cost, "ok": ok}
    res["R9"] = {
        "holds": all(v["ok"] for v in detail9.values()) if detail9 else None,
        "detail": detail9,
    }

    # R10: cost at the primary reading
    detail10 = {}
    for k in keys:
        row = comparison(k, primary + " pooled", "controller - gate", cost_t)
        cheaper = (row.get("diff") is not None and row["diff"] < 0) or (
            row.get("only_a", 0) >= 3 and not row.get("both_selected")
        )
        detail10[k] = {
            **{x: row.get(x) for x in ("diff", "lo", "hi", "both_selected", "only_a", "only_b")},
            "cheaper": bool(cheaper),
        }
    wins = [k for k, v in detail10.items() if v["cheaper"]]
    finqa = [k for k in keys if benches[k].task == "finqa"]
    res["R10"] = {"holds": all(k in wins for k in finqa) and len(wins) >= 2, "detail": detail10}

    # R11: a tie with the best simple rule and with the gate applied again
    ties, total = 0, 0
    detail11 = []
    for k in keys:
        for reviewers in (
            *(tag(m) for m in study.rates if m != study.primary),
            primary + " pooled",
        ):
            for alpha in study.targets:
                for title in ("controller - best simple rule", "controller - gate applied again"):
                    row = comparison(k, reviewers, title, alpha)
                    if row.get("diff") is None:
                        continue
                    total += 1
                    tie = row["lo"] <= 0 <= row["hi"]
                    ties += tie
                    if not tie:
                        detail11.append(
                            {
                                "bench": k,
                                "reviewers": reviewers,
                                "alpha": alpha,
                                "comparison": title,
                                "diff": row["diff"],
                                "lo": row["lo"],
                                "hi": row["hi"],
                            }
                        )
    res["R11"] = {
        "holds": (ties >= 0.75 * total) if total else None,
        "cells": total,
        "ties": ties,
        "not_ties": detail11,
    }

    # R12: a misjudged miss rate
    detail12 = {}
    for k in keys:
        rows12 = [r for r in out["benchmarks"][k]["sensitivity"]["belief"] if r["alpha"] == cost_t]
        zero = [r for r in rows12 if r["belief"] == 0.0]
        others = [r for r in rows12 if r["belief"] != 0.0]
        gaps = [
            abs(r["test_cost"] - r["informed_test_cost"])
            for r in others
            if r["test_cost"] is not None and r["informed_test_cost"] is not None
        ]
        detail12[k] = {
            "second_reviews_believing_0": zero[0]["second_reviews_on_calibration"]
            if zero
            else None,
            "gaps": gaps,
            "close": len(gaps) == len(others) and all(g <= 0.15 for g in gaps),
        }
    no_second = all(v["second_reviews_believing_0"] in (0, None) for v in detail12.values())
    res["R12"] = {
        "holds": no_second and sum(v["close"] for v in detail12.values()) >= len(keys) - 1,
        "detail": detail12,
    }

    # R13: correlated misses shrink the saving
    detail13 = {}
    for k in keys:
        row = next(
            (
                r
                for r in out["benchmarks"][k]["sensitivity"]["repeat"]
                if r["policy"] == RULE2 and r["alpha"] == cost_t
            ),
            None,
        )
        if row is None:
            continue
        ind, cor = row["independent"].get("diff"), row["correlated"].get("diff")
        shrunk = None if ind is None else (cor is None or cor > ind)
        detail13[k] = {"independent": ind, "correlated": cor, "shrunk": shrunk}
    known13 = [v for v in detail13.values() if v["shrunk"] is not None]
    res["R13"] = {
        "holds": (sum(v["shrunk"] for v in known13) >= len(keys) - 1) if known13 else None,
        "detail": detail13,
    }

    for value in res.values():
        value["verdict"] = _verdict(value["holds"])
    return res


def claims(study: Study, reader: Reader, out: Mapping[str, Any]) -> dict[str, Any]:
    """The three claims and their rules, as set in the registration."""
    primary = tag(study.primary) + " pooled"
    draws = study.draw_labels()
    need = max(1, len(draws) - 1)  # "at least four of five" draws
    res: dict[str, Any] = {}

    def rows_of(key: str, name: str, title: str, alpha: float) -> Mapping[str, Any]:
        for row in out["benchmarks"][key]["comparisons"]:
            if row["reviewers"] == name and row["comparison"] == title and row["alpha"] == alpha:
                return row
        return {}

    def resampled_of(key: str, alpha: float) -> Mapping[str, Any]:
        for row in out["benchmarks"][key]["resampled"]:
            if row["reviewers"] == primary and row["alpha"] == alpha:
                return row
        return {}

    # Claim 1: cost against the one-review gate at the primary reading
    one: dict[str, Any] = {}
    for bench in study.benches:
        k, alpha = bench.key, study.cost_target
        row, rs = rows_of(k, primary, "controller - gate", alpha), resampled_of(k, alpha)
        selected = sum(reader.selected(k, v, RULE2, alpha) for v in draws)
        gate_missing = sum(not reader.selected(k, v, GATE, alpha) for v in draws)
        below = row.get("hi") is not None and row["hi"] < 0
        above = row.get("lo") is not None and row["lo"] > 0
        share = rs.get("share_cheaper_than_gate")
        pays = (
            selected >= need
            and (below or gate_missing >= (len(draws) + 1) // 2)
            and share is not None
            and share >= 2 / 3
        )
        one[k] = {
            "controller_selected_draws": selected,
            "gate_unselected_draws": gate_missing,
            "diff": row.get("diff"),
            "lo": row.get("lo"),
            "hi": row.get("hi"),
            "resampled_share": share,
            "pays": bool(pays),
            "gate_reliably_cheaper": bool(above),
        }
    need_benches = max(1, len(study.benches) // 2)
    res["claim1"] = {
        "holds": sum(v["pays"] for v in one.values()) >= need_benches
        and not any(v["gate_reliably_cheaper"] for v in one.values()),
        "detail": one,
    }

    # Claim 2: reach at the strict target
    two: dict[str, Any] = {}
    for bench in study.benches:
        if bench.task == "musique":  # the paper reports no 5 % target for MuSiQue
            continue
        k, alpha = bench.key, study.reach_target
        only = sum(
            reader.selected(k, v, RULE2, alpha) and not reader.selected(k, v, GATE, alpha)
            for v in draws
        )
        two[k] = {"draws_controller_only": only, "reaches": only >= need}
    res["claim2"] = {
        "holds": sum(v["reaches"] for v in two.values()) >= max(1, len(two) - 1) if two else None,
        "detail": two,
    }

    # Claim 3: against the best simple rule (expected not to hold)
    three: dict[str, Any] = {}
    top = tag(study.rates[-1])
    for bench in study.benches:
        k, alpha = bench.key, study.cost_target
        row, rs = (
            rows_of(k, primary, "controller - best simple rule", alpha),
            resampled_of(k, alpha),
        )
        weak = rows_of(k, top, "controller - best simple rule", alpha)
        share = rs.get("share_cheaper_than_best_simple")
        three[k] = {
            "diff": row.get("diff"),
            "lo": row.get("lo"),
            "hi": row.get("hi"),
            "resampled_share": share,
            "diff_at_weakest": weak.get("diff"),
            "wins": bool(
                row.get("hi") is not None
                and row["hi"] < 0
                and share is not None
                and share >= 0.8
                and weak.get("diff") is not None
                and weak["diff"] < 0
            ),
        }
    res["claim3"] = {
        "holds": sum(v["wins"] for v in three.values()) >= max(1, len(study.benches) - 1),
        "detail": three,
    }
    for value in res.values():
        value["verdict"] = _verdict(value["holds"])
    return res


# --- the report -------------------------------------------------------------------------------


def _num(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def _interval(row: Mapping[str, Any]) -> str:
    if row.get("diff") is None:
        only_a, only_b = row.get("only_a", 0), row.get("only_b", 0)
        return f"no pair ({only_a} only the first, {only_b} only the second)"
    return f"{row['diff']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]"


def report(study: Study, out: Mapping[str, Any]) -> str:
    """The Markdown report."""
    reader = Reader(study, out["cells"])
    lines = ["# Reviewers who make mistakes: readout", ""]
    lines += ["## Predictions", "", "| id | verdict |", "|---|---|"]
    lines += [f"| {k} | {v['verdict']} |" for k, v in out["predictions"].items()]
    lines += ["", "## Claims", "", "| claim | verdict |", "|---|---|"]
    lines += [f"| {k} | {v['verdict']} |" for k, v in out["claims"].items()]
    for bench in study.benches:
        b = out["benchmarks"][bench.key]
        lines += [
            "",
            f"## {bench.label}",
            "",
            f"Uncontrolled wrong answers: {b['uncontrolled']}.",
            "",
        ]
        lines += [
            "### The simulated reviewer (every step reviewed once)",
            "",
            "| reviewer | wrong answers reviewed | missed | share "
            "| wrong of calibration | wrong of test |",
            "|---|---|---|---|---|---|",
        ]
        for label, r in b["reviewer"].items():
            lines.append(
                f"| {label} | {r.get('wrong_answers_reviewed', '-')} | {r.get('misses', '-')} | "
                f"{_num(r.get('share'))} | {r.get('calib_errors', '-')} | "
                f"{r.get('test_errors_all_reviewed', '-')} |"
            )
        for alpha in study.targets:
            lines += [
                "",
                f"### Target {alpha:g}",
                "",
                "| reviewer | arm | knob | calibration wrong | test wrong | test cost "
                "| first reviews | second reviews |",
                "|---|---|---|---|---|---|---|---|",
            ]
            variants = list(
                dict.fromkeys(v.label for kind in ("1", "2") for v in study.variants(kind))
            )
            for variant in variants:
                for policy in reader.arms():
                    c = reader.get(bench.key, variant, policy, alpha)
                    if "runs" not in c:
                        continue
                    if not c.get("feasible"):
                        lines.append(
                            f"| {variant} | {ARM_LABEL[policy]} | no selection | | | | | |"
                        )
                        continue
                    mark = " (above its bound)" if c.get("above_bound") else ""
                    lines.append(
                        f"| {variant} | {ARM_LABEL[policy]} | {c['knob']:g} "
                        f"| {c['calib_errors']} | "
                        f"{c.get('test_errors', '-')}{mark} | {_num(c.get('test_cost'))} | "
                        f"{_num(c.get('test_first'), 2)} | {_num(c.get('test_second'), 2)} |"
                    )
        lines += [
            "",
            "### A knob selected for a perfect reviewer, kept",
            "",
            "| arm | target | knob | reviewer | test wrong |",
            "|---|---|---|---|---|",
        ]
        for r in b["perfect_knob"]:
            lines.append(
                f"| {ARM_LABEL[r['policy']]} | {r['alpha']:g} | {r['knob']:g} | {r['variant']} | "
                f"{r['test_errors']} of {r['n_test']} |"
            )
        lines += [
            "",
            "### Held-out cost differences (mean, 95 % interval over question clusters)",
            "",
            "| reviewers | target | comparison | both selected | difference |",
            "|---|---|---|---|---|",
        ]
        for r in b["comparisons"]:
            lines.append(
                f"| {r['reviewers']} | {r['alpha']:g} | {r['comparison']} "
                f"| {r['both_selected']} | {_interval(r)} |"
            )
        lines += [
            "",
            "### Selection redone on resampled calibration questions",
            "",
            "| reviewers | target | controller cheaper than the gate "
            "| cheaper than the best simple rule | selected: gate / controller |",
            "|---|---|---|---|---|",
        ]
        for r in b["resampled"]:
            sel = r["share_selected"]
            lines.append(
                f"| {r['reviewers']} | {r['alpha']:g} | {_num(r['share_cheaper_than_gate'], 2)} | "
                f"{_num(r['share_cheaper_than_best_simple'], 2)} | "
                f"{_num(sel.get(GATE), 2)} / {_num(sel.get(RULE2), 2)} |"
            )
        lines += [
            "",
            "### A misjudged miss rate",
            "",
            "| believed | target | test cost | informed | second reviews on calibration |",
            "|---|---|---|---|---|",
        ]
        for r in b["sensitivity"]["belief"]:
            lines.append(
                f"| {r['belief']:g} | {r['alpha']:g} | {_num(r['test_cost'])} | "
                f"{_num(r['informed_test_cost'])} | {r['second_reviews_on_calibration']} |"
            )
        lines += [
            "",
            "### A second reviewer who repeats the first one's misses",
            "",
            "| arm | target | independent: arm - gate | correlated: arm - gate |",
            "|---|---|---|---|",
        ]
        for r in b["sensitivity"]["repeat"]:
            lines.append(
                f"| {ARM_LABEL[r['policy']]} | {r['alpha']:g} "
                f"| {_interval(r['independent'])} | {_interval(r['correlated'])} |"
            )
    text = "\n".join(lines) + "\n"
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "report.md").write_text(text, encoding="utf-8")
    return text


# --- checks made after the report (2026-12-02) ----------------------------------------------

#: Cells whose calibration curves explain a large difference between arms (bench, reviewer, arm).
CURVES = (
    ("musique", "m10", GATE),
    ("musique", "m10", RULE2),
    ("musique", "m30", GATE),
    ("musique", "m30", RULE2),
    ("finqa", "m20", "review_band2"),
    ("finqa", "m20", CHECK),
    ("finqa", "m20", RULE2),
)


def draw_shares(study: Study, bench: Bench) -> dict[str, Any]:
    """The reviewer's draws at the first two steps of every question, per reviewer seed.

    The share below the primary rate should be that rate, whatever the agent answered there.
    """
    import random

    from ucagent.core.utils import stable_hash

    rows = pd.read_csv(study.results / bench.recorded / "manifest.csv")
    rows = rows[(rows["policy"] == "none") & rows["split"].isin(["calib", "test"])]
    ids = [
        i
        for path in rows["path"]
        for i in pd.read_parquet(path, columns=["instance_id"])["instance_id"]
    ]
    shares = {}
    for seed in study.draws:
        draws = [
            random.Random(stable_hash(seed, "local_oracle", iid, step, 0)).random()
            for iid in ids
            for step in (1, 2)
        ]
        shares[str(seed)] = float(np.mean(np.array(draws) < study.primary))
    return {"steps": 2 * len(ids), "share_below_primary_rate": shares}


def tie_counts(study: Study, out: Mapping[str, Any]) -> dict[str, Any]:
    """R11's cells by target: the controller cheaper, dearer or level (interval includes 0)."""
    reviewers = [
        *(tag(m) for m in study.rates if m != study.primary),
        tag(study.primary) + " pooled",
    ]
    titles = ("controller - best simple rule", "controller - gate applied again")
    counts: dict[str, dict[str, int]] = {}
    for bench in out["benchmarks"].values():
        for row in bench["comparisons"]:
            if row["reviewers"] not in reviewers or row["comparison"] not in titles:
                continue
            if row.get("diff") is None:
                continue
            cell = counts.setdefault(f"{row['alpha']:g}", {"level": 0, "cheaper": 0, "dearer": 0})
            kind = (
                "level"
                if row["lo"] <= 0 <= row["hi"]
                else "cheaper"
                if row["diff"] < 0
                else "dearer"
            )
            cell[kind] += 1
    return counts


def checks(study: Study) -> dict[str, Any]:
    """Three checks made after the report was read; they change no registered reading.

    The reviewer's draws over all steps (the realised miss shares of R2 are on the few
    wrong steps only), R11's cells by target and direction, and the calibration curves of
    the cells in which the controller and another arm differ most.
    """
    out: dict[str, Any] = {"draws": {}, "curves": []}
    for bench in study.benches:
        out["draws"][bench.key] = draw_shares(study, bench)
    by_key = {b.key: b for b in study.benches}
    for key, variant, policy in CURVES:
        if key not in by_key:
            continue
        rows = calibration_rows(study, by_key[key], study.kind_of(policy), variant, policy)
        out["curves"].append(
            {
                "bench": key,
                "variant": variant,
                "policy": policy,
                "knob_wrong_cost": [
                    (float(k), round(float(e) * int(n)), float(c))
                    for k, e, n, c in zip(
                        rows["knob"],
                        rows["final_error"],
                        rows["n"],
                        rows["total_cost"],
                        strict=True,
                    )
                ][:7],
            }
        )
    readout_path = study.out / "readout.json"
    if readout_path.exists():
        out["r11_by_target"] = tie_counts(
            study, json.loads(readout_path.read_text(encoding="utf-8"))
        )
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# --- the paper's table and the numbers its text quotes ----------------------------------------

TABLE_NOTE = "% written by scripts/reviewer_study.py --paper; do not edit by hand\n"
PAPER_LABEL = {
    "musique": "MuSiQue",
    "twowiki": "2Wiki, split 1",
    "twowiki2": "2Wiki, split 2",
    "finqa": "FinQA",
}


def _row(rows: Sequence[Mapping[str, Any]], reviewers: str, title: str, alpha: float) -> Any:
    for row in rows:
        if (row["reviewers"], row["comparison"], row["alpha"]) == (reviewers, title, alpha):
            return row
    return {}


def _gap(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row.get(k) for k in ("diff", "lo", "hi", "cost_a", "cost_b", "both_selected")}


def _best_simple(
    reader: Reader,
    bench: str,
    draws: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    pooled: str,
    alpha: float,
) -> dict[str, Any]:
    """The best simple rule's held-out cost and wrong answers, pooled as its comparison is.

    The comparison names the cheapest simple rule on each reviewer's calibration runs; this
    averages that rule's held-out cost and errors over exactly the reviewers in which both it
    and the controller were selected, which is the set ``pooled_best`` averages its costs over.
    """
    row = _row(rows, pooled, "controller - best simple rule", alpha)
    names = list(row.get("best") or [])
    both = [
        (v, p)
        for v, p in zip(draws, names, strict=False)
        if p and reader.selected(bench, v, RULE2, alpha) and reader.selected(bench, v, p, alpha)
    ]
    out: dict[str, Any] = {"by_draw": names, "draws": len(both)}
    if both:
        cells = [reader.get(bench, v, p, alpha) for v, p in both]
        out["cost"] = sum(float(c["test_cost"]) for c in cells) / len(cells)
        out["wrong"] = sum(float(c["test_errors"]) for c in cells) / len(cells)
    return out


def paper(study: Study, tables_dir: Path) -> dict[str, Any]:
    """The table of the fallible-reviewer section, and every number its text quotes."""
    out = json.loads((study.out / "readout.json").read_text(encoding="utf-8"))
    reader = Reader(study, out["cells"])
    draws = study.draw_labels()
    pooled, base = tag(study.primary) + " pooled", tag(study.primary)
    cost_t, reach_t = study.cost_target, study.reach_target
    others = [tag(m) for m in study.rates if m != study.primary]
    numbers: dict[str, Any] = {"benchmarks": {}}
    lines = []
    for bench in study.benches:
        b = out["benchmarks"][bench.key]
        cmp_rows = b["comparisons"]
        main = _row(cmp_rows, pooled, "controller - gate", cost_t)
        n = next(c["n_test"] for c in out["cells"] if c["bench"] == bench.key and "n_test" in c)

        def costs(policy: str, alpha: float, key: str = bench.key) -> list[float | None]:
            return [reader.get(key, v, policy, alpha).get("test_cost") for v in draws]

        gate_at_reach = sum(reader.selected(bench.key, v, GATE, reach_t) for v in draws)
        rule_at_reach = sum(reader.selected(bench.key, v, RULE2, reach_t) for v in draws)
        kept = {
            r["variant"]: r["test_errors"]
            for r in b["perfect_knob"]
            if r["policy"] == GATE and r["alpha"] == cost_t
        }
        entry = {
            "n_test": n,
            "gate_cost": main.get("cost_b"),
            "controller_cost": main.get("cost_a"),
            "saving": None if main.get("diff") is None else -main["diff"] / main["cost_b"],
            "difference": _gap(main),
            "gate_wrong": main.get("wrong_b"),
            "controller_wrong": main.get("wrong_a"),
            "gate_cost_by_draw": costs(GATE, cost_t),
            "controller_cost_by_draw": costs(RULE2, cost_t),
            "gate_selected_at_reach": gate_at_reach,
            "controller_selected_at_reach": rule_at_reach,
            "controller_cost_at_reach_by_draw": costs(RULE2, reach_t),
            "controller_only_at_reach": sum(
                reader.selected(bench.key, v, RULE2, reach_t)
                and not reader.selected(bench.key, v, GATE, reach_t)
                for v in draws
            ),
            "perfect_knob_wrong": {
                "perfect": kept.get(tag(0.0)),
                "primary_by_draw": [kept.get(v) for v in draws],
                **{v: kept.get(v) for v in others},
            },
            "controller_minus": {
                name: _gap(_row(cmp_rows, pooled, f"controller - {name}", cost_t))
                for name in ("best simple rule", "band 1", "band 2", "band 4", "gate applied again")
            },
            "best_simple": _best_simple(reader, bench.key, draws, cmp_rows, pooled, cost_t),
            "other_rates_controller_minus_gate": {
                v: _gap(_row(cmp_rows, v, "controller - gate", cost_t)) for v in others
            },
            "gate_minus_random": {
                v: _gap(_row(cmp_rows, v, "gate - random review", cost_t))
                for v in (*others, pooled)
            },
            "belief": {
                str(r["belief"]): r["test_cost"]
                for r in b["sensitivity"]["belief"]
                if r["alpha"] == cost_t
            },
            "informed": reader.get(bench.key, base, RULE2, cost_t).get("test_cost"),
            "repeat": next(
                {"independent": _gap(r["independent"]), "correlated": _gap(r["correlated"])}
                for r in b["sensitivity"]["repeat"]
                if r["policy"] == RULE2 and r["alpha"] == cost_t
            ),
        }
        numbers["benchmarks"][bench.key] = entry
        name = PAPER_LABEL.get(bench.key, bench.label)
        d = entry["difference"]
        if d["diff"] is None:  # no reviewer for whom both arms have a selection
            lines.append(
                f"{name} & -- & -- & -- & -- & -- & {gate_at_reach} & {rule_at_reach} \\\\"
            )
            continue
        mark = "$^{\\ast}$" if main["both_selected"] < len(draws) else ""
        lines.append(
            f"{name}{mark} & {entry['gate_cost']:.2f} & "
            f"{100 * entry['gate_wrong'] / n:.1f} & {entry['controller_cost']:.2f} & "
            f"{100 * entry['controller_wrong'] / n:.1f} & "
            f"${d['diff']:+.3f}$ [${d['lo']:+.3f}$, ${d['hi']:+.3f}$] & "
            f"{gate_at_reach} & {rule_at_reach} \\\\"
        )
    selected = [c for c in out["cells"] if c.get("feasible") and "test_error" in c]
    numbers["selections_with_a_test_run"] = len(selected)
    numbers["selections_above_bound"] = sum(bool(c["above_bound"]) for c in selected)
    numbers["one_review_without_selection_at_reach"] = out["predictions"]["R5"]["detail"]
    verdicts = {k: v["verdict"] for k, v in out["predictions"].items()}
    numbers["predictions"] = {
        "all": len(verdicts),
        "held": sorted(k for k, v in verdicts.items() if v == "holds"),
        "failed": sorted(k for k, v in verdicts.items() if v == "fails"),
    }
    numbers["claims"] = {k: v["verdict"] for k, v in out["claims"].items()}
    numbers["runs"] = {
        kind: sum(
            len(manifest(study, study.suite(bench, k)))
            for bench in study.benches
            for k in kinds
            if (study.results / study.suite(bench, k) / "manifest.csv").exists()
        )
        for kind, kinds in (
            ("identity", ("id",)),
            ("calibration", ("1", "2", "b")),
            ("test", ("test",)),
        )
    }
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "table_reviewer.tex").write_text(
        TABLE_NOTE
        + "\\begin{tabular}{@{}l rr rr l cc@{}}\n\\toprule\n"
        + "& \\multicolumn{2}{c}{Gate, one check} & \\multicolumn{2}{c}{Controller, up to two}"
        + " & & \\multicolumn{2}{c}{Selected at 5\\%} \\\\\n"
        + "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){7-8}\n"
        + "Benchmark & Cost & Error (\\%) & Cost & Error (\\%) & Cost minus the gate's & "
        + "Gate & Controller \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )
    (study.out / "paper.json").write_text(
        json.dumps(numbers, indent=1, default=float), encoding="utf-8"
    )
    return numbers


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", action="store_true")
    parser.add_argument("--states", action="store_true")
    parser.add_argument("--t0", action="store_true")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--tables-dir", type=Path, default=Path("docs/figures/framework"))
    parser.add_argument("--results", type=Path, default=STUDY.results)
    parser.add_argument("--configs-dir", type=Path, default=STUDY.configs)
    args = parser.parse_args(argv)
    study = Study(
        benches=STUDY.benches,
        results=args.results,
        configs=args.configs_dir,
        out=args.results / "reviewer_study",
    )
    status = 0
    if args.configs:
        for path in write_configs(study):
            print(path)
    if args.states:
        problems = check_configs(study)
        result = states(study)
        print(json.dumps(result, indent=1))
        if problems or not result["holds"]:
            print("\n".join(problems), file=sys.stderr)
            status = 1
    if args.t0:
        result = t0(study)
        print(json.dumps(result, indent=1))
        status = status or (0 if result["holds"] else 1)
    if args.select:
        chosen = write_selection(study)
        print(
            json.dumps(
                [{k: v for k, v in c.items() if k != "calib_path"} for c in chosen], indent=1
            )
        )
    if args.report:
        print(report(study, readout(study)))
    if args.checks:
        print(json.dumps(checks(study), indent=1))
    if args.paper:
        print(json.dumps(paper(study, args.tables_dir), indent=1, default=float))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
