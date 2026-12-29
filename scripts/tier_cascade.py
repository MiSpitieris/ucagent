"""A larger model between the agent and the expert: the three-tier run on FinQA.

Registered in ``docs/next_steps/PREDICTIONS_TIER.md`` and ``docs/EXPERIMENTS.md`` ("Three
tiers on FinQA", 2026-12-01) before any call. Run from the main checkout with
``PYTHONPATH=<frozen worktree>/src``; paths are relative to the working directory.

Stages::

    python scripts/tier_cascade.py --configs     # write the run configs (no call)
    python scripts/tier_cascade.py --effects     # the effect table from the tier pilot (no call)
    python scripts/tier_cascade.py --t0          # the identity check after its replay (no call)
    python scripts/tier_cascade.py --preflight --limit N          # checks before a stage
    python scripts/tier_cascade.py --smoke --limit N              # 20 timed calls
    python scripts/tier_cascade.py --select      # Learn-then-Test on calibration; test configs
    python scripts/tier_cascade.py --report      # the readings and predictions T0 to T10
    python scripts/tier_cascade.py --review      # the review of 2026-12-02 (no call)
    python scripts/tier_cascade.py --sweep-configs   # the price sweep's calibration configs
    python scripts/tier_cascade.py --prices      # the controller against the simple rules by price
    python scripts/tier_cascade.py --paper --tables-dir <dir>   # the paper's tables (no call)

The effect table holds, per group of steps (the agent's five samples agree or not), what the
larger model did on the tier pilot's FinQA training steps (2026-11-12): when the agent was
wrong, it answered right, gave the same wrong answer, or another wrong one; when the agent was
right, it gave the same answer, another right one, or a wrong one. Each rate is the posterior
mean under a Dirichlet(1/2, 1/2, 1/2) prior. No calibration or test question informs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

OUT = Path("results/tier_cascade")
PILOT = Path("results/tier_pilot/records.jsonl")
PILOT_SUITE = "FinQA, repaired"
RECORDED = Path("results/fx_finqa2_confagree")
BASE_CONFIG = Path("configs/fx_finqa2_confagree.yaml")
CALIB = "tier_finqa2_calib"
PRICES = {"tier_finqa2_calib": 0.05, "tier_finqa2_p001_calib": 0.01, "tier_finqa2_p02_calib": 0.2}
ARMS = ("marginal_tier", "cascade_verify", "cascade_band2", "gate_tier")
TARGETS = (0.10, 0.05)
DELTA = 0.1
TIER = {
    "backend": "ollama:gpt-oss:120b",
    "temperature": 0.0,
    "model_kwargs": {"reasoning": "low", "num_ctx": 8192, "num_predict": 1024},
}
GRIDS = {
    "marginal_tier": {"kind": "linear", "min": 0.02, "max": 0.80, "points": 40},
    "cascade_verify": {"kind": "linear", "min": 0.02, "max": 0.60, "points": 30},
    "cascade_band2": {"kind": "linear", "min": 0.02, "max": 0.60, "points": 30},
    "gate_tier": {"kind": "linear", "min": 0.02, "max": 0.60, "points": 30},
}
CAP = 117000
COUNTER_FLOOR = 115241
DIGESTS = {"ollama:gpt-oss:20b": "17052f91a42e", "ollama:gpt-oss:120b": "a951a23b46a1"}
SERVER = "0.15.2"
LANGCHAIN_OLLAMA = "1.1.0"
MIN_FREE_MB = 1000
ARTIFACT_PARTS = (
    "isotonic_K",
    "isotonic_K_prime",
    "resample_table",
    "resample_map",
    "future_factor",
    "eps_mean_by_position",
    "influence",
    "conformal_scores",
    "step_models",
)


# --- the effect table -------------------------------------------------------------------


def pilot_counts(path: Path = PILOT, suite: str = PILOT_SUITE) -> dict[str, Counter[str]]:
    """Outcome counts of tier A (gpt-oss:120b) per pilot group, from its records."""
    out: dict[str, Counter[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["tier"] != "A" or row["suite"] != suite:
            continue
        group, right, same = row["group"], bool(row["correct"]), bool(row["same_as_cheap"])
        if group.startswith("wrong"):
            kind = "fix" if right else ("same_wrong" if same else "other_wrong")
        else:
            kind = "breaks" if not right else ("same_right" if same else "differs_right")
        out.setdefault(group, Counter())[kind] += 1
    return out


def effect_table(counts: Mapping[str, Counter[str]]) -> dict[str, dict[str, float]]:
    """Posterior means under Dirichlet(1/2, 1/2, 1/2), per agreement group (agree, disagree)."""
    table: dict[str, dict[str, float]] = {}
    for group in ("agree", "disagree"):
        rates: dict[str, float] = {}
        for side, kinds in (
            ("wrong", ("fix", "same_wrong", "other_wrong")),
            ("right", ("same_right", "differs_right", "breaks")),
        ):
            c = counts[f"{side}_{group}"]
            n = sum(c[k] for k in kinds)
            if n != sum(c.values()):
                raise SystemExit(f"unexpected outcomes in {side}_{group}: {dict(c)}")
            for k in kinds:
                rates[k] = (c[k] + 0.5) / (n + 1.5)
        table[group] = rates
    return table


# --- configs ------------------------------------------------------------------------------


def suite_config(
    suite_id: str,
    *,
    price: float,
    policies: Mapping[str, Any],
    effects: Mapping[str, Any],
    splits: Sequence[str] = ("calib",),
    artifact: str | None = None,
) -> dict[str, Any]:
    """A run config: the recorded FinQA suite, a tier model, its price and rates, new policies."""
    data = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    base = data["base"]
    base["run_id"] = suite_id
    base["llm"]["tier"] = dict(TIER)
    base["control"]["costs"]["ask_model"] = price
    base["risk"]["tier_effects"] = {g: dict(r) for g, r in effects.items()}
    base["limits"]["max_llm_calls"] = CAP
    if artifact is not None:
        base["uq"]["artifact"] = artifact
    out: dict[str, Any] = {"kind": "suite", "suite_id": suite_id, "base": base}
    out["policies"] = dict(policies)
    out["seeds"] = [0]
    out["splits"] = list(splits)
    if artifact is not None:
        out["fit_artifact"] = False
    return out


HEADER = (
    "# Written by scripts/tier_cascade.py --configs; registered in docs/next_steps/"
    "PREDICTIONS_TIER.md before any call.\n"
)


def write_configs(configs_dir: Path) -> list[Path]:
    """The identity replay (T0) and the three calibration suites."""
    effects = effect_table(pilot_counts())
    identity = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    identity["suite_id"] = identity["base"]["run_id"] = "tier_finqa2_identity"
    identity["base"]["limits"]["max_llm_calls"] = CAP
    written = {"tier_finqa2_identity": identity}
    written[CALIB] = suite_config(CALIB, price=PRICES[CALIB], policies=GRIDS, effects=effects)
    shared = f"results/{CALIB}/artifacts/seed0.json"
    for suite_id in ("tier_finqa2_p001_calib", "tier_finqa2_p02_calib"):
        written[suite_id] = suite_config(
            suite_id,
            price=PRICES[suite_id],
            policies={"marginal_tier": GRIDS["marginal_tier"]},
            effects=effects,
            artifact=shared,
        )
    paths = []
    for suite_id, data in written.items():
        path = configs_dir / f"{suite_id}.yaml"
        path.write_text(HEADER + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        paths.append(path)
    return paths


def check_configs(configs_dir: Path) -> list[str]:
    """Problems: a run config whose tier rates are not the table recomputed from the records."""
    effects = effect_table(pilot_counts())
    problems = []
    for suite_id in PRICES:
        data = yaml.safe_load((configs_dir / f"{suite_id}.yaml").read_text(encoding="utf-8"))
        if data["base"]["risk"]["tier_effects"] != effects:
            problems.append(f"{suite_id}: tier_effects differ from the pilot's table")
        if data["base"]["control"]["costs"]["ask_model"] != PRICES[suite_id]:
            problems.append(f"{suite_id}: the price is not {PRICES[suite_id]}")
        if data["base"]["llm"]["tier"] != TIER:
            problems.append(f"{suite_id}: the tier model differs")
    return problems


# --- calls: preflight and smoke -----------------------------------------------------------


def cache_path() -> Path:
    return Path(os.environ.get("UCAGENT_CACHE_PATH", "cache/llm_cache.sqlite"))


def counter(db: Path) -> int:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT value FROM counters WHERE name = 'calls'").fetchone()
    finally:
        con.close()
    return int(row[0]) if row else 0


def server_version() -> str | None:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    try:
        with urllib.request.urlopen(f"{host}/api/version", timeout=5) as reply:
            return str(json.loads(reply.read().decode("utf-8")).get("version"))
    except (OSError, ValueError):
        return None


def preflight(limit: int) -> list[str]:
    """Problems that stop a stage with model calls before it starts."""
    from ucagent.experiments.runner import model_digest

    problems = []
    db = cache_path()
    if db.resolve() != Path("cache/llm_cache.sqlite").resolve():
        problems.append(f"cache {db} is not cache/llm_cache.sqlite")
    now = counter(db)
    if now < COUNTER_FLOOR:
        problems.append(f"counter {now} below the floor {COUNTER_FLOOR}")
    if not now <= limit <= CAP:
        problems.append(f"limit {limit} not within counter {now} and cap {CAP}")
    env_limit = int(os.environ.get("UCAGENT_MAX_LLM_CALLS", "0"))
    if env_limit != limit:
        problems.append(f"UCAGENT_MAX_LLM_CALLS={env_limit} is not the limit {limit}")
    for backend, digest in DIGESTS.items():
        got = model_digest(backend) or ""
        if not got.startswith(digest):
            problems.append(f"{backend}: digest {got[:12] or 'unknown'} is not {digest}")
    version = server_version()
    if version != SERVER:
        problems.append(f"server {version} is not {SERVER}")
    try:
        lo = metadata.version("langchain-ollama")
    except metadata.PackageNotFoundError:
        lo = "missing"
    if lo != LANGCHAIN_OLLAMA:
        problems.append(f"langchain-ollama {lo} is not {LANGCHAIN_OLLAMA}")
    free_mb = shutil.disk_usage(".").free / 2**20
    if free_mb < MIN_FREE_MB:
        problems.append(f"{free_mb:.0f} MB free, below {MIN_FREE_MB} MB")
    import ucagent

    if not str(Path(ucagent.__file__).resolve()).startswith(
        str(Path(os.environ.get("PYTHONPATH", "").split(os.pathsep)[0] or ".").resolve())
    ):
        problems.append(f"ucagent is imported from {ucagent.__file__}, not from PYTHONPATH")
    return problems


ANSWER_LINE = re.compile(r"^\s*\**\s*Answer\s*:", re.IGNORECASE | re.MULTILINE)


def smoke_prompts(n: int, configs_dir: Path) -> list[tuple[str, list[Any]]]:
    """First-step prompts of calibration questions that every cascade sends to the tier."""
    from ucagent.experiments.config import ExperimentConfig
    from ucagent.experiments.io import read_trajectories
    from ucagent.experiments.runner import build_task

    data = yaml.safe_load((configs_dir / f"{CALIB}.yaml").read_text(encoding="utf-8"))
    cfg = ExperimentConfig.model_validate({**data["base"], "split": "calib"})
    task = build_task(cfg)
    none = read_trajectories(RECORDED / "runs/none__grid__knone__calib__s0/trajectories.parquet")
    chosen = sorted(t.instance_id for t in none if t.steps and t.steps[0].eps > 0.02)[:n]
    out = []
    for iid in chosen:
        inst = task.get_instance(iid)
        out.append((iid, task.step_prompt(inst, 1, [], 0)))
    return out


def smoke(limit: int, configs_dir: Path) -> int:
    """10 tier calls in turn, 5 cheap calls at sample index 1000, 5 more tier calls; timed."""
    from ucagent.config import get_settings
    from ucagent.core.llm.backend import get_chat_model

    problems = preflight(limit)
    if problems:
        print("preflight failed:\n- " + "\n- ".join(problems))
        return 2
    env = get_settings()
    data = yaml.safe_load((configs_dir / f"{CALIB}.yaml").read_text(encoding="utf-8"))
    llm = data["base"]["llm"]
    tier = get_chat_model(
        TIER["backend"],
        temperature=TIER["temperature"],
        cache_path=env.cache_path,
        max_calls=limit,
        max_usd=env.max_usd,
        model_kwargs=TIER["model_kwargs"],
    )
    cheap = get_chat_model(
        llm["backend"],
        temperature=llm["temperature"],
        cache_path=env.cache_path,
        max_calls=limit,
        max_usd=env.max_usd,
        model_kwargs=llm["model_kwargs"],
    )
    prompts = smoke_prompts(15, configs_dir)
    plan = (
        [("tier", iid, msgs, 0) for iid, msgs in prompts[:10]]
        + [("cheap", iid, msgs, 1000) for iid, msgs in prompts[:5]]
        + [("tier", iid, msgs, 0) for iid, msgs in prompts[10:15]]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    previous = None
    stopped = None
    db = cache_path()
    for index, (which, iid, msgs, sample_index) in enumerate(plan):
        model = tier if which == "tier" else cheap
        before = counter(db)
        t0 = time.perf_counter()
        reply = model.invoke(msgs, sample_index=sample_index)
        seconds = time.perf_counter() - t0
        text = reply.content if isinstance(reply.content, str) else str(reply.content)
        first_call = index == 0
        switch = previous is not None and previous != which
        row = {
            "index": index,
            "time": time.time() - seconds,
            "model": which,
            "instance_id": iid,
            "sample_index": sample_index,
            "seconds": round(seconds, 3),
            "real": counter(db) > before,
            "answer_line": bool(ANSWER_LINE.search(text)),
            "first_call": first_call,
            "switch": switch,
            "chars": len(text),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        previous = which
        if not row["answer_line"]:
            stopped = f"call {index} ({which}, {iid}): no answer line"
        elif first_call and seconds > 300:
            stopped = f"call {index}: the first call took {seconds:.0f} s"
        elif switch and seconds > 30:
            stopped = f"call {index}: a model switch took {seconds:.0f} s (models reload)"
        elif not first_call and seconds > 120:
            stopped = f"call {index}: a warm call took {seconds:.0f} s"
        if stopped:
            break
    tier_warm = [r["seconds"] for r in rows if r["model"] == "tier" and not r["first_call"]]
    cheap_warm = [r["seconds"] for r in rows if r["model"] == "cheap" and not r["switch"]]
    summary = {
        "rows": len(rows),
        "real_calls": sum(r["real"] for r in rows),
        "stopped": stopped,
        "tier_mean_seconds": float(np.mean(tier_warm)) if tier_warm else None,
        "cheap_mean_seconds": float(np.mean(cheap_warm)) if cheap_warm else None,
        "counter_after": counter(db),
    }
    (OUT / "smoke.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    return 1 if stopped else 0


# --- selection --------------------------------------------------------------------------


def manifest(suite_dir: Path) -> pd.DataFrame:
    return pd.read_csv(suite_dir / "manifest.csv")


def select_on_calibration(suite_dir: Path, policy: str, alpha: float) -> dict[str, Any]:
    """Fixed-sequence Learn-then-Test on the calibration runs of one policy (as the paper)."""
    from ucagent.core.control.ltt import calibrate_knob
    from ucagent.experiments.suite import configured_knobs

    rows = manifest(suite_dir)
    calib = rows[(rows["policy"] == policy) & (rows["split"] == "calib")]
    calib = calib[calib["label"] == "grid"].dropna(subset=["knob"])
    points = [
        (float(k), int(n), round(float(e) * int(n)))
        for k, n, e in zip(calib["knob"], calib["n"], calib["final_error"], strict=True)
    ]
    res = calibrate_knob(
        policy,
        points,
        alpha=alpha,
        delta=DELTA,
        pvalue="binomial",
        seed=0,
        grid=configured_knobs(suite_dir, policy),
    )
    out: dict[str, Any] = {"policy": policy, "alpha": alpha, "feasible": bool(res.feasible)}
    if res.feasible and res.knob_star is not None:
        row = calib[calib["knob"] == res.knob_star].iloc[0]
        out.update(
            knob=float(res.knob_star),
            knob_repr=repr(float(res.knob_star)),
            calib_errors=round(float(row["final_error"]) * int(row["n"])),
            n_calib=int(row["n"]),
            calib_cost=float(row["total_cost"]),
        )
    return out


def selections(results: Path) -> list[dict[str, Any]]:
    out = []
    for suite_id in PRICES:
        suite_dir = results / suite_id
        policies = ARMS if suite_id == CALIB else ("marginal_tier",)
        for policy in policies:
            for alpha in TARGETS:
                out.append({"suite": suite_id, **select_on_calibration(suite_dir, policy, alpha)})
    return out


def test_configs(chosen: Sequence[Mapping[str, Any]], configs_dir: Path) -> list[Path]:
    """One test suite per calibration suite, at the selected knobs only (exact floats)."""
    paths = []
    for suite_id in PRICES:
        calib = yaml.safe_load((configs_dir / f"{suite_id}.yaml").read_text(encoding="utf-8"))
        test_id = suite_id.replace("_calib", "_test")
        data = dict(calib)
        data["suite_id"] = test_id
        data["base"] = dict(calib["base"], run_id=test_id)
        data["base"]["uq"] = dict(
            calib["base"]["uq"], artifact=f"results/{CALIB}/artifacts/seed0.json"
        )
        data["fit_artifact"] = False
        data["policies"] = {}
        data["splits"] = ["test"]
        points: dict[tuple[str, float], list[str]] = {}
        for s in chosen:
            if s["suite"] == suite_id and s["feasible"]:
                points.setdefault((s["policy"], s["knob"]), []).append(f"{s['alpha']:g}")
        data["extra_points"] = [
            {"policy": policy, "label": "sel" + "-".join(alphas), "knob": knob}
            for (policy, knob), alphas in sorted(points.items())
        ]
        path = configs_dir / f"{test_id}.yaml"
        path.write_text(
            "# Written by scripts/tier_cascade.py --select: the knobs selected on calibration\n"
            "# (registration B), run on the test split only.\n"
            + yaml.safe_dump(data, sort_keys=False),
            encoding="utf-8",
        )
        paths.append(path)
    return paths


# --- the identity check (T0) ------------------------------------------------------------


def artifact_parts(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: data.get(k) for k in ARTIFACT_PARTS}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def t0(results: Path) -> dict[str, Any]:
    """Replay check of the identity suite, and the fitted parts of every new artifact."""
    script = Path(__file__).resolve().parent / "replay_check.py"
    # --changed with no policy: every recorded controller must replay identically (T0)
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            str(RECORDED),
            str(results / "tier_finqa2_identity"),
            "--changed",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    recorded = digest(artifact_parts(RECORDED / "artifacts/seed0.json"))
    found = {}
    for suite_id in ("tier_finqa2_identity", CALIB):
        path = results / suite_id / "artifacts/seed0.json"
        found[suite_id] = digest(artifact_parts(path)) if path.exists() else None
    out = {
        "replay_check_exit": proc.returncode,
        "replay_check": proc.stdout.splitlines(),
        "artifact_recorded": recorded,
        "artifacts": found,
        "holds": proc.returncode == 0
        and all(v in (None, recorded) for v in found.values())
        and found["tier_finqa2_identity"] == recorded,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "t0.json").write_text(json.dumps(out, indent=1))
    return out


# --- the report -------------------------------------------------------------------------


def runs_of(suite_dir: Path, policy: str, knob: float, split: str) -> list[Any]:
    """The trajectories of one run of a suite, found by policy, split and knob."""
    from ucagent.experiments.io import read_trajectories

    rows = manifest(suite_dir)
    sub = rows[(rows["policy"] == policy) & (rows["split"] == split)]
    sub = sub[(sub["knob"] - knob).abs() <= 1e-12]
    if sub.empty:
        return []
    return read_trajectories(Path(str(sub.iloc[0]["path"])))


def per_question(trajs: Sequence[Any]) -> pd.DataFrame:
    """Cost, error, expert checks, larger-model calls and agent calls per question."""
    from ucagent.core.records import Action

    return pd.DataFrame(
        {
            "instance_id": [t.instance_id for t in trajs],
            "cost": [t.total_cost for t in trajs],
            "wrong": [0 if t.final_correct else 1 for t in trajs],
            "expert": [t.count(Action.ASK_HUMAN) for t in trajs],
            "tier": [t.count(Action.ASK_MODEL) for t in trajs],
            "calls": [t.llm_calls for t in trajs],
        }
    ).set_index("instance_id")


def finqa_task(split: str) -> Any:
    from ucagent.experiments.config import ExperimentConfig
    from ucagent.experiments.runner import build_task

    data = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    return build_task(ExperimentConfig.model_validate({**data["base"], "split": split}))


def page_clusters(task: Any, instance_ids: Sequence[str]) -> dict[str, str]:
    """FinQA questions from one report page form a cluster (as ``scripts/robustness.py``)."""
    return {i: task.get_instance(i).qid.rsplit("-", 1)[0] for i in instance_ids}


def paired_bootstrap(
    a: pd.Series, b: pd.Series, clusters: Mapping[str, str], resamples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of ``a - b`` over questions, with a 95 % interval from resampling clusters."""
    diff = (a - b).dropna()
    groups: dict[str, list[float]] = {}
    for iid, value in diff.items():
        groups.setdefault(clusters[str(iid)], []).append(float(value))
    sums = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        pick = rng.integers(0, len(sums), len(sums))
        draws.append(sums[pick].sum() / sizes[pick].sum())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def bound(alpha: float, n: int) -> float:
    return alpha + 2 * math.sqrt(alpha * (1 - alpha) / n)


def tier_cases(
    task: Any, trajs: Sequence[Any]
) -> dict[tuple[str, int, tuple[str, ...]], dict[str, Any]]:
    """Distinct steps put to the larger model: group, the agent's and its answer, labels.

    A step is identified by its question, position and the committed answers before it (its
    prompt), so a step met at many knobs counts once. Labels are the task's local rule; a step
    off track has none.
    """
    from ucagent.core.uq.equivalence import parse_number

    cases: dict[tuple[str, int, tuple[str, ...]], dict[str, Any]] = {}
    for t in trajs:
        inst = task.get_instance(t.instance_id)
        prefix: tuple[str, ...] = ()
        for rec in t.steps:
            key = (t.instance_id, rec.step, prefix)
            tier_answer = t.tier_answers.get(rec.samples_key)
            if tier_answer is not None and key not in cases and rec.clusters:
                agent = rec.clusters[0].representative
                has = task.has_local_truth(inst, rec.step, rec.context)
                gold = task.local_truth(inst, rec.step, rec.context) if has else None
                parsed = parse_number(gold) if gold is not None else None
                cases[key] = {
                    "agree": len(rec.clusters) == 1,
                    "same": rec.extra.get("tier_same", 1.0) >= 0.5,
                    "agent_right": task.is_locally_correct(inst, rec.step, rec.context, agent)
                    if has
                    else None,
                    "tier_right": task.is_locally_correct(inst, rec.step, rec.context, tier_answer)
                    if has
                    else None,
                    "agent_sign": _opposite_sign(agent, parsed[0]) if parsed else False,
                    # the answer committed after the larger model's answer (before any expert)
                    # is another than the agent's: it differed and was not set aside
                    "changed": rec.extra.get("tier_same", 1.0) < 0.5
                    and rec.extra.get("tier_kept_agent", 0.0) < 0.5,
                }
            prefix = (*prefix, rec.answer)
    return cases


def _opposite_sign(answer: str, gold: float) -> bool:
    """The answer has the gold's size and the other sign (FinQA's printed negatives, bug 49)."""
    from ucagent.core.uq.equivalence import NUMERIC_REL_TOL, parse_number

    parsed = parse_number(answer)
    if parsed is None or gold == 0:
        return False
    value = parsed[0]
    return (value > 0) != (gold > 0) and abs(abs(value) - abs(gold)) <= NUMERIC_REL_TOL * abs(gold)


def tier_replies(since: float) -> dict[str, int]:
    """The larger model's replies in the cache since ``since``: answer lines and cuts (T1)."""
    from ucagent.core.llm.cache import model_tag

    tag = model_tag(str(TIER["backend"]), dict(TIER["model_kwargs"]))  # type: ignore[arg-type]
    con = sqlite3.connect(f"file:{cache_path()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT response, output_tokens FROM responses WHERE model = ? AND created_at >= ?",
            (tag, since),
        ).fetchall()
    finally:
        con.close()
    cap = int(TIER["model_kwargs"]["num_predict"])  # type: ignore[index]
    return {
        "replies": len(rows),
        "with_answer_line": sum(bool(ANSWER_LINE.search(str(r[0]))) for r in rows),
        "cut": sum(int(r[1] or 0) >= cap for r in rows),
    }


def report(results: Path) -> dict[str, Any]:
    """Every reading of the run; writes ``readout.json`` and ``report.md`` under ``OUT``."""
    chosen = json.loads((OUT / "selection.json").read_text())["selections"]
    test_task = finqa_task("test")
    rows: list[dict[str, Any]] = []
    frames: dict[tuple[str, str, float], pd.DataFrame] = {}
    runs: dict[tuple[str, str, float], list[Any]] = {}

    def add(suite: str, policy: str, alpha: float, sel: Mapping[str, Any], test_dir: Path) -> None:
        row: dict[str, Any] = {"suite": suite, "policy": policy, "alpha": alpha}
        row.update({k: sel.get(k) for k in ("feasible", "knob", "calib_errors", "n_calib")})
        if sel.get("feasible"):
            trajs = runs_of(test_dir, policy, float(sel["knob"]), "test")
            frame = per_question(trajs)
            frames[(suite, policy, alpha)] = frame
            runs[(suite, policy, alpha)] = trajs
            row.update(
                n_test=len(frame),
                test_error=float(frame["wrong"].mean()),
                test_cost=float(frame["cost"].mean()),
                expert_per_q=float(frame["expert"].mean()),
                tier_per_q=float(frame["tier"].mean()),
                calls_per_q=float(frame["calls"].mean()),
                within_bound=float(frame["wrong"].mean()) <= bound(alpha, len(frame)),
            )
        rows.append(row)

    for alpha in TARGETS:
        for policy in ("per_step_eps", "marginal"):
            add("recorded", policy, alpha, select_on_calibration(RECORDED, policy, alpha), RECORDED)
    for sel in chosen:
        add(
            sel["suite"],
            sel["policy"],
            sel["alpha"],
            sel,
            results / sel["suite"].replace("_calib", "_test"),
        )
    table = pd.DataFrame(rows)

    def get(suite: str, policy: str, alpha: float) -> dict[str, Any]:
        sub = table[
            (table["suite"] == suite) & (table["policy"] == policy) & (table["alpha"] == alpha)
        ]
        return sub.iloc[0].to_dict() if not sub.empty else {}

    def cost(suite: str, policy: str, alpha: float) -> float | None:
        r = get(suite, policy, alpha)
        return float(r["test_cost"]) if r.get("feasible") else None

    # the cascades ignore prices: their decisions are those of the primary suite, re-priced
    repriced = []
    for policy in ARMS[1:]:
        for alpha in TARGETS:
            r = get(CALIB, policy, alpha)
            if r.get("feasible"):
                for price in PRICES.values():
                    repriced.append(
                        {
                            "policy": policy,
                            "alpha": alpha,
                            "price": price,
                            "test_cost": float(r["test_cost"])
                            + float(r["tier_per_q"]) * (price - PRICES[CALIB]),
                        }
                    )
    # paired comparisons on the test questions, clusters by report page
    comparisons = []
    for alpha in TARGETS:
        mine = frames.get((CALIB, "marginal_tier", alpha))
        alternatives = [
            ("recorded", "per_step_eps"),
            (CALIB, "cascade_verify"),
            (CALIB, "cascade_band2"),
        ]
        found = [(s, p, cost(s, p, alpha)) for s, p in alternatives]
        found = [f for f in found if f[2] is not None]
        if mine is None or not found:
            comparisons.append({"alpha": alpha, "against": None})
            continue
        clusters = page_clusters(test_task, list(mine.index))
        for s, p, _ in found:
            other = frames[(s, p, alpha)]
            m, lo, hi = paired_bootstrap(mine["cost"], other["cost"], clusters)
            comparisons.append(
                {"alpha": alpha, "against": f"{s}/{p}", "mean": m, "lo": lo, "hi": hi}
            )
        cheapest = min(found, key=lambda f: f[2])
        comparisons.append({"alpha": alpha, "cheapest_alternative": f"{cheapest[0]}/{cheapest[1]}"})
    # routing of the controller at its 0.05 selection (T7)
    from ucagent.core.records import Action

    routing: dict[str, Counter[str]] = {"agree": Counter(), "disagree": Counter()}
    for t in runs.get((CALIB, "marginal_tier", 0.05), []):
        for iv in t.interventions:
            if iv.attempt == 0 and iv.action != Action.PROCEED:
                group = "agree" if iv.numbers.get("n_clusters", 2.0) <= 1.0 else "disagree"
                routing[group][iv.action.value] += 1
    # the larger model on distinct steps of every new run, calibration and test (T10)
    calib_task = finqa_task("calib")
    cases: dict[str, Any] = {}
    agree_right_total = agree_right_changed = 0
    for split, task in (("calib", calib_task), ("test", test_task)):
        trajs: list[Any] = []
        for suite_id in PRICES:
            folder = results / (
                suite_id if split == "calib" else suite_id.replace("_calib", "_test")
            )
            if not (folder / "manifest.csv").exists():
                continue
            m = manifest(folder)
            for path in m[m["split"] == split]["path"]:
                from ucagent.experiments.io import read_trajectories

                trajs.extend(read_trajectories(Path(str(path))))
        found_cases = tier_cases(task, trajs)
        for c in found_cases.values():
            if c["agent_right"] and c["agree"]:
                agree_right_total += 1
                agree_right_changed += int(c["changed"])
        counts: Counter[str] = Counter()
        for c in found_cases.values():
            if c["agent_right"] is None:
                counts["off track"] += 1
                continue
            g = "agree" if c["agree"] else "disagree"
            side = "right" if c["agent_right"] else "wrong"
            if side == "wrong":
                kind = "fix" if c["tier_right"] else ("same" if c["same"] else "other")
                if c["agent_sign"]:
                    counts[f"{g} wrong: sign artifact ({kind})"] += 1
            else:
                kind = "same" if c["same"] else ("differs, right" if c["tier_right"] else "breaks")
            counts[f"{g} {side}: {kind}"] += 1
        cases[split] = dict(sorted(counts.items()))
    # T10 as worded (corrected 2026-12-02): changed commits, not differing answers
    agree_right, agree_changed = agree_right_total, agree_right_changed
    smoke_data = (
        json.loads((OUT / "smoke.json").read_text()) if (OUT / "smoke.json").exists() else {}
    )
    since = (
        float(smoke_data.get("rows", [{}])[0].get("time", 0.0)) if smoke_data.get("rows") else 0.0
    )
    replies = tier_replies(since) if since else {}
    t0_data = json.loads((OUT / "t0.json").read_text()) if (OUT / "t0.json").exists() else {}
    recorded_art = digest(artifact_parts(RECORDED / "artifacts/seed0.json"))
    arts = {
        s: digest(artifact_parts(results / s / "artifacts/seed0.json"))
        if (results / s / "artifacts/seed0.json").exists()
        else None
        for s in ("tier_finqa2_identity", CALIB)
    }
    t0_now = (
        None
        if not t0_data
        else t0_data.get("replay_check_exit") == 0 and all(v == recorded_art for v in arts.values())
    )

    gate10, gate05 = get("recorded", "per_step_eps", 0.10), get("recorded", "per_step_eps", 0.05)
    mt10, mt05 = get(CALIB, "marginal_tier", 0.10), get(CALIB, "marginal_tier", 0.05)
    cascades10 = [cost(CALIB, p, 0.10) for p in ("cascade_verify", "cascade_band2", "gate_tier")]
    band05 = cost(CALIB, "cascade_band2", 0.05)
    p001 = get("tier_finqa2_p001_calib", "marginal_tier", 0.10)
    p02 = get("tier_finqa2_p02_calib", "marginal_tier", 0.10)

    def holds(condition: bool | None) -> str:
        return "not read" if condition is None else ("holds" if condition else "fails")

    predictions = {
        "T0": holds(t0_now),
        "T1": holds(
            None
            if not replies.get("replies")
            else replies["with_answer_line"] >= 0.98 * replies["replies"]
            and replies["cut"] <= 0.02 * replies["replies"]
        ),
        "T2": holds(
            bool(mt10.get("feasible"))
            and gate10.get("feasible")
            and mt10["test_cost"] < gate10["test_cost"]
        ),
        "T3": holds(
            bool(mt10.get("feasible"))
            and gate10.get("feasible")
            and mt10["expert_per_q"] <= 0.75 * gate10["expert_per_q"]
        ),
        "T4": holds(
            not get(CALIB, "gate_tier", 0.10).get("feasible")
            and not get(CALIB, "gate_tier", 0.05).get("feasible")
            and not get(CALIB, "cascade_verify", 0.05).get("feasible")
        ),
        "T5": holds(
            bool(mt05.get("feasible"))
            and bool(gate05.get("feasible"))
            and mt05["test_cost"] < gate05["test_cost"]
            and (band05 is None or mt05["test_cost"] < band05)
        ),
        "T6": holds(
            bool(mt10.get("feasible"))
            and all(c is None or mt10["test_cost"] < c for c in cascades10)
        ),
        "T7": holds(
            None
            if not routing["agree"] or not routing["disagree"]
            else routing["agree"]["ask_human"] >= 0.5 * sum(routing["agree"].values())
            and routing["disagree"]["ask_model"] >= 0.5 * sum(routing["disagree"].values())
        ),
        "T8": holds(
            None
            if not (mt10.get("feasible") and p001.get("feasible") and p02.get("feasible"))
            else abs(p001["test_cost"] - mt10["test_cost"]) <= 0.03
            and p02["tier_per_q"] < mt10["tier_per_q"]
            and p02["test_cost"] > mt10["test_cost"]
        ),
        "T9": holds(all(bool(r.get("within_bound")) for r in rows if r.get("feasible"))),
        "T10": holds(None if not agree_right else agree_changed <= 0.02 * agree_right),
    }
    readout = {
        "rows": rows,
        "repriced_cascades": repriced,
        "comparisons": comparisons,
        "routing_at_005": {g: dict(c) for g, c in routing.items()},
        "tier_cases": cases,
        "agree_right_changed": [agree_changed, agree_right],
        "tier_replies": replies,
        "t0": {**t0_data, "artifacts_at_report": arts, "artifact_recorded": recorded_art},
        "smoke": smoke_data.get("summary"),
        "predictions": predictions,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "readout.json").write_text(json.dumps(readout, indent=1, default=str))
    head = "| suite | policy | alpha | selected | knob | calib errors | test error | test cost |"
    lines = [
        "# Three tiers on FinQA: readings",
        "",
        head + " expert / q | tier / q |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [r["suite"], r["policy"], f"{r['alpha']:g}"]
        if r.get("feasible"):
            cells += [
                "yes",
                f"{r['knob']:.4g}",
                str(r["calib_errors"]),
                f"{r['test_error']:.3f}",
                f"{r['test_cost']:.3f}",
                f"{r['expert_per_q']:.3f}",
                f"{r['tier_per_q']:.3f}",
            ]
        else:
            cells += ["no", "", "", "", "", "", ""]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Predictions: " + ", ".join(f"{k} {v}" for k, v in predictions.items())]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    return readout


# --- the review (2026-12-02, after the readings; no model call) ----------------------------


def _suite_runs(results: Path, suite: str, split: str) -> list[tuple[str, Any, list[Any]]]:
    from ucagent.experiments.io import read_trajectories

    m = manifest(results / suite)
    m = m[m["split"] == split]
    return [
        (str(r["policy"]), r["knob"], read_trajectories(Path(str(r["path"]))))
        for _, r in m.iterrows()
    ]


def review_cases(results: Path) -> pd.DataFrame:
    """Every distinct step put to the larger model in the run, with its predictions and labels."""
    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    for split in ("calib", "test"):
        task = finqa_task(split)
        for suite in PRICES:
            name = suite if split == "calib" else suite.replace("_calib", "_test")
            for _, _, trajs in _suite_runs(results, name, split):
                for t in trajs:
                    inst = task.get_instance(t.instance_id)
                    prefix: tuple[str, ...] = ()
                    for rec in t.steps:
                        key = (split, t.instance_id, rec.step, prefix)
                        tier = t.tier_answers.get(rec.samples_key)
                        if (
                            tier is not None
                            and key not in rows
                            and rec.clusters
                            and "tier_eps_same" in rec.extra
                        ):
                            agent = rec.clusters[0].representative
                            has = task.has_local_truth(inst, rec.step, rec.context)
                            rows[key] = {
                                "split": split,
                                "agree": len(rec.clusters) == 1,
                                "p": rec.extra["eps_before_tier"],
                                "same": rec.extra["tier_same"] >= 0.5,
                                "has": has,
                                "agent_right": task.is_locally_correct(
                                    inst, rec.step, rec.context, agent
                                )
                                if has
                                else None,
                                "tier_right": task.is_locally_correct(
                                    inst, rec.step, rec.context, tier
                                )
                                if has
                                else None,
                                "eps_same": rec.extra["tier_eps_same"],
                                "eps_tier": rec.extra["tier_eps_tier"],
                                "eps_agent": rec.extra["tier_eps_agent"],
                            }
                        prefix = (*prefix, rec.answer)
    return pd.DataFrame(rows.values())


def _calibration_table(suite_dir: Path, policy: str) -> tuple[list[str], np.ndarray, Any, Any]:
    """Per question and knob, on calibration: cost and whether the final answer is wrong."""
    from ucagent.experiments.io import read_trajectories

    m = manifest(suite_dir)
    m = m[(m.policy == policy) & (m.split == "calib") & (m.label == "grid")].sort_values("knob")
    cost, wrong, knobs = [], [], []
    ids: list[str] = []
    for _, r in m.iterrows():
        trajs = sorted(read_trajectories(Path(str(r["path"]))), key=lambda t: t.instance_id)
        ids = ids or [t.instance_id for t in trajs]
        if ids != [t.instance_id for t in trajs]:
            raise SystemExit(f"{suite_dir.name}/{policy}: runs hold different questions")
        cost.append([t.total_cost for t in trajs])
        wrong.append([0 if t.final_correct else 1 for t in trajs])
        knobs.append(float(r["knob"]))
    return ids, np.array(knobs), np.array(cost), np.array(wrong)


def review(results: Path, resamples: int = 400) -> dict[str, Any]:
    """The review of 2026-12-02: assumptions against the runs, the curves, the selection noise."""
    from ucagent.core.control.ltt import calibrate_knob
    from ucagent.experiments.io import read_trajectories
    from ucagent.experiments.suite import configured_knobs

    out: dict[str, Any] = {}
    effects = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / f"{CALIB}.yaml").read_text()
    )["base"]["risk"]["tier_effects"]
    df = review_cases(results)
    lab = df[df["has"]].astype({"agent_right": bool, "tier_right": bool})
    out["cases"] = {"distinct": len(df), "off_track": int((~df["has"]).sum())}
    transfer = []
    for split in ("calib", "test"):
        for agree in (True, False):
            sub = lab[(lab.split == split) & (lab.agree == agree)]
            w, r = sub[~sub.agent_right], sub[sub.agent_right]
            g = "agree" if agree else "disagree"
            transfer.append(
                {
                    "split": split,
                    "group": g,
                    "wrong": len(w),
                    "fix": int(w.tier_right.sum()),
                    "same_wrong": int(w.same.sum()),
                    "right": len(r),
                    "breaks": int((~r.tier_right).sum()),
                    "same_right": int(r.same.sum()),
                    "registered": effects[g],
                }
            )
    out["rate_transfer"] = transfer
    post = []
    for agree in (True, False):
        sub = lab[lab.agree == agree]
        s_, d_ = sub[sub.same], sub[~sub.same]
        post.append(
            {
                "group": "agree" if agree else "disagree",
                "same_n": len(s_),
                "same_predicted": float(s_.eps_same.mean()),
                "same_observed": float((~s_.agent_right).mean()),
                "differs_n": len(d_),
                "differs_tier_predicted": float(d_.eps_tier.mean()),
                "differs_tier_observed": float((~d_.tier_right).mean()),
                "differs_agent_predicted": float(d_.eps_agent.mean()),
                "differs_agent_observed": float((~d_.agent_right).mean()),
                "agent_eps_mean": float(sub.p.mean()),
                "agent_error": float((~sub.agent_right).mean()),
                "n": len(sub),
            }
        )
    out["posteriors"] = post
    art = json.loads((results / CALIB / "artifacts/seed0.json").read_text())
    out["future_factor"] = art["future_factor"]
    none = read_trajectories(RECORDED / "runs/none__grid__knone__calib__s0/trajectories.parquet")
    out["eps_levels_first_steps"] = sorted(Counter(round(t.steps[0].eps, 3) for t in none).items())
    # calibration curves and frontiers
    curves: dict[str, list[dict[str, Any]]] = {}
    for name, suite_dir, policy in (
        ("controller", results / CALIB, "marginal_tier"),
        ("band", results / CALIB, "cascade_band2"),
        ("gate", RECORDED, "per_step_eps"),
    ):
        m = manifest(suite_dir)
        c = m[(m.policy == policy) & (m.split == "calib") & (m.label == "grid")].sort_values("knob")
        curves[name] = [
            {
                "knob": float(r["knob"]),
                "errors": round(float(r["final_error"]) * int(r["n"])),
                "cost": float(r["total_cost"]),
            }
            for _, r in c.iterrows()
        ]
    out["curves"] = curves
    out["frontier"] = {
        e: {
            name: min((p["cost"] for p in pts if p["errors"] <= e), default=None)
            for name, pts in curves.items()
        }
        for e in (5, 6, 8, 10, 12, 14, 16, 20)
    }
    # step 1 on test at 0.10: the two arms' decisions on the same questions
    sel = {
        (x["suite"], x["policy"], x["alpha"]): x
        for x in json.loads((OUT / "selection.json").read_text())["selections"]
    }
    test_dir = results / "tier_finqa2_test"
    mt = {t.instance_id: t for t in runs_of(test_dir, "marginal_tier", 0.30, "test")}
    b2 = {t.instance_id: t for t in runs_of(test_dir, "cascade_band2", 0.32, "test")}
    if sel[(CALIB, "marginal_tier", 0.1)]["knob"] != 0.3:
        raise SystemExit("the selected knobs are not those the review reads")

    def first_step(t: Any) -> str:
        acts = [iv.action.value for iv in t.interventions if iv.step == 1]
        return "+".join(a for a in acts if a != "proceed") or "proceed"

    pairs: dict[tuple[str, str], list[float]] = {}
    for iid in mt:
        key = (first_step(mt[iid]), first_step(b2[iid]))
        cell = pairs.setdefault(key, [0, 0.0, 0])
        cell[0] += 1
        cell[1] += mt[iid].total_cost - b2[iid].total_cost
        cell[2] += int(not mt[iid].final_correct) - int(not b2[iid].final_correct)
    out["step1_test_010"] = [
        {"controller": k[0], "band": k[1], "questions": v[0], "cost": v[1], "errors": v[2]}
        for k, v in sorted(pairs.items(), key=lambda kv: -kv[1][0])
    ]
    out["step1_test_010_total"] = {
        "cost": sum(t.total_cost for t in mt.values()) - sum(t.total_cost for t in b2.values()),
        "errors": sum(not t.final_correct for t in mt.values())
        - sum(not t.final_correct for t in b2.values()),
    }
    # the selection redone on resampled calibration questions (clusters by report page)
    task = finqa_task("calib")
    arms = {
        "controller": _calibration_table(results / CALIB, "marginal_tier"),
        "band": _calibration_table(results / CALIB, "cascade_band2"),
        "gate": _calibration_table(RECORDED, "per_step_eps"),
    }
    ids = arms["controller"][0]
    if not ids == arms["band"][0] == arms["gate"][0]:
        raise SystemExit("the arms' calibration runs hold different questions")
    pages = page_clusters(task, ids)
    groups: dict[str, list[int]] = {}
    for i, iid in enumerate(ids):
        groups.setdefault(pages[iid], []).append(i)
    glist = list(groups.values())
    grids = {
        "controller": configured_knobs(results / CALIB, "marginal_tier"),
        "band": configured_knobs(results / CALIB, "cascade_band2"),
        "gate": configured_knobs(RECORDED, "per_step_eps"),
    }
    rng = np.random.default_rng(0)
    resampled = []
    for alpha in TARGETS:
        diffs: dict[str, list[float]] = {"band": [], "gate": []}
        missing = {k: 0 for k in arms}
        for _ in range(resamples):
            pick = np.concatenate([glist[j] for j in rng.integers(0, len(glist), len(glist))])
            chosen: dict[str, float | None] = {}
            for name, (_, knobs, cost, wrong) in arms.items():
                pts = [
                    (float(k), len(pick), int(wrong[j, pick].sum())) for j, k in enumerate(knobs)
                ]
                res = calibrate_knob(
                    name, pts, alpha=alpha, delta=DELTA, pvalue="binomial", seed=0, grid=grids[name]
                )
                if not res.feasible:
                    missing[name] += 1
                    chosen[name] = None
                    continue
                j = int(np.where(np.abs(knobs - res.knob_star) < 1e-12)[0][0])
                chosen[name] = float(cost[j, pick].mean())
            for other in ("band", "gate"):
                a, b = chosen["controller"], chosen[other]
                if a is not None and b is not None:
                    diffs[other].append(a - b)
        for other in ("band", "gate"):
            d = np.array(diffs[other])
            resampled.append(
                {
                    "alpha": alpha,
                    "against": other,
                    "median": float(np.median(d)),
                    "p5": float(np.percentile(d, 5)),
                    "p95": float(np.percentile(d, 95)),
                    "controller_cheaper": float(np.mean(d < 0)),
                    "equal": float(np.mean(d == 0)),
                    "n": len(d),
                    "no_selection": missing,
                }
            )
    out["resampled_selection"] = resampled
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review.json").write_text(json.dumps(out, indent=1, default=str))
    return out


# --- the price sweep (2026-12-02; calibration only, no model call) --------------------------

#: Prices of one answer of the larger model, in units of one expert check. 0.01, 0.05 and 0.2
#: are the suites of the registered run; the others are replayed from the cache.
SWEEP = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
BAND4 = "tier_finqa2_band4_calib"
SIMPLE = ("gate", "band2", "band4")


def sweep_suite(price: float) -> str:
    """The calibration suite that holds the controller's grid at a price of the larger model."""
    for suite_id, known in PRICES.items():
        if abs(known - price) < 1e-12:
            return suite_id
    return f"tier_finqa2_sw{price:g}_calib".replace(".", "p")


def write_sweep_configs(configs_dir: Path) -> list[Path]:
    """Calibration configs of the sweep: the controller at each new price, and the wider band."""
    effects = effect_table(pilot_counts())
    shared = f"results/{CALIB}/artifacts/seed0.json"
    written: dict[str, dict[str, Any]] = {}
    for price in SWEEP:
        suite_id = sweep_suite(price)
        if suite_id in PRICES:
            continue
        written[suite_id] = suite_config(
            suite_id,
            price=price,
            policies={"marginal_tier": GRIDS["marginal_tier"]},
            effects=effects,
            artifact=shared,
        )
    written[BAND4] = suite_config(
        BAND4,
        price=PRICES[CALIB],
        policies={"cascade_band4": GRIDS["cascade_band2"]},
        effects=effects,
        artifact=shared,
    )
    header = (
        "# Written by scripts/tier_cascade.py --sweep-configs: the price sweep of 2026-12-02,\n"
        "# calibration only, replayed from the cache with no model call allowed.\n"
    )
    paths = []
    for suite_id, data in written.items():
        path = configs_dir / f"{suite_id}.yaml"
        path.write_text(header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        paths.append(path)
    return paths


def _calibration_arrays(suite_dir: Path, policy: str) -> dict[str, Any]:
    """Per question and knob, on calibration: cost, wrong final answer, larger-model calls."""
    from ucagent.core.records import Action
    from ucagent.experiments.io import read_trajectories

    m = manifest(suite_dir)
    m = m[(m.policy == policy) & (m.split == "calib") & (m.label == "grid")].sort_values("knob")
    if m.empty:
        raise SystemExit(f"{suite_dir.name}: no calibration grid of {policy}")
    cost, wrong, tier, knobs = [], [], [], []
    ids: list[str] = []
    for _, r in m.iterrows():
        trajs = sorted(read_trajectories(Path(str(r["path"]))), key=lambda t: t.instance_id)
        ids = ids or [t.instance_id for t in trajs]
        if ids != [t.instance_id for t in trajs]:
            raise SystemExit(f"{suite_dir.name}/{policy}: runs hold different questions")
        cost.append([t.total_cost for t in trajs])
        wrong.append([0 if t.final_correct else 1 for t in trajs])
        tier.append([t.count(Action.ASK_MODEL) for t in trajs])
        knobs.append(float(r["knob"]))
    return {
        "ids": ids,
        "knobs": np.array(knobs),
        "cost": np.array(cost),
        "wrong": np.array(wrong),
        "tier": np.array(tier),
    }


def ltt_choice(
    knobs: Any, errors: Sequence[int], n: int, alpha: float, grid: Sequence[float]
) -> int | None:
    """Index of the knob fixed-sequence Learn-then-Test selects, or None without a selection."""
    from ucagent.core.control.ltt import calibrate_knob

    pts = [(float(k), n, int(e)) for k, e in zip(knobs, errors, strict=True)]
    res = calibrate_knob("arm", pts, alpha=alpha, delta=DELTA, pvalue="binomial", seed=0, grid=grid)
    if not res.feasible or res.knob_star is None:
        return None
    return int(np.where(np.abs(np.asarray(knobs) - res.knob_star) < 1e-12)[0][0])


def price_sweep(results: Path, resamples: int = 400) -> dict[str, Any]:
    """The controller against the simple rules at each price of the larger model, on calibration.

    The simple rules ignore prices when they act, so their runs are re-priced: a question's
    cost changes by its larger-model calls times the price difference. The controller is run
    at each price. For every price and target: the calibration cost at each arm's
    Learn-then-Test selection, on the 200 questions and on resampled questions (clusters by
    report page, the same resamples for every price). An arm without a selection in a
    resample is counted at the cost of checking every step there (the gate's most
    conservative knob), the convention of the paper's robustness table.
    """
    from ucagent.experiments.suite import configured_knobs

    task = finqa_task("calib")
    gate = _calibration_arrays(RECORDED, "per_step_eps")
    band2 = _calibration_arrays(results / CALIB, "cascade_band2")
    band4 = _calibration_arrays(results / BAND4, "cascade_band4")
    ids = gate["ids"]
    grids = {
        "gate": configured_knobs(RECORDED, "per_step_eps"),
        "band2": configured_knobs(results / CALIB, "cascade_band2"),
        "band4": configured_knobs(results / BAND4, "cascade_band4"),
    }
    pages = page_clusters(task, ids)
    groups: dict[str, list[int]] = {}
    for i, iid in enumerate(ids):
        groups.setdefault(pages[iid], []).append(i)
    glist = list(groups.values())
    rng = np.random.default_rng(0)
    picks = [
        np.concatenate([glist[j] for j in rng.integers(0, len(glist), len(glist))])
        for _ in range(resamples)
    ]
    base_price = PRICES[CALIB]
    out: dict[str, Any] = {"prices": [], "resamples": resamples, "clusters": len(glist)}
    for price in SWEEP:
        ctrl = _calibration_arrays(results / sweep_suite(price), "marginal_tier")
        if not ctrl["ids"] == ids == band2["ids"] == band4["ids"]:
            raise SystemExit("the arms' calibration runs hold different questions")
        arms = {
            "controller": (ctrl["knobs"], ctrl["cost"], ctrl["wrong"]),
            "gate": (gate["knobs"], gate["cost"], gate["wrong"]),
            "band2": (
                band2["knobs"],
                band2["cost"] + band2["tier"] * (price - base_price),
                band2["wrong"],
            ),
            "band4": (
                band4["knobs"],
                band4["cost"] + band4["tier"] * (price - base_price),
                band4["wrong"],
            ),
        }
        arm_grids = {
            **grids,
            "controller": configured_knobs(results / sweep_suite(price), "marginal_tier"),
        }
        every_step = gate["cost"][0]  # the gate's most conservative knob checks every step
        # descriptive, added after the first reading: the cheapest calibration cost of each arm
        # among its knobs with at most e wrong answers (the best knob in hindsight)
        out.setdefault("frontier", []).append(
            {
                "price": price,
                "arms": {
                    name: {
                        e: (
                            float(cost.mean(axis=1)[wrong.sum(axis=1) <= e].min())
                            if (wrong.sum(axis=1) <= e).any()
                            else None
                        )
                        for e in range(4, 21, 2)
                    }
                    for name, (_, cost, wrong) in arms.items()
                },
            }
        )
        for alpha in TARGETS:
            row: dict[str, Any] = {"price": price, "alpha": alpha}
            for name, (knobs, cost, wrong) in arms.items():
                j = ltt_choice(knobs, wrong.sum(axis=1), len(ids), alpha, arm_grids[name])
                row[name] = (
                    None
                    if j is None
                    else {
                        "knob": float(knobs[j]),
                        "errors": int(wrong[j].sum()),
                        "cost": float(cost[j].mean()),
                    }
                )
            diffs: dict[str, list[float]] = {k: [] for k in (*SIMPLE, "best")}
            both: dict[str, list[float]] = {k: [] for k in SIMPLE}
            missing = {k: 0 for k in arms}
            for pick in picks:
                chosen: dict[str, float] = {}
                selected: dict[str, bool] = {}
                for name, (knobs, cost, wrong) in arms.items():
                    j = ltt_choice(
                        knobs, wrong[:, pick].sum(axis=1), len(pick), alpha, arm_grids[name]
                    )
                    selected[name] = j is not None
                    if j is None:
                        missing[name] += 1
                        chosen[name] = float(every_step[pick].mean())
                    else:
                        chosen[name] = float(cost[j, pick].mean())
                for other in SIMPLE:
                    diffs[other].append(chosen["controller"] - chosen[other])
                    if selected["controller"] and selected[other]:
                        both[other].append(chosen["controller"] - chosen[other])
                diffs["best"].append(chosen["controller"] - min(chosen[k] for k in SIMPLE))
            row["resampled"] = {
                other: {
                    "median": float(np.median(d)),
                    "p5": float(np.percentile(d, 5)),
                    "p95": float(np.percentile(d, 95)),
                    "mean": float(np.mean(d)),
                    "controller_cheaper": float(np.mean(np.array(d) < -1e-12)),
                    "equal": float(np.mean(np.abs(np.array(d)) <= 1e-12)),
                }
                for other, d in diffs.items()
            }
            row["resampled_both_selected"] = {
                other: {
                    "n": len(d),
                    "median": float(np.median(d)) if d else None,
                    "controller_cheaper": float(np.mean(np.array(d) < -1e-12)) if d else None,
                }
                for other, d in both.items()
            }
            row["no_selection"] = missing
            out["prices"].append(row)
    # the registered rule for a "case" (docs/EXPERIMENTS.md, the price sweep of 2026-12-02)
    cases = []
    for price in SWEEP:
        rows = [r for r in out["prices"] if r["price"] == price]
        ok = True
        for r in rows:
            mine = r["controller"]
            others = [r[k]["cost"] for k in SIMPLE if r[k] is not None]
            ok = ok and mine is not None and all(mine["cost"] < c for c in others)
            ok = ok and r["resampled"]["best"]["controller_cheaper"] >= 2 / 3
        if ok:
            cases.append(price)
    out["cases"] = cases
    # held-out, where test runs exist (the three prices of the registered run): not blind
    test_task = finqa_task("test")
    held = []
    sel = {
        (x["suite"], x["policy"], x["alpha"]): x
        for x in json.loads((OUT / "selection.json").read_text())["selections"]
    }
    for suite_id, price in PRICES.items():
        test_dir = results / suite_id.replace("_calib", "_test")
        for alpha in TARGETS:
            mine_sel = sel[(suite_id, "marginal_tier", alpha)]
            band_sel = sel[(CALIB, "cascade_band2", alpha)]
            gate_sel = select_on_calibration(RECORDED, "per_step_eps", alpha)
            mine = per_question(runs_of(test_dir, "marginal_tier", float(mine_sel["knob"]), "test"))
            band = per_question(
                runs_of(
                    results / "tier_finqa2_test", "cascade_band2", float(band_sel["knob"]), "test"
                )
            )
            band = band.assign(cost=band["cost"] + band["tier"] * (price - base_price))
            gate_t = per_question(
                runs_of(RECORDED, "per_step_eps", float(gate_sel["knob"]), "test")
            )
            clusters = page_clusters(test_task, list(mine.index))
            entry: dict[str, Any] = {
                "price": price,
                "alpha": alpha,
                "controller": {
                    "cost": float(mine["cost"].mean()),
                    "error": float(mine["wrong"].mean()),
                },
                "band2": {"cost": float(band["cost"].mean()), "error": float(band["wrong"].mean())},
                "gate": {
                    "cost": float(gate_t["cost"].mean()),
                    "error": float(gate_t["wrong"].mean()),
                },
            }
            for name, other in (("band2", band), ("gate", gate_t)):
                m_, lo, hi = paired_bootstrap(mine["cost"], other["cost"], clusters)
                entry[f"minus_{name}"] = {"mean": m_, "lo": lo, "hi": hi}
            held.append(entry)
    out["held_out_existing"] = held
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prices.json").write_text(json.dumps(out, indent=1))
    return out


# --- tables for the paper (from the records; no model call) ---------------------------------

TABLE_NOTE = "% written by scripts/tier_cascade.py --paper; do not edit by hand\n"
ARM_LABEL = {
    "gate": "Calibrated gate (expert only)",
    "band2": "Band cascade (hand-built)",
    "controller": "Value-of-intervention controller",
}


def held_out_frames(results: Path, suite_id: str, alpha: float) -> dict[str, pd.DataFrame]:
    """Per test question at the knobs selected on calibration: the rule, the cascade, the gate.

    The cascade ignores prices when it acts, so its run of the primary suite is re-priced to
    the suite's price of the larger model.
    """
    sel = {
        (x["suite"], x["policy"], x["alpha"]): x
        for x in json.loads((OUT / "selection.json").read_text())["selections"]
    }
    price = PRICES[suite_id]
    test_dir = results / suite_id.replace("_calib", "_test")
    mine = per_question(
        runs_of(
            test_dir,
            "marginal_tier",
            float(sel[(suite_id, "marginal_tier", alpha)]["knob"]),
            "test",
        )
    )
    band = per_question(
        runs_of(
            results / "tier_finqa2_test",
            "cascade_band2",
            float(sel[(CALIB, "cascade_band2", alpha)]["knob"]),
            "test",
        )
    )
    band = band.assign(cost=band["cost"] + band["tier"] * (price - PRICES[CALIB]))
    gate_knob = float(select_on_calibration(RECORDED, "per_step_eps", alpha)["knob"])
    gate = per_question(runs_of(RECORDED, "per_step_eps", gate_knob, "test"))
    return {"controller": mine, "band2": band, "gate": gate}


def _interval(a: pd.Series, b: pd.Series, clusters: Mapping[str, str]) -> str:
    m, lo, hi = paired_bootstrap(a, b, clusters)
    return f"${m:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]"


def paper_tables(results: Path, tables_dir: Path) -> dict[str, Any]:
    """LaTeX tables of the middle-tier experiment, and the numbers the paper's text quotes."""
    test_task = finqa_task("test")
    out: dict[str, Any] = {"held_out": []}
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. the main table: the 0.10 target at the registered price
    frames = held_out_frames(results, CALIB, 0.10)
    clusters = page_clusters(test_task, list(frames["gate"].index))
    rows = []
    for arm in ("gate", "controller", "band2"):
        f = frames[arm]
        tier = "--" if arm == "gate" else f"{f['tier'].mean():.3f}"
        diff = "--" if arm == "gate" else _interval(f["cost"], frames["gate"]["cost"], clusters)
        rows.append(
            f"{ARM_LABEL[arm]} & {100 * f['wrong'].mean():.1f} & {f['cost'].mean():.2f} & "
            f"{f['expert'].mean():.3f} & {tier} & {diff} \\\\"
        )
    (tables_dir / "table_tier.tex").write_text(
        TABLE_NOTE
        + "\\begin{tabular}{@{}l rrrr l@{}}\n\\toprule\n"
        + "Policy & Error (\\%) & Cost & Expert checks & Larger-model answers & "
        + "Cost minus the gate's \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # 2. every price and both targets, held out
    lines = []
    for suite_id, price in sorted(PRICES.items(), key=lambda kv: kv[1]):
        for alpha in TARGETS:
            f = held_out_frames(results, suite_id, alpha)
            entry: dict[str, Any] = {"price": price, "alpha": alpha}
            for arm, frame in f.items():
                entry[arm] = {
                    "cost": float(frame["cost"].mean()),
                    "error": float(frame["wrong"].mean()),
                    "expert": float(frame["expert"].mean()),
                    "tier": float(frame["tier"].mean()),
                }
            pairs = {
                "controller_minus_gate": ("controller", "gate"),
                "band2_minus_gate": ("band2", "gate"),
                "controller_minus_band2": ("controller", "band2"),
            }
            for name, (a, b) in pairs.items():
                m, lo, hi = paired_bootstrap(f[a]["cost"], f[b]["cost"], clusters)
                entry[name] = {"mean": m, "lo": lo, "hi": hi}
            out["held_out"].append(entry)

            def cell(arm: str, e: Mapping[str, Any] = entry) -> str:
                return f"{e[arm]['cost']:.3f} ({100 * e[arm]['error']:.1f})"

            def gap(name: str, e: Mapping[str, Any] = entry) -> str:
                d = e[name]
                return f"${d['mean']:+.3f}$ [${d['lo']:+.3f}$, ${d['hi']:+.3f}$]"

            lines.append(
                f"{alpha:.2f} & {price:g} & {cell('gate')} & {cell('controller')} & "
                f"{cell('band2')} & "
                f"{gap('controller_minus_gate')} & {gap('band2_minus_gate')} & "
                f"{gap('controller_minus_band2')} \\\\"
            )
    (tables_dir / "table_tier_prices.tex").write_text(
        TABLE_NOTE
        + "\\begin{tabular}{@{}rr lll lll@{}}\n\\toprule\n"
        + "Target & Price & Gate & Controller & Cascade & Controller $-$ gate & "
        + "Cascade $-$ gate & Controller $-$ cascade \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # 3. the calibration sweep over prices
    sweep = json.loads((OUT / "prices.json").read_text())
    lines = []
    for alpha in TARGETS:
        for row in sweep["prices"]:
            if row["alpha"] != alpha:
                continue
            costs = " & ".join(
                "--" if row[k] is None else f"{row[k]['cost']:.3f}"
                for k in ("gate", "band2", "band4", "controller")
            )
            rs = row["resampled"]
            shares = " & ".join(
                f"{100 * rs[k]['controller_cheaper']:.0f}"
                for k in ("gate", "band2", "band4", "best")
            )
            lines.append(f"{alpha:.2f} & {row['price']:g} & {costs} & {shares} \\\\")
        if alpha == TARGETS[0]:
            lines.append("\\midrule")
    (tables_dir / "table_tier_sweep.tex").write_text(
        TABLE_NOTE
        + "\\begin{tabular}{@{}rr rrrr rrrr@{}}\n\\toprule\n"
        + "&&\\multicolumn{4}{c}{Calibration cost at the selection}"
        + "&\\multicolumn{4}{c}{Controller cheaper, \\% of resamples, than}\\\\\n"
        + "\\cmidrule(lr){3-6} \\cmidrule(l){7-10}\n"
        + "Target & Price & Gate & Cascade & Wide cascade & Controller & gate & cascade & "
        + "wide cascade & best of three \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # 4. the larger model: the rates assumed and seen, and the posterior errors
    review_data = json.loads((OUT / "review.json").read_text())
    counts = pilot_counts()
    lines = []
    for group in ("agree", "disagree"):
        w, r = counts[f"wrong_{group}"], counts[f"right_{group}"]
        nw, nr = sum(w.values()), sum(r.values())
        cells = [
            f"{w['fix']}/{nw}, {w['same_wrong']}/{nw}",
            f"{r['breaks']}/{nr}",
        ]
        for split in ("calib", "test"):
            t = next(
                x
                for x in review_data["rate_transfer"]
                if x["split"] == split and x["group"] == group
            )
            cells += [
                f"{t['fix']}/{t['wrong']}, {t['same_wrong']}/{t['wrong']}",
                f"{t['breaks']}/{t['right']}",
            ]
        label = "samples agree" if group == "agree" else "samples disagree"
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    (tables_dir / "table_tier_rates.tex").write_text(
        TABLE_NOTE
        + "\\begin{tabular}{@{}l ll ll ll@{}}\n\\toprule\n"
        + "&\\multicolumn{2}{c}{Training steps (pilot)}&\\multicolumn{2}{c}{Calibration}"
        + "&\\multicolumn{2}{c}{Test}\\\\\n"
        + "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(l){6-7}\n"
        + "Agent's step & fixed, repeated & broken & fixed, repeated & broken & "
        + "fixed, repeated & broken \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )
    lines = []
    for post in review_data["posteriors"]:
        label = "samples agree" if post["group"] == "agree" else "samples disagree"
        lines.append(
            f"{label}, same answer & {post['same_n']} & {post['same_predicted']:.3f} & "
            f"{post['same_observed']:.3f} \\\\"
        )
        lines.append(
            f"{label}, other answer (the larger model's) & {post['differs_n']} & "
            f"{post['differs_tier_predicted']:.3f} & {post['differs_tier_observed']:.3f} \\\\"
        )
    (tables_dir / "table_tier_posterior.tex").write_text(
        TABLE_NOTE
        + "\\begin{tabular}{@{}l rrr@{}}\n\\toprule\n"
        + "After the larger model's answer & Steps & Predicted error & Observed error \\\\\n"
        + "\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )
    (OUT / "paper.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    for flag in (
        "--configs",
        "--effects",
        "--t0",
        "--preflight",
        "--smoke",
        "--select",
        "--report",
        "--review",
        "--sweep-configs",
        "--prices",
        "--paper",
    ):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--tables-dir", type=Path, default=Path("docs/figures/framework"))
    args = parser.parse_args(argv)
    if args.configs:
        for path in write_configs(args.configs_dir):
            print(path)
    if args.effects:
        table = effect_table(pilot_counts())
        print(
            json.dumps(
                {"counts": {g: dict(c) for g, c in pilot_counts().items()}, "rates": table},
                indent=1,
            )
        )
        problems = check_configs(args.configs_dir)
        print("configs: " + ("; ".join(problems) if problems else "every rate equals the table"))
        if problems:
            return 1
    if args.t0:
        out = t0(args.results)
        print(json.dumps(out, indent=1))
        return 0 if out["holds"] else 1
    if args.preflight:
        problems = preflight(args.limit)
        print("preflight: " + ("ok" if not problems else "\n- " + "\n- ".join(problems)))
        return 1 if problems else 0
    if args.smoke:
        return smoke(args.limit, args.configs_dir)
    if args.select:
        chosen = selections(args.results)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "selection.json").write_text(json.dumps({"selections": chosen}, indent=1))
        for s in chosen:
            print(json.dumps(s))
        for path in test_configs(chosen, args.configs_dir):
            print(path)
    if args.report:
        print(json.dumps(report(args.results), indent=1))
    if args.review:
        print(json.dumps(review(args.results), indent=1, default=str))
    if args.sweep_configs:
        for path in write_sweep_configs(args.configs_dir):
            print(path)
    if args.prices:
        print(json.dumps(price_sweep(args.results), indent=1))
    if args.paper:
        print(json.dumps(paper_tables(args.results, args.tables_dir), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
