"""Pilot for a two-tier cascade: does a more expensive tier fix the cheap model's errors, and
what does one of its calls cost?

Usage::

    uv run python scripts/tier_pilot.py                       # dry: the steps and the calls
    uv run python scripts/tier_pilot.py --run --call-limit N  # the calls, up to the limit
    uv run python scripts/tier_pilot.py --report              # the tables, from the records

The cheap model is the one of a finished suite. Its training fit (policy ``none``, ``K'``
samples per step) is replayed from the response cache with model calls forbidden, as
``scripts/estimator_arms.py`` does, so every labelled training step is known with the answer
the cheap model commits from its first ``K`` samples. The steps fall into four groups: the
cheap model is wrong or right, and its samples agree or disagree. Every wrong step is taken
and a seeded random sample of each right group; the weights ``N_g / n_g`` carry a figure
back to all training steps.

A *tier* is a model with its settings that answers the same step prompt once. The script
rebuilds each prompt from the replayed trajectory and, before any call, checks that the cache
holds that prompt for the cheap model, so that a tier is asked exactly what the cheap model
was asked. A tier's answer is labelled by the task's local rule. A wrong step that the tier
answers right is *fixed*; a right step that it answers wrong is *broken*.

``--dry`` (the default) makes no model call: it lists the groups, the steps taken and the
calls a run would make. ``--run`` makes the calls, tier by tier, so that a model is loaded
once. For each tier and suite the first calls run one at a time and are timed; the first call
of a tier is left out of the timing because it includes loading the model. These calls are
also a gate: the run stops when a reply has no ``Answer:`` line or a call after the first
takes too long. The other calls run a few at a time; the run stops when too large a share of a
tier's replies is cut at its output cap. Last, the cheap model itself is timed on the first
prompts of each suite, at a sample index that no run reads. Every call is appended to
``records.jsonl`` as it returns, so an interrupted run resumes without repeating a call.

``--report`` prints, per suite and tier: the fix and break rates by group with Wilson
intervals; how often an unfixed step repeats the cheap model's answer; the tier's step error
weighted to all training steps, beside the cheap model's; whether the tier's stated confidence
ranks its own errors; replies without an answer line or cut at the cap; tokens and seconds per
call as multiples of a cheap call; and a step-level projection of a cascade that sends a step
to the tier when the cheap signal (confidence-weighted agreement of the first 1, 3 or ``K``
samples) is above a threshold. The projection ignores what a changed answer does to the later
steps of a question. The report also writes the confident errors that no tier fixes, with
their prompts, to a file for reading.

Everything but the tiers' replies is read from the suites' files and the cache.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import re
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from langchain_core.messages import BaseMessage
from sklearn.metrics import roc_auc_score

import estimator_arms as ea  # forbids model calls for everything built by the runner
from ucagent.config import get_settings
from ucagent.core.graph.nodes import parse_confidence
from ucagent.core.llm.backend import get_chat_model
from ucagent.core.llm.cache import cache_key, model_tag
from ucagent.core.records import Trajectory
from ucagent.core.uq.base import StepContext, make_estimator
from ucagent.core.uq.equivalence import make_judge
from ucagent.core.utils import stable_hash
from ucagent.experiments.config import ExperimentConfig
from ucagent.experiments.runner import build_task, model_digest

GROUPS = ("wrong_agree", "wrong_disagree", "right_disagree", "right_agree")
GROUP_TEXT = {
    "wrong_agree": "cheap model wrong, samples agree",
    "wrong_disagree": "cheap model wrong, samples disagree",
    "right_disagree": "cheap model right, samples disagree",
    "right_agree": "cheap model right, samples agree",
}
ANSWER_LINE = re.compile(r"Answer:\s*(.+)", re.IGNORECASE)  # as the tasks' ``parse_answer``
CHEAP = "cheap"  # the name under which the cheap model's timing calls are recorded
SHARES = (0.05, 0.1, 0.2, 0.3, 0.5)  # shares of steps sent to the tier in the projection
Z95 = 1.959964


class Stop(RuntimeError):
    """A stop rule of the run was met; the message says which."""


@dataclass(frozen=True)
class Tier:
    """A model with its settings; it answers a step prompt once, at ``sample_index``."""

    name: str
    backend: str
    temperature: float
    model_kwargs: dict[str, Any]
    sample_index: int = 0

    @property
    def tag(self) -> str:
        """The model tag under which the cache keeps the tier's replies."""
        return model_tag(self.backend, self.model_kwargs)

    @property
    def cap(self) -> int | None:
        """The output cap in tokens, if the settings have one."""
        value = self.model_kwargs.get("num_predict")
        return int(value) if value is not None else None


@dataclass(frozen=True)
class Gate:
    """The stop rules of a run."""

    sequential_calls: int = 20  # per tier and suite: one at a time, timed
    max_seconds: float = 120.0  # for a sequential call after a tier's first
    max_cut_share: float = 0.05  # of a tier's replies, cut at its output cap
    min_replies_for_cut: int = 40  # the cut rule is read from this many replies on


@dataclass
class Step:
    """One labelled training step as the cheap model saw it."""

    suite: str
    key: str  # "<instance id>/<samples key>": the step across batch sizes
    instance_id: str
    step: int
    group: str
    cheap_answer: str  # committed from the first K samples
    signal: dict[int, float]  # k -> confidence-weighted agreement of the first k samples
    wrong: dict[int, bool]  # k -> the answer committed from the first k samples is wrong


@dataclass
class Suite:
    """A finished suite's training steps, grouped, with the steps taken for the pilot."""

    label: str
    cfg: ExperimentConfig
    task: Any
    trajectories: dict[str, Trajectory]
    steps: list[Step]
    judge: Any = None  # the suite's equivalence rule, for "the same answer again"
    selected: list[Step] = field(default_factory=list)  # in call order
    weights: dict[str, float] = field(default_factory=dict)  # by group: N_g / n_g

    @property
    def k(self) -> int:
        """The cheap model's batch size at run time."""
        return int(self.cfg.llm.K)

    def sizes(self) -> dict[str, int]:
        """Training steps per group."""
        return {g: sum(s.group == g for s in self.steps) for g in GROUPS}

    def taken(self) -> dict[str, int]:
        """Steps taken per group."""
        return {g: sum(s.group == g for s in self.selected) for g in GROUPS}


# --- the cheap model's training steps -------------------------------------------------------------


def batch_sizes(k: int) -> list[int]:
    """The batch sizes at which the cheap signal is read: 1, 3 and ``K``."""
    return sorted({b for b in (1, 3, k) if b <= k})


def build_suite(label: str, cfg: ExperimentConfig, trajectories: Sequence[Trajectory]) -> Suite:
    """Group every labelled on-track training step by what the cheap model did with K samples."""
    task = build_task(cfg)
    k = int(cfg.llm.K)
    rows: dict[str, dict[int, ea.StepRow]] = defaultdict(dict)
    for row in ea.step_rows(cfg, trajectories, batch_sizes(k)):
        rows[row.key][row.k] = row
    judge = make_judge(cfg.uq.equivalence)
    estimator = make_estimator("semantic_entropy", judge)
    steps: list[Step] = []
    for t in trajectories:
        inst = task.get_instance(t.instance_id)
        for rec in t.steps:
            key = f"{t.instance_id}/{rec.samples_key}"
            by_k = rows.get(key)
            if by_k is None or k not in by_k:
                continue  # not a model step, off track, or fewer than K samples
            ctx = StepContext(
                instance_id=t.instance_id,
                step=rec.step,
                attempt=0,
                current=rec.context,
                n_steps=t.n_steps,
            )
            committed = estimator.estimate(ea._samples(t, rec.samples_key)[:k], ctx).committed
            wrong = not task.is_locally_correct(inst, rec.step, rec.context, committed)
            if wrong != by_k[k].wrong:
                raise RuntimeError(f"{key}: the committed answer does not match step_rows")
            group = ("wrong" if wrong else "right") + (
                "_agree" if by_k[k].unanimous else "_disagree"
            )
            steps.append(
                Step(
                    suite=label,
                    key=key,
                    instance_id=t.instance_id,
                    step=rec.step,
                    group=group,
                    cheap_answer=committed,
                    signal={b: float(r.features["conf_agreement"]) for b, r in by_k.items()},
                    wrong={b: bool(r.wrong) for b, r in by_k.items()},
                )
            )
    return Suite(label, cfg, task, {t.instance_id: t for t in trajectories}, steps, judge)


def select(suite: Suite, wanted: Mapping[str, Any], seed: int) -> None:
    """Take the steps of each group (``"all"`` or a number, drawn with a fixed seed).

    The steps taken are put in one seeded order, so that the first calls of a run, which
    are timed, mix the groups.
    """
    chosen: list[Step] = []
    weights: dict[str, float] = {}
    for group in GROUPS:
        pool = sorted((s for s in suite.steps if s.group == group), key=lambda s: s.key)
        want = wanted.get(group, "all")
        n = len(pool) if want == "all" else min(int(want), len(pool))
        rng = random.Random(stable_hash("tier_pilot", seed, suite.label, group))
        take = pool if n == len(pool) else rng.sample(pool, n)
        weights[group] = len(pool) / n if n else 0.0
        chosen += take
    chosen.sort(key=lambda s: s.key)
    random.Random(stable_hash("tier_pilot", seed, suite.label, "order")).shuffle(chosen)
    suite.selected, suite.weights = chosen, weights


def record_of(suite: Suite, step: Step) -> tuple[int, Any]:
    """The position and the record of a step in its replayed trajectory."""
    t = suite.trajectories[step.instance_id]
    for j, rec in enumerate(t.steps):
        if f"{t.instance_id}/{rec.samples_key}" == step.key:
            return j, rec
    raise KeyError(step.key)


def rebuild_messages(suite: Suite, step: Step) -> list[BaseMessage]:
    """The prompt of a step as the uncontrolled run built it: the committed history, the draw."""
    t = suite.trajectories[step.instance_id]
    j, rec = record_of(suite, step)
    inst = suite.task.get_instance(t.instance_id)
    return list(suite.task.step_prompt(inst, rec.step, list(t.steps[:j]), rec.draw))


def cheap_tier(suite: Suite, sample_index: int = 0) -> Tier:
    """The cheap model of a suite, as a tier."""
    llm = suite.cfg.llm
    return Tier(CHEAP, llm.backend, float(llm.temperature), dict(llm.model_kwargs), sample_index)


def key_of(tier: Tier, messages: list[BaseMessage]) -> str:
    """The cache key of a tier's reply to a prompt."""
    return cache_key(tier.tag, messages, tier.temperature, tier.sample_index)


def prompt_check(suite: Suite, known: Callable[[str], bool]) -> int:
    """Every rebuilt prompt must be one the cache holds for the cheap model; else stop."""
    cheap = cheap_tier(suite)
    missing = [
        s.key for s in suite.selected if not known(key_of(cheap, rebuild_messages(suite, s)))
    ]
    if missing:
        raise SystemExit(
            f"{suite.label}: {len(missing)} of {len(suite.selected)} rebuilt prompts are not in "
            f"the cache for the cheap model (first: {missing[0]}); no call was made"
        )
    return len(suite.selected)


# --- the cache, read-only -------------------------------------------------------------------------


class ReadOnlyCache:
    """Lookups in the response cache through a read-only connection (one per thread)."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            self._local.conn = conn
        return conn

    def row(self, key: str) -> tuple[str, int, int] | None:
        """Reply, input tokens and output tokens of a cached request, or None."""
        found = (
            self._conn()
            .execute(
                "SELECT response, input_tokens, output_tokens FROM responses WHERE key = ?", (key,)
            )
            .fetchone()
        )
        return None if found is None else (str(found[0]), int(found[1]), int(found[2]))

    def known(self, key: str) -> bool:
        """Whether the cache holds the request."""
        return self.row(key) is not None

    def counter(self) -> int:
        """The lifetime count of real calls."""
        found = self._conn().execute("SELECT value FROM counters WHERE name = 'calls'").fetchone()
        return int(found[0]) if found else 0


# --- the run --------------------------------------------------------------------------------------


class Records:
    """The calls made so far, one JSON line each; appended as they return."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.rows: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.rows.append(json.loads(line))
        self._seen = {(r["suite"], r["tier"], r["key"]) for r in self.rows}

    def has(self, suite: str, tier: str, key: str) -> bool:
        """Whether the call is on record."""
        return (suite, tier, key) in self._seen

    def add(self, row: dict[str, Any]) -> None:
        """Append one call."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            self.rows.append(row)
            self._seen.add((row["suite"], row["tier"], row["key"]))

    def of(self, tier: str, suite: str | None = None) -> list[dict[str, Any]]:
        """The calls of a tier, on one suite or on all."""
        with self._lock:
            return [
                r for r in self.rows if r["tier"] == tier and (suite is None or r["suite"] == suite)
            ]


def ask(
    suite: Suite,
    step: Step,
    tier: Tier,
    llm: Any,
    clock: Callable[[], float],
    sequential: bool,
    warm: bool,
) -> dict[str, Any]:
    """One call of a tier on a step, as a record: the reply, its label, tokens and seconds."""
    messages = rebuild_messages(suite, step)
    start = clock()
    message = llm.invoke(messages, sample_index=tier.sample_index)
    seconds = clock() - start
    text = message.content if isinstance(message.content, str) else str(message.content)
    real = (getattr(message, "response_metadata", None) or {}).get("cache") != "hit"
    stored = llm.store.get(key_of(tier, messages)) if hasattr(llm, "store") else None
    tokens_in = int(stored["input_tokens"]) if stored else 0
    tokens_out = int(stored["output_tokens"]) if stored else 0
    _, rec = record_of(suite, step)
    inst = suite.task.get_instance(step.instance_id)
    answer = suite.task.parse_answer(text)
    ctx = StepContext(
        instance_id=step.instance_id,
        step=rec.step,
        attempt=0,
        current=rec.context,
        n_steps=suite.trajectories[step.instance_id].n_steps,
    )
    return {
        "suite": suite.label,
        "tier": tier.name,
        "key": step.key,
        "group": step.group,
        "answer": answer,
        "confidence": parse_confidence(text),
        "answer_line": ANSWER_LINE.search(text) is not None,
        "correct": bool(suite.task.is_locally_correct(inst, rec.step, rec.context, answer)),
        "same_as_cheap": bool(suite.judge.same(answer, step.cheap_answer, ctx)),
        "cheap_answer": step.cheap_answer,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cut": tier.cap is not None and tokens_out >= tier.cap,
        "real": bool(real),
        "seconds": float(seconds) if real else None,
        "sequential": sequential,
        "timed": bool(real and sequential and warm),  # not a tier's first call: no model load
    }


def cut_rule(records: Records, tier: Tier, gate: Gate) -> None:
    """Stop when too large a share of a tier's replies is cut at its output cap."""
    rows = records.of(tier.name)
    cut = sum(bool(r["cut"]) for r in rows)
    if len(rows) >= gate.min_replies_for_cut and cut > gate.max_cut_share * len(rows):
        raise Stop(
            f"tier {tier.name}: {cut} of {len(rows)} replies are cut at the output cap of "
            f"{tier.cap} tokens (more than {gate.max_cut_share:.0%})"
        )


def run_tier(
    tier: Tier,
    suites: Sequence[Suite],
    records: Records,
    llm: Any,
    gate: Gate,
    workers: int,
    clock: Callable[[], float] = time.perf_counter,
    only_sequential: bool = False,
    log: Callable[[str], None] = lambda _line: None,
) -> None:
    """All calls of a tier: per suite the first ones in turn (timed, the gate), then the rest."""
    warm = False  # the tier has answered once in this process: its model is loaded
    for suite in suites:
        done = len(records.of(tier.name, suite.label))
        todo = [s for s in suite.selected if not records.has(suite.label, tier.name, s.key)]
        if only_sequential:
            todo = [s for s in suite.selected[: gate.sequential_calls] if s in todo]
        for step in todo[: max(0, gate.sequential_calls - done) if not only_sequential else None]:
            row = ask(suite, step, tier, llm, clock, sequential=True, warm=warm)
            records.add(row)
            took = "cached" if row["seconds"] is None else f"{row['seconds']:.1f} s"
            log(f"tier {tier.name}, {suite.label}: {step.key} in turn, {took}")
            if not row["answer_line"]:
                raise Stop(
                    f"tier {tier.name}, {suite.label}: the reply to {step.key} has no answer line"
                )
            if row["real"] and warm and row["seconds"] > gate.max_seconds:
                raise Stop(
                    f"tier {tier.name}, {suite.label}: the call for {step.key} took "
                    f"{row['seconds']:.0f} s (limit {gate.max_seconds:.0f} s)"
                )
            warm = warm or bool(row["real"])
    if only_sequential:
        return
    for suite in suites:
        todo = [s for s in suite.selected if not records.has(suite.label, tier.name, s.key)]
        if not todo:
            continue
        log(f"tier {tier.name}, {suite.label}: {len(todo)} calls, up to {workers} at a time")
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [
                pool.submit(ask, suite, step, tier, llm, clock, False, True) for step in todo
            ]
            try:
                for future in as_completed(futures):
                    records.add(future.result())
                    cut_rule(records, tier, gate)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    cut_rule(records, tier, gate)


def git_state(repo: Path) -> tuple[str, bool]:
    """The commit of the checkout and whether a tracked file is modified."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def make_model(tier: Tier, call_limit: int) -> Any:
    """The cached, cost-guarded model of a tier; the lifetime call limit is explicit."""
    env = get_settings()
    return get_chat_model(
        tier.backend,
        temperature=tier.temperature,
        cache_path=env.cache_path,
        max_calls=call_limit,
        max_usd=env.max_usd,
        model_kwargs=tier.model_kwargs,
    )


# --- the report -----------------------------------------------------------------------------------


def wilson(hits: int, n: int) -> tuple[float, float]:
    """Wilson 95 % interval of a share."""
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    centre = p + Z95**2 / (2 * n)
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n))
    return (
        max(0.0, (centre - half) / (1 + Z95**2 / n)),
        min(1.0, (centre + half) / (1 + Z95**2 / n)),
    )


def share(hits: int, n: int) -> str:
    """``hits of n (share, interval)``."""
    if n == 0:
        return "0 of 0"
    low, high = wilson(hits, n)
    return f"{hits} of {n} ({hits / n:.1%}; {low:.1%} to {high:.1%})"


def stratified_total(strata: Mapping[str, tuple[int, Sequence[float]]]) -> tuple[float, float]:
    """Estimated population total of a variable and its standard error.

    ``strata`` maps a group to its population size and the sampled values. A group taken in
    full adds no variance (finite-population correction).
    """
    total = variance = 0.0
    for size, values in strata.values():
        n = len(values)
        if n == 0:
            continue
        total += size * statistics.fmean(values)
        if 1 < n < size:
            variance += size * size * (1 - n / size) * statistics.variance(values) / n
    return total, math.sqrt(variance)


def projection(
    suite: Suite, tier_wrong: Mapping[str, bool], k: int, multiple: float
) -> list[tuple[str, float, float, float, float | None, float | None]]:
    """A cascade on the training steps: (rule, share sent, error, its standard error, cost,
    error of sending the same share at random).

    The cheap model answers every step from its first ``k`` samples; a step whose signal is
    above the threshold goes to the tier, whose answer then stands. Cost is in cheap calls
    per step, the tier's call counted as ``multiple`` cheap calls. The cheap model's errors
    are counted over all training steps; the tier's are estimated from the steps taken.
    """
    steps = [s for s in suite.steps if k in s.signal]
    n = len(steps)
    sizes = suite.sizes()
    taken = [s for s in suite.selected if s.key in tier_wrong and k in s.signal]
    cheap_error = sum(s.wrong[k] for s in steps) / n

    def tier_part(sent: Callable[[Step], bool]) -> tuple[float, float]:
        strata = {
            g: (sizes[g], [float(sent(s) and tier_wrong[s.key]) for s in taken if s.group == g])
            for g in GROUPS
        }
        return stratified_total(strata)

    all_total, all_se = tier_part(lambda _s: True)
    tier_error = all_total / n
    out: list[tuple[str, float, float, float, float | None, float | None]] = [
        (f"cheap model only, {k} sample(s)", 0.0, cheap_error, 0.0, float(k), None),
        ("tier only", 1.0, tier_error, all_se / n, multiple, None),
    ]
    signals = sorted(s.signal[k] for s in steps)

    def above(threshold: float) -> float:
        return (n - bisect.bisect_right(signals, threshold)) / n

    seen: set[float] = set()
    for target in SHARES:
        # the threshold whose share of steps above it is nearest to the target
        best = min(sorted(set(signals)), key=lambda t: abs(above(t) - target))
        if best in seen:
            continue
        seen.add(best)
        sent_share = above(best)
        if sent_share in (0.0, 1.0):
            continue
        kept_wrong = sum(s.wrong[k] for s in steps if s.signal[k] <= best)
        total, se = tier_part(lambda s, t=best: s.signal[k] > t)
        out.append(
            (
                f"tier where the signal is above {best:.3f}",
                sent_share,
                (kept_wrong + total) / n,
                se / n,
                k + sent_share * multiple,
                (1 - sent_share) * cheap_error + sent_share * tier_error,
            )
        )
    return out


def weighted_mean(suite: Suite, values: Mapping[str, float]) -> float | None:
    """Mean of a per-step value over the steps taken, weighted to all training steps."""
    pairs = [(suite.weights[s.group], values[s.key]) for s in suite.selected if s.key in values]
    weight = sum(w for w, _ in pairs)
    return sum(w * v for w, v in pairs) / weight if weight else None


def ratio(a: float | None, b: float | None) -> str:
    """``a / b`` as a multiple, or n/a."""
    return "n/a" if not a or not b else f"{a / b:.1f}"


def report(
    suites: Sequence[Suite],
    tiers: Sequence[Tier],
    records: Records,
    cache: ReadOnlyCache | None,
    out_dir: Path | None,
) -> list[str]:
    """The tables of the pilot, as markdown lines."""
    out: list[str] = ["### Tier pilot: results", ""]
    unfixed: list[str] = []
    for suite in suites:
        sizes, taken = suite.sizes(), suite.taken()
        n = len(suite.steps)
        cheap_wrong = sum(s.wrong[suite.k] for s in suite.steps)
        by_key = {s.key: s for s in suite.selected}
        out += [
            f"**{suite.label}** ({n} labelled training steps; the cheap model is wrong on "
            f"{cheap_wrong}, {cheap_wrong / n:.1%}, with {suite.k} samples)",
            "",
        ]
        # seconds of the cheap model on the timed prompts
        cheap_seconds = {
            r["key"]: float(r["seconds"]) for r in records.of(CHEAP, suite.label) if r["timed"]
        }
        cheap_tokens_in: dict[str, float] = {}
        cheap_tokens_out: dict[str, float] = {}
        if cache is not None:
            for step in suite.selected:
                messages = rebuild_messages(suite, step)
                rows = [cache.row(key_of(cheap_tier(suite, j), messages)) for j in range(suite.k)]
                found = [r for r in rows if r is not None]
                if found:
                    cheap_tokens_in[step.key] = statistics.fmean(r[1] for r in found)
                    cheap_tokens_out[step.key] = statistics.fmean(r[2] for r in found)
        for tier in tiers:
            rows = {r["key"]: r for r in records.of(tier.name, suite.label) if r["key"] in by_key}
            out += [
                f"*Tier {tier.name}* (`{tier.tag}`, temperature {tier.temperature:g}): "
                f"{len(rows)} of {len(suite.selected)} steps answered.",
                "",
            ]
            if not rows:
                continue
            got = {g: [r for r in rows.values() if r["group"] == g] for g in GROUPS}
            right = {g: sum(bool(r["correct"]) for r in got[g]) for g in GROUPS}
            wrong_all = got["wrong_agree"] + got["wrong_disagree"]
            fixed_all = right["wrong_agree"] + right["wrong_disagree"]
            complete = len(rows) == len(suite.selected)
            if not complete:
                out += [
                    "The tier has not answered every step taken: the counts below are of the "
                    "steps answered so far, in call order, and nothing is weighted to all "
                    "training steps.",
                    "",
                ]
            out += [
                "| group | training steps | taken | answered | tier right | tier wrong |",
                "|---|---|---|---|---|---|",
                *(
                    f"| {GROUP_TEXT[g]} | {sizes[g]} | {taken[g]} | {len(got[g])} | "
                    f"{share(right[g], len(got[g]))} | {len(got[g]) - right[g]} |"
                    for g in GROUPS
                ),
                "",
                f"- Fixed, of the cheap model's wrong steps: {share(fixed_all, len(wrong_all))}; "
                f"confident errors {share(right['wrong_agree'], len(got['wrong_agree']))}, the "
                f"others {share(right['wrong_disagree'], len(got['wrong_disagree']))}.",
            ]
            for g in ("wrong_agree", "wrong_disagree"):
                left = [r for r in got[g] if not r["correct"]]
                same = sum(bool(r["same_as_cheap"]) for r in left)
                out.append(
                    f"- Not fixed, {GROUP_TEXT[g]}: {len(left)}; the tier gives the cheap "
                    f"model's answer again in {share(same, len(left))}."
                )
            for g in ("right_disagree", "right_agree"):
                out.append(
                    f"- Broken, {GROUP_TEXT[g]}: {share(len(got[g]) - right[g], len(got[g]))}."
                )
            tier_wrong = {key: not r["correct"] for key, r in rows.items()}
            total, se = stratified_total(
                {
                    g: (
                        sizes[g],
                        [
                            float(tier_wrong[s.key])
                            for s in suite.selected
                            if s.group == g and s.key in tier_wrong
                        ],
                    )
                    for g in GROUPS
                }
            )
            error = total / n
            if complete:
                out.append(
                    f"- Step error weighted to all training steps: tier {error:.1%} (standard "
                    f"error {se / n:.1%}); cheap model {cheap_wrong / n:.1%}; two thirds of the "
                    f"cheap model's: {2 * cheap_wrong / (3 * n):.1%}."
                )
            stated = [(key, r) for key, r in rows.items() if r["confidence"] is not None]
            labels = [int(not r["correct"]) for _, r in stated]
            if complete and stated and 0 < sum(labels) < len(labels):
                auroc = roc_auc_score(
                    labels,
                    [1.0 - float(r["confidence"]) for _, r in stated],
                    sample_weight=[suite.weights[by_key[key].group] for key, _ in stated],
                )
                out.append(
                    f"- The tier's stated confidence ranks its own errors with AUROC {auroc:.3f} "
                    f"(weighted; {len(stated)} of {len(rows)} replies state one)."
                )
            no_line = sum(not r["answer_line"] for r in rows.values())
            cut = sum(bool(r["cut"]) for r in rows.values())
            out.append(
                f"- Replies without an answer line: {share(no_line, len(rows))}; cut at the "
                f"output cap ({tier.cap} tokens): {share(cut, len(rows))}."
            )
            tokens_in = weighted_mean(suite, {k: float(r["input_tokens"]) for k, r in rows.items()})
            tokens_out = weighted_mean(
                suite, {k: float(r["output_tokens"]) for k, r in rows.items()}
            )
            cheap_in = weighted_mean(suite, cheap_tokens_in)
            cheap_out = weighted_mean(suite, cheap_tokens_out)
            scope = "weighted to all training steps" if complete else "on the steps answered"
            if tokens_in is not None and cheap_in:
                out.append(
                    f"- Tokens per call, {scope}: input {tokens_in:.0f} "
                    f"(cheap model {cheap_in:.0f}; {ratio(tokens_in, cheap_in)} times), output "
                    f"{tokens_out:.0f} (cheap model {cheap_out:.0f}; "
                    f"{ratio(tokens_out, cheap_out)} times)."
                )
            timed = {k: float(r["seconds"]) for k, r in rows.items() if r["timed"]}
            paired = sorted(set(timed) & set(cheap_seconds))
            multiple: float | None = None
            if paired:
                tier_s = statistics.fmean(timed[k] for k in paired)
                cheap_s = statistics.fmean(cheap_seconds[k] for k in paired)
                multiple = tier_s / cheap_s
                paired_median = statistics.median(timed[k] / cheap_seconds[k] for k in paired)
                out.append(
                    f"- Seconds per call on {len(paired)} prompts asked in turn of both: tier "
                    f"{tier_s:.1f} (median {statistics.median(timed[k] for k in paired):.1f}), "
                    f"cheap model {cheap_s:.1f} "
                    f"(median {statistics.median(cheap_seconds[k] for k in paired):.1f}); "
                    f"{multiple:.1f} times, and {paired_median:.1f} times as the median of the "
                    "paired ratios."
                )
            elif timed:
                out.append(
                    f"- Seconds per call on {len(timed)} prompts asked in turn: "
                    f"{statistics.fmean(timed.values()):.1f} "
                    f"(median {statistics.median(timed.values()):.1f}); the cheap model is "
                    "not timed yet."
                )
            first = [r for r in rows.values() if r["sequential"] and r["real"] and not r["timed"]]
            if first:
                out.append(
                    "- First call of the tier in a process (with the model load): "
                    + ", ".join(f"{float(r['seconds']):.0f} s" for r in first)
                    + "."
                )
            out.append("")
            if multiple is not None and len(rows) == len(suite.selected):
                out += [
                    f"Projection on the training steps (a step, not a question; a tier call "
                    f"counted as {multiple:.1f} cheap calls, by seconds):",
                    "",
                    "| cheap samples | rule | share sent to the tier | step error | standard error "
                    "| cost in cheap calls per step | the same share sent at random |",
                    "|---|---|---|---|---|---|---|",
                ]
                for k in batch_sizes(suite.k):
                    for rule, sent, err, err_se, cost, at_random in projection(
                        suite, tier_wrong, k, multiple
                    ):
                        out.append(
                            f"| {k} | {rule} | {sent:.1%} | {err:.1%} | {err_se:.1%} | "
                            f"{cost:.2f} | {'-' if at_random is None else f'{at_random:.1%}'} |"
                        )
                out.append("")
        # confident errors that no tier fixes, for reading
        answered = {
            tier.name: {r["key"]: r for r in records.of(tier.name, suite.label)} for tier in tiers
        }
        for step in suite.selected:
            if step.group != "wrong_agree":
                continue
            replies = [answered[tier.name].get(step.key) for tier in tiers]
            if all(r is None for r in replies) or any(
                r is not None and r["correct"] for r in replies
            ):
                continue
            _, rec = record_of(suite, step)
            inst = suite.task.get_instance(step.instance_id)
            unfixed += [
                f"## {suite.label}: {step.key} (step {step.step})",
                "",
                f"- local truth: {suite.task.local_truth(inst, rec.step, rec.context)!r}",
                f"- cheap model: {step.cheap_answer!r}",
                *(
                    f"- tier {tier.name}: {r['answer']!r}"
                    for tier, r in zip(tiers, replies, strict=True)
                    if r is not None
                ),
                "",
                "```",
                str(rebuild_messages(suite, step)[-1].content),
                "```",
                "",
            ]
    if out_dir is not None and unfixed:
        path = out_dir / "unfixed_confident_errors.md"
        path.write_text(
            "\n".join(["# Confident errors that no tier fixes (for reading)", "", *unfixed]) + "\n",
            encoding="utf-8",
        )
        out += [
            f"Confident errors that no tier that answered them fixes, with their prompts: "
            f"`{path}`.",
            "",
        ]
    return out


# --- the command line -----------------------------------------------------------------------------


def listing(suites: Sequence[Suite], tiers: Sequence[Tier], timing_calls: int) -> list[str]:
    """What a run would do: groups, steps taken, calls."""
    out = ["### Tier pilot: the steps and the calls (no model call)", ""]
    calls = 0
    for suite in suites:
        sizes, taken = suite.sizes(), suite.taken()
        cheap_wrong = sum(s.wrong[suite.k] for s in suite.steps)
        digest = hashlib.sha256("\n".join(s.key for s in suite.selected).encode()).hexdigest()
        out += [
            f"**{suite.label}** (`{suite.cfg.run_id}`): {len(suite.trajectories)} training "
            f"questions, {len(suite.steps)} labelled on-track steps; the cheap model "
            f"(`{cheap_tier(suite).tag}`) is wrong on {cheap_wrong} with {suite.k} samples.",
            "",
            "| group | training steps | taken | weight |",
            "|---|---|---|---|",
            *(
                f"| {GROUP_TEXT[g]} | {sizes[g]} | {taken[g]} | {suite.weights[g]:.3f} |"
                for g in GROUPS
            ),
            f"| all | {len(suite.steps)} | {len(suite.selected)} | |",
            "",
            f"Steps taken, in call order: sha256 `{digest[:16]}`; first "
            + ", ".join(f"`{s.key}`" for s in suite.selected[:3])
            + ".",
            "",
        ]
        timing = min(timing_calls, len(suite.selected))
        calls += len(suite.selected) * len(tiers) + timing
        out += [
            f"Calls: {len(suite.selected)} for each of {len(tiers)} tiers, and {timing} of the "
            "cheap model for timing.",
            "",
        ]
    out += [f"Calls of a run: {calls}.", ""]
    return out


def load(config: Mapping[str, Any], workers: int) -> list[Suite]:
    """The suites of the pilot with their steps taken (the fit replayed, no model call)."""
    suites = []
    for entry in config["suites"]:
        cfg = ea._base_config(Path(entry["dir"]))
        suite = build_suite(entry["label"], cfg, ea.train_trajectories(cfg, workers))
        select(suite, config["groups"], int(config["seed"]))
        suites.append(suite)
    return suites


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/tier_pilot.yaml"))
    parser.add_argument("--run", action="store_true", help="make the calls")
    parser.add_argument("--call-limit", type=int, default=None, help="lifetime call counter limit")
    parser.add_argument("--report", action="store_true", help="print the tables from the records")
    parser.add_argument("--replay-workers", type=int, default=1, help="for the fit replay")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tiers = [
        Tier(t["name"], t["backend"], float(t["temperature"]), dict(t.get("model_kwargs") or {}))
        for t in config["tiers"]
    ]
    gate = Gate(**(config.get("gate") or {}))
    timing_calls = int(config.get("cheap_timing_calls", 0))
    timing_index = int(config.get("cheap_timing_sample_index", 1000))
    out_dir = Path(config.get("out", "results/tier_pilot"))
    workers = int(config.get("workers", 4))
    cache_path = get_settings().cache_path
    cache = ReadOnlyCache(cache_path) if Path(cache_path).exists() else None
    before = cache.counter() if cache else 0

    suites = load(config, args.replay_workers)
    checked = 0
    for suite in suites:
        if suite.cfg.llm.backend == "mock" or cache is None:
            continue  # the mock has no cache: nothing to compare with
        checked += prompt_check(suite, cache.known)

    if args.report:
        print("\n".join(report(suites, tiers, Records(out_dir / "records.jsonl"), cache, out_dir)))
        return 0

    lines = listing(suites, tiers, timing_calls)
    lines += [
        f"Rebuilt prompts found in the cache for the cheap model: {checked} of "
        f"{sum(len(s.selected) for s in suites if s.cfg.llm.backend != 'mock')}.",
        f"Call counter before and after this listing: {before} and "
        f"{cache.counter() if cache else 0}.",
    ]
    print("\n".join(lines))
    if not args.run:
        return 0

    if args.call_limit is None:
        raise SystemExit("--run needs --call-limit, the limit of the lifetime call counter")
    repo = Path(__file__).resolve().parents[1]
    commit, dirty = git_state(repo)
    if dirty:
        raise SystemExit("--run needs a checkout without modified tracked files")
    records = Records(out_dir / "records.jsonl")
    meta = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "commit": commit,
        "config": config,
        "call_limit": args.call_limit,
        "counter_before": before,
        "digests": {
            b: model_digest(b)
            for b in sorted({t.backend for t in tiers} | {s.cfg.llm.backend for s in suites})
        },
        "stopped": None,
    }

    def log(line: str) -> None:
        print(f"{time.strftime('%H:%M:%S')} {line}", file=sys.stderr, flush=True)

    code = 0
    try:
        for tier in tiers:
            log(f"tier {tier.name}: {tier.tag}")
            run_tier(
                tier, suites, records, make_model(tier, args.call_limit), gate, workers, log=log
            )
        for suite in suites:  # the cheap model, timed on the first prompts of each suite
            cheap = cheap_tier(suite, timing_index)
            timing = Gate(
                timing_calls, gate.max_seconds, gate.max_cut_share, gate.min_replies_for_cut
            )
            run_tier(
                cheap,
                [suite],
                records,
                make_model(cheap, args.call_limit),
                timing,
                workers,
                only_sequential=True,
                log=log,
            )
    except Stop as stop:
        meta["stopped"] = str(stop)
        code = 2
    except Exception as error:  # the model did not load, the call limit, the server
        meta["stopped"] = f"{type(error).__name__}: {error}"
        code = 2
    after = ReadOnlyCache(cache_path).counter()
    meta.update(ended=time.strftime("%Y-%m-%d %H:%M:%S"), counter_after=after)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "runs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        f"\nRun at {commit[:7]}: counter {before} to {after} ({after - before} new calls); "
        + (f"STOPPED: {meta['stopped']}" if meta["stopped"] else "finished")
        + "."
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
