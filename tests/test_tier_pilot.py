"""scripts/tier_pilot.py: the groups of steps, the weights, the prompt check, the stop rules,
the resume and the dry listing, on the MuSiQue fixture with the mock model (no real call)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from ucagent.core.llm.backend import get_chat_model
from ucagent.experiments.config import ExperimentConfig
from ucagent.experiments.runner import build_llm

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BASE = {
    "run_id": "tier_pilot_test",
    "split": "train",
    "task": {
        "name": "musique",
        "data_dir": str(FIXTURES),
        "train_file": "musique_mini.jsonl",
        "dev_file": "musique_mini.jsonl",
        "n_steps": 2,
        "n_instances": {"train": 3, "calib": 1, "test": 1},
        "n_distractors": 2,
        "local_match": "contains",
        "final_match": "contains",
    },
    # a difficulty at which the mock commits right and wrong answers on the three questions:
    # five labelled steps, one wrong with agreeing samples, two wrong with disagreeing ones
    # and two right
    "llm": {"backend": "mock", "K": 3, "K_prime": 6, "difficulty_beta": [1.5, 2.5]},
    "uq": {"estimator": "confidence_agreement", "equivalence": "normalized_contains"},
    "control": {"policy": "none"},
}


@pytest.fixture
def mod(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # the script imports estimator_arms, which forbids model calls through the environment;
    # registering the variable here lets pytest restore it after the test
    monkeypatch.setenv("UCAGENT_MAX_LLM_CALLS", "1")
    path = Path(__file__).resolve().parents[1] / "scripts" / "tier_pilot.py"
    spec = importlib.util.spec_from_file_location("tier_pilot", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def suite(mod: ModuleType) -> Any:
    cfg = ExperimentConfig.model_validate(BASE)
    built = mod.build_suite("mini", cfg, mod.ea.train_trajectories(cfg, 1))
    mod.select(built, {g: "all" for g in mod.GROUPS}, seed=0)
    return built


class Scripted(BaseChatModel):
    """A stand-in for a tier: replies from a table by the prompt's last message, else a default."""

    replies: dict[str, str] = {}
    default: str = "Answer: nothing\nConfidence: 0.5"
    output_tokens: int = 7
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> ChatResult:
        text = str(messages[-1].content)
        self.calls.append(text)
        message = AIMessage(
            content=self.replies.get(text, self.default),
            usage_metadata={
                "input_tokens": 11,
                "output_tokens": self.output_tokens,
                "total_tokens": 11 + self.output_tokens,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def tier_model(mod: ModuleType, tmp_path: Path, inner: Scripted, cap: int = 64) -> tuple[Any, Any]:
    tier = mod.Tier("T", "test:tier", 0.0, {"num_predict": cap})
    llm = get_chat_model(
        tier.backend,
        tier.temperature,
        cache_path=tmp_path / "cache.sqlite",
        max_calls=1000,
        inner=inner,
        model_kwargs=tier.model_kwargs,
    )
    return tier, llm


def ticking(step: float = 1.0) -> Any:
    """A clock that advances by ``step`` at every reading: each call takes ``step`` seconds."""
    now = [0.0]

    def clock() -> float:
        now[0] += step
        return now[0]

    return clock


def gold_replies(mod: ModuleType, suite: Any) -> dict[str, str]:
    """For every step taken: the prompt's last message -> a reply with the local truth."""
    out = {}
    for step in suite.selected:
        _, rec = mod.record_of(suite, step)
        inst = suite.task.get_instance(step.instance_id)
        truth = suite.task.local_truth(inst, rec.step, rec.context)
        out[str(mod.rebuild_messages(suite, step)[-1].content)] = (
            f"Answer: {truth}\nConfidence: 0.9"
        )
    return out


def test_steps_are_grouped_by_what_the_cheap_model_did(mod: ModuleType, suite: Any) -> None:
    assert suite.k == 3 and mod.batch_sizes(suite.k) == [1, 3]
    assert suite.sizes() == {
        "wrong_agree": 1,
        "wrong_disagree": 2,
        "right_disagree": 0,
        "right_agree": 2,
    }
    for step in suite.steps:
        assert step.group in mod.GROUPS
        assert step.group.startswith("wrong") == step.wrong[suite.k]
        assert set(step.signal) == {1, 3} and all(0.0 <= u <= 1.0 for u in step.signal.values())
    # every labelled on-track step of the replayed fit is there, once
    assert len({s.key for s in suite.steps}) == len(suite.steps)
    assert {s.instance_id for s in suite.steps} <= set(suite.trajectories)


def test_a_rebuilt_prompt_is_the_one_the_run_used(mod: ModuleType, suite: Any) -> None:
    mock = build_llm(suite.cfg, suite.task)
    for step in suite.steps:
        t = suite.trajectories[step.instance_id]
        _, rec = mod.record_of(suite, step)
        messages = mod.rebuild_messages(suite, step)
        for j, recorded in enumerate(t.samples[rec.samples_key]):
            reply = mock.invoke(messages, sample_index=j).content
            assert suite.task.parse_answer(reply) == recorded  # the mock is seeded by the prompt


def test_selection_takes_all_wrong_steps_and_weights_the_right_ones(mod: ModuleType) -> None:
    sizes = {"wrong_agree": 5, "wrong_disagree": 7, "right_disagree": 30, "right_agree": 100}
    steps = [
        mod.Step("s", f"q{i:03d}/{g}", f"q{i:03d}", 1, g, "a", {1: 0.0}, {1: g.startswith("w")})
        for g, n in sizes.items()
        for i in range(n)
    ]
    wanted = {
        "wrong_agree": "all",
        "wrong_disagree": "all",
        "right_disagree": 10,
        "right_agree": 10,
    }
    one = mod.Suite("s", None, None, {}, list(steps))
    mod.select(one, wanted, seed=0)
    assert one.taken() == {
        "wrong_agree": 5,
        "wrong_disagree": 7,
        "right_disagree": 10,
        "right_agree": 10,
    }
    assert one.weights == {
        "wrong_agree": 1.0,
        "wrong_disagree": 1.0,
        "right_disagree": 3.0,
        "right_agree": 10.0,
    }
    again = mod.Suite("s", None, None, {}, list(reversed(steps)))
    mod.select(again, wanted, seed=0)
    assert [s.key for s in again.selected] == [s.key for s in one.selected]  # seeded, not ordered
    assert [s.key for s in one.selected] != sorted(s.key for s in one.selected)
    other = mod.Suite("s", None, None, {}, list(steps))
    mod.select(other, wanted, seed=1)
    assert {s.key for s in other.selected} != {s.key for s in one.selected}
    few = mod.Suite("s", None, None, {}, list(steps))
    mod.select(few, {**wanted, "right_disagree": 500}, seed=0)  # more than there are: all
    assert few.taken()["right_disagree"] == 30 and few.weights["right_disagree"] == 1.0


def test_weighted_totals_and_intervals(mod: ModuleType) -> None:
    total, se = mod.stratified_total(
        {"census": (4, [1.0, 1.0, 0.0, 0.0]), "sample": (100, [1.0, 0.0, 0.0, 0.0])}
    )
    assert total == pytest.approx(4 * 0.5 + 100 * 0.25)
    # only the sampled group adds variance: 100^2 * (1 - 4/100) * 0.25 / 4
    assert se == pytest.approx((10000 * 0.96 * 0.25 / 4) ** 0.5)
    assert mod.stratified_total({"empty": (10, [])}) == (0.0, 0.0)
    low, high = mod.wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    assert mod.wilson(0, 0) == (0.0, 1.0)
    assert mod.share(0, 0) == "0 of 0" and mod.share(1, 4).startswith("1 of 4 (25.0%")


def test_prompt_check_stops_on_a_prompt_the_cache_does_not_hold(
    mod: ModuleType, suite: Any
) -> None:
    assert mod.prompt_check(suite, lambda key: True) == len(suite.selected)
    with pytest.raises(SystemExit, match="not in the cache"):
        mod.prompt_check(suite, lambda key: False)


def test_a_run_records_every_call_times_them_and_resumes(
    mod: ModuleType, suite: Any, tmp_path: Path
) -> None:
    inner = Scripted(replies=gold_replies(mod, suite), calls=[])
    tier, llm = tier_model(mod, tmp_path, inner)
    gate = mod.Gate(sequential_calls=2, max_seconds=120.0)
    records = mod.Records(tmp_path / "out" / "records.jsonl")
    mod.run_tier(tier, [suite], records, llm, gate, workers=2, clock=ticking())
    rows = records.of("T", "mini")
    n = len(suite.selected)
    assert len(rows) == n == len(inner.calls)
    assert all(r["correct"] and r["answer_line"] and not r["cut"] for r in rows)  # the gold
    assert all(r["input_tokens"] == 11 and r["output_tokens"] == 7 for r in rows)
    in_turn = [r for r in rows if r["sequential"]]
    assert [r["key"] for r in in_turn] == [s.key for s in suite.selected[:2]]
    # the tier's first call is not timed (it includes the model load); the next one is
    assert [r["timed"] for r in in_turn] == [False, True] and in_turn[1]["seconds"] == 1.0
    assert not any(r["timed"] for r in rows if not r["sequential"])
    # a second run finds every call on record and asks nothing
    resumed = mod.Records(tmp_path / "out" / "records.jsonl")
    mod.run_tier(tier, [suite], resumed, llm, gate, workers=2, clock=ticking())
    assert len(resumed.of("T")) == n == len(inner.calls)
    # the report: every wrong step is fixed and no right step is broken
    lines = "\n".join(mod.report([suite], [tier], resumed, None, None))
    assert f"Fixed, of the cheap model's wrong steps: {mod.share(3, 3)}" in lines
    assert f"Broken, cheap model right, samples agree: {mod.share(0, 2)}" in lines
    assert "Step error weighted to all training steps: tier 0.0%" in lines


def test_the_report_weights_a_sampled_group_back_to_all_steps(
    mod: ModuleType, suite: Any, tmp_path: Path
) -> None:
    # one of the two right steps is taken (weight 2); the tier fixes every wrong step and
    # breaks the right one, so its error over the five training steps is 2 of 5
    mod.select(suite, {"wrong_agree": "all", "wrong_disagree": "all", "right_agree": 1}, seed=0)
    assert suite.taken()["right_agree"] == 1 and suite.weights["right_agree"] == 2.0
    replies = gold_replies(mod, suite)
    for step in suite.selected:
        if step.group.startswith("right"):
            replies[str(mod.rebuild_messages(suite, step)[-1].content)] = (
                "Answer: something else entirely\nConfidence: 0.2"
            )
    tier, llm = tier_model(mod, tmp_path, Scripted(replies=replies, calls=[]))
    records = mod.Records(tmp_path / "records.jsonl")
    mod.run_tier(tier, [suite], records, llm, mod.Gate(sequential_calls=1), workers=2)
    lines = "\n".join(mod.report([suite], [tier], records, None, None))
    assert f"Fixed, of the cheap model's wrong steps: {mod.share(3, 3)}" in lines
    assert f"Broken, cheap model right, samples agree: {mod.share(1, 1)}" in lines
    assert "Step error weighted to all training steps: tier 40.0%" in lines
    assert "cheap model 60.0%; two thirds of the cheap model's: 40.0%" in lines
    # the tier's low stated confidence sits on its one error
    assert "ranks its own errors with AUROC 1.000" in lines


def test_the_gate_stops_on_a_reply_without_an_answer_line(
    mod: ModuleType, suite: Any, tmp_path: Path
) -> None:
    inner = Scripted(default="I am not sure.", calls=[])
    tier, llm = tier_model(mod, tmp_path, inner)
    records = mod.Records(tmp_path / "records.jsonl")
    with pytest.raises(mod.Stop, match="no answer line"):
        mod.run_tier(tier, [suite], records, llm, mod.Gate(sequential_calls=2), workers=2)
    assert len(records.of("T")) == 1 == len(inner.calls)  # recorded, and nothing after it
    # the report shows the unfinished tier as unfinished and weights nothing
    lines = "\n".join(mod.report([suite], [tier], records, None, None))
    assert "1 of 5 steps answered" in lines and "has not answered every step taken" in lines
    assert "Step error weighted" not in lines and "Projection" not in lines


def test_the_gate_stops_on_a_slow_call_after_the_first(
    mod: ModuleType, suite: Any, tmp_path: Path
) -> None:
    tier, llm = tier_model(mod, tmp_path, Scripted(replies=gold_replies(mod, suite), calls=[]))
    records = mod.Records(tmp_path / "records.jsonl")
    gate = mod.Gate(sequential_calls=3, max_seconds=120.0)
    with pytest.raises(mod.Stop, match="took 500 s"):
        mod.run_tier(tier, [suite], records, llm, gate, workers=2, clock=ticking(500.0))
    assert len(records.of("T")) == 2  # the first call may be slow: it loads the model


def test_a_run_stops_when_too_many_replies_are_cut_at_the_cap(
    mod: ModuleType, suite: Any, tmp_path: Path
) -> None:
    inner = Scripted(replies=gold_replies(mod, suite), output_tokens=64, calls=[])
    tier, llm = tier_model(mod, tmp_path, inner, cap=64)
    records = mod.Records(tmp_path / "records.jsonl")
    gate = mod.Gate(sequential_calls=1, min_replies_for_cut=2)
    with pytest.raises(mod.Stop, match="cut at the output cap"):
        mod.run_tier(tier, [suite], records, llm, gate, workers=1)
    assert all(r["cut"] for r in records.of("T"))


def test_the_cheap_model_is_timed_on_the_first_prompts_and_the_projection_is_printed(
    mod: ModuleType, suite: Any, tmp_path: Path
) -> None:
    replies = gold_replies(mod, suite)
    tier, llm = tier_model(mod, tmp_path, Scripted(replies=replies, calls=[]))
    records = mod.Records(tmp_path / "records.jsonl")
    n = len(suite.selected)
    gate = mod.Gate(sequential_calls=n)  # every call in turn, so every call but the first is timed
    mod.run_tier(tier, [suite], records, llm, gate, workers=1, clock=ticking(4.0))
    cheap = mod.Tier(mod.CHEAP, "test:cheap", 0.7, {}, sample_index=1000)
    cheap_llm = get_chat_model(
        cheap.backend,
        cheap.temperature,
        cache_path=tmp_path / "cache.sqlite",
        max_calls=1000,
        inner=Scripted(replies=replies, calls=[]),
    )
    mod.run_tier(
        cheap,
        [suite],
        records,
        cheap_llm,
        gate,
        workers=1,
        clock=ticking(2.0),
        only_sequential=True,
    )
    assert len(records.of(mod.CHEAP)) == n
    lines = "\n".join(mod.report([suite], [tier], records, None, None))
    assert f"Seconds per call on {n - 1} prompts asked in turn of both: tier 4.0" in lines
    assert "2.0 times" in lines and "Projection on the training steps" in lines
    assert "| tier only | 100.0% | 0.0% |" in lines  # the scripted tier answers the gold


def test_the_dry_listing_makes_no_call_and_writes_nothing(
    mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    (suite_dir / "suite.yaml").write_text(yaml.safe_dump({"base": BASE}), encoding="utf-8")
    config = {
        "seed": 0,
        "suites": [{"label": "mini", "dir": str(suite_dir)}],
        "tiers": [
            {"name": "A", "backend": "test:a", "temperature": 0.0, "model_kwargs": {}},
            {"name": "B", "backend": "test:b", "temperature": 0.0, "model_kwargs": {}},
        ],
        "groups": {g: "all" for g in mod.GROUPS},
        "cheap_timing_calls": 2,
        "out": str(tmp_path / "out"),
    }
    path = tmp_path / "pilot.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("UCAGENT_CACHE_PATH", str(tmp_path / "no_cache.sqlite"))

    def no_model(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the dry listing built a model")

    monkeypatch.setattr(mod, "make_model", no_model)
    assert mod.main(["--config", str(path)]) == 0
    text = capsys.readouterr().out
    cfg = ExperimentConfig.model_validate(BASE)
    n = len(mod.build_suite("mini", cfg, mod.ea.train_trajectories(cfg, 1)).steps)
    assert f"Calls of a run: {2 * n + 2}." in text
    assert not (tmp_path / "out").exists() and not (tmp_path / "no_cache.sqlite").exists()
    with pytest.raises(SystemExit, match="--call-limit"):
        mod.main(["--config", str(path), "--run"])
