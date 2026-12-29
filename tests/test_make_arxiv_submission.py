"""The arXiv packaging script: paths are flattened and only what the paper loads travels."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    """The script, loaded by path: it is a script, not part of the package."""
    spec = importlib.util.spec_from_file_location(
        "make_arxiv_submission", ROOT / "scripts" / "make_arxiv_submission.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flatten_removes_every_parent_reference(mod: ModuleType) -> None:
    """arXiv unpacks into one directory, so nothing may reach outside it."""
    src = (
        r"\graphicspath{{../figures/}}"
        "\n"
        r"\input{../figures/framework/table_operating.tex}"
        "\n"
        r"\bibliography{../report/references,references_extra}"
        "\n"
    )
    out = mod._flatten(src)
    assert "../" not in out
    assert r"\graphicspath{{figures/}}" in out
    assert r"\input{figures/framework/table_operating.tex}" in out
    assert r"\bibliography{references_extra}" in out


def test_loaded_finds_graphics_and_inputs(mod: ModuleType) -> None:
    """Only the files the paper actually loads are copied, so the tarball stays small."""
    src = (
        r"\includegraphics[width=\linewidth]{framework/fig_richer.pdf}"
        "\n"
        r"\includegraphics{fig_results.pdf}"
        "\n"
        r"\input{../figures/framework/table_operating.tex}"
        "\n"
    )
    graphics, inputs = mod._loaded(src)
    assert graphics == {"framework/fig_richer.pdf", "fig_results.pdf"}
    assert inputs == {"../figures/framework/table_operating.tex"}


def test_the_real_paper_loads_only_files_that_exist(mod: ModuleType) -> None:
    """A guard against a table or figure being renamed without the paper following."""
    paper = ROOT / mod.PAPER
    if not paper.exists():  # pragma: no cover - the worktree may not hold the paper
        pytest.skip("the paper is not in this checkout")
    graphics, inputs = mod._loaded(paper.read_text(encoding="utf-8"))
    for name in graphics:
        assert (ROOT / mod.FIGURES / name).exists(), name
    for name in inputs:
        assert (paper.parent / name).resolve().exists(), name
