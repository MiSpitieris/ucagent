"""The paper's two verification scripts, on their pure parts: no records and no network."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


numbers = _module("paper_numbers")
bib = _module("check_bibliography")


# --- what counts as the main text ------------------------------------------------------------

TEX = r"""\documentclass{article}
\usepackage[colorlinks=true,linkcolor=blue!50!black]{hyperref}
\begin{document}
\begin{abstract}
It cost 0.66 per question.
\end{abstract}
% a comment with 99 in it
\section{Results}
The gate left 17 wrong.
\begin{tikzpicture}
\node at (3.25,-2.0) {a drawing};
\end{tikzpicture}
\appendix
\section{Detail}
Another 4242 lives here.
\end{document}
"""


def test_the_body_is_what_a_reader_sees() -> None:
    body = numbers.body(TEX)
    assert "0.66" in body and "17" in body
    # the preamble's colour, the comment, the drawing's coordinates and the appendix stay out
    for absent in ("50", "99", "3.25", "4242"):
        assert absent not in body


def test_a_number_the_text_quotes_is_matched_and_an_extra_one_is_reported() -> None:
    data = {
        "claims": [
            {"key": "gate.cost", "shown": "0.66", "value": 0.655, "source": "s", "command": "c"},
            {"key": "gate.wrong", "shown": "17", "value": 17, "source": "s", "command": "c"},
            {"key": "unused", "shown": "1.53", "value": 1.535, "source": "s", "command": "c"},
        ],
        "from_other_scripts": {},
        "design_constants": {},
    }
    tex = ROOT / "tests" / "_paper_fixture.tex"
    tex.write_text(TEX, encoding="utf-8")
    try:
        report = numbers.check(tex, data)
    finally:
        tex.unlink()
    assert report["quoted_and_verified"] == 2
    assert report["computed_but_not_quoted"] == ["unused"]
    assert report["unaccounted"] == []


def test_a_number_nothing_explains_is_reported() -> None:
    tex = ROOT / "tests" / "_paper_fixture2.tex"
    tex.write_text(TEX.replace("left 17 wrong", "left 17 wrong of 713"), encoding="utf-8")
    data = {"claims": [], "from_other_scripts": {}, "design_constants": {}}
    try:
        report = numbers.check(tex, data)
    finally:
        tex.unlink()
    assert "713" in report["unaccounted"] and "17" in report["unaccounted"]


# --- comparing a bibliography entry with what arXiv says --------------------------------------


def test_brace_protection_does_not_make_two_titles_differ() -> None:
    assert bib.normalise(
        "Is Escalation Worth It? {O}n the Depth of {LLM} Cascades"
    ) == bib.normalise("Is Escalation Worth It? On the Depth of LLM Cascades")
    assert bib.normalise("A Study of Cascades") != bib.normalise("A Study of Gates")


def test_a_surname_of_several_words_still_names_the_same_person() -> None:
    assert bib.surname("{Abbasi Yadkori}, Yasin and Kuzborskij, Ilja") == "abbasi yadkori"
    assert bib.surname("Chow, C. K.") == "chow"
    assert bib.surname("Yasin Abbasi Yadkori") == "yadkori"
    assert bib.same_person("abbasi yadkori", "yadkori")
    assert bib.same_person("chow", "chow")
    assert not bib.same_person("chow", "howard")
    assert not bib.same_person("", "chow")


def test_reading_entries_and_the_keys_a_document_cites() -> None:
    path = ROOT / "tests" / "_fixture.bib"
    path.write_text(
        "@article{chow1970optimum,\n"
        "  author = {Chow, C. K.},\n"
        "  title = {On Optimum Recognition Error},\n"
        "  year = {1970},\n"
        "}\n"
        "@misc{some2026paper,\n"
        "  author = {Doe, Jane},\n"
        "  title = {A Paper},\n"
        "  eprint = {2601.01234},\n"
        "}\n",
        encoding="utf-8",
    )
    tex = ROOT / "tests" / "_fixture.tex"
    tex.write_text(r"Text \citep{chow1970optimum, some2026paper} and \citet{chow1970optimum}.")
    try:
        entries = bib.bib_entries([path])
        assert set(entries) == {"chow1970optimum", "some2026paper"}
        assert entries["chow1970optimum"]["year"] == "1970"
        assert bib.ARXIV_ID.search(entries["some2026paper"]["__raw__"]).group(1) == "2601.01234"
        assert bib.cited_keys(tex) == {"chow1970optimum", "some2026paper"}
    finally:
        path.unlink()
        tex.unlink()
