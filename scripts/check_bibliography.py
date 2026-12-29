"""Check the paper's bibliography against arXiv: does each entry exist, and does it match?

Usage::

    python scripts/check_bibliography.py docs/preprint/ucagent_paper.tex \\
        --out results/paper/bibliography.json

For every key the paper cites, the entry is read from the ``.bib`` files and, where it carries
an arXiv identifier, looked up on the arXiv API. The script reports, per entry: whether the
identifier resolves at all, whether the stored title matches the one arXiv returns, whether the
first author matches, and what year arXiv gives against the year the entry claims.

Why this exists: a bibliography assembled with the help of a language model can contain an
identifier that belongs to a different paper, or to no paper. That is the one error a reader
cannot check cheaply and an author must. Entries without an arXiv identifier are listed as
unchecked rather than passed; they need a person.

The script makes one network request to ``export.arxiv.org`` with a generic client name, and
sends nothing but the identifiers. It makes no model call. Its JSON output records the answer,
so the check stands even where the network does not.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

#: The entries that carry no arXiv identifier, checked by hand against the source named here
#: on 2026-12-02. Each was confirmed to exist with the stated title, first author, venue and
#: year; the script repeats that verdict, so one file records the whole bibliography's standing.
BY_HAND = {
    "chow1970optimum": "IEEE Trans. Inf. Theory 16(1) 1970, DOI 10.1109/TIT.1970.1054406",
    "howard1966information": (
        "IEEE Trans. Syst. Sci. Cybern. 2(1) 1966, DOI 10.1109/TSSC.1966.300074"
    ),
    "zadrozny2002transforming": "KDD 2002, DOI 10.1145/775047.775151",
    "elyaniv2010foundations": "JMLR 11 (2010) 1605-1641",
    "geifman2017selective": "NeurIPS 2017 (published as NIPS 2017), papers.nips.cc",
    "madras2018predict": "NeurIPS 2018, proceedings.neurips.cc",
    "mozannar2020consistent": "ICML 2020, PMLR 119:7076-7087",
    "kamath2020selective": "ACL 2020, DOI 10.18653/v1/2020.acl-main.503",
    "yao2023react": "ICLR 2023, iclr.cc/virtual/2023/poster/11003",
    "dziri2023faith": "NeurIPS 2023, proceedings.neurips.cc",
    "trivedi2022musique": "TACL 10 (2022) 539-554, DOI 10.1162/tacl_a_00475",
    "ren2023knowno": "CoRL 2023, PMLR 229:661-682",
    "farquhar2024semantic": "Nature 630(8017) 2024, DOI 10.1038/s41586-024-07421-0",
    "han2024uala": "Findings of ACL 2024, DOI 10.18653/v1/2024.findings-acl.398",
    "xie2022ask": "NeurIPS 2022, papers.nips.cc",
    "angelopoulos2024crc": "ICLR 2024, proceedings.iclr.cc",
    "langgraph": "software; github.com/langchain-ai/langgraph, the year is the version used",
    "wu2023autogen": (
        "COLM 2024, title and authors checked on the OpenReview record 2026-12-11; "
        "the arXiv preprint 2308.08155 has the singular title"
    ),
    "zhao2024saup": (
        "ACL 2025, DOI 10.18653/v1/2025.acl-long.302; checked on aclanthology.org 2026-12-11"
    ),
}

API = "http://export.arxiv.org/api/query"
CLIENT = "ucagent-bibliography-check/1.0"
BATCH = 25
ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})")


def cited_keys(tex: Path) -> set[str]:
    """Every key the document cites."""
    text = tex.read_text(encoding="utf-8")
    keys: set[str] = set()
    for match in re.finditer(r"\\cite[tp]?\{([^}]*)\}", text):
        keys.update(k.strip() for k in match.group(1).split(","))
    return {k for k in keys if k}


def bib_entries(paths: Sequence[Path]) -> dict[str, dict[str, str]]:
    """Every entry of the given ``.bib`` files, as a flat mapping of field to value."""
    out: dict[str, dict[str, str]] = {}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"@(\w+)\s*\{\s*([^,]+),(.*?)\n\}", text, re.S):
            body = match.group(3)
            fields: dict[str, str] = {"__type__": match.group(1), "__file__": str(path)}
            # the last field of an entry has no newline after it: the entry pattern took it
            for field in re.finditer(r"(\w+)\s*=\s*[{\"](.*?)[}\"],?\s*(?:\n|$)", body, re.S):
                fields[field.group(1).lower()] = re.sub(r"\s+", " ", field.group(2)).strip()
            fields["__raw__"] = re.sub(r"\s+", " ", body)
            out[match.group(2).strip()] = fields
    return out


def normalise(title: str) -> str:
    """A title reduced to its words, for comparison across brace and case conventions.

    BibTeX protects capitals with braces, so ``{O}n the Depth of {LLM} Cascades`` and ``On the
    Depth of LLM Cascades`` are the same title; the braces come out before anything else.
    """
    plain = title.replace("{", "").replace("}", "").replace("\\", "")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", plain.lower()).split())


def surname(author_field: str) -> str:
    """The first author's surname as the entry writes it.

    A surname of several words (``Abbasi Yadkori``) is kept whole; ``same_person`` compares
    two spellings of one name rather than requiring them to be identical.
    """
    first = author_field.split(" and ")[0]
    first = re.sub(r"[{}\\'\"^`~]", "", first)
    if "," in first:
        return first.split(",")[0].strip().lower()
    parts = first.split()
    return parts[-1].strip().lower() if parts else ""


def same_person(bib: str, arxiv: str) -> bool:
    """True when two spellings of a first author's surname name the same person.

    arXiv gives a full name, from which the last word is taken; a ``.bib`` entry may give a
    surname of several words. Either containing the other is enough.
    """
    if not bib or not arxiv:
        return False
    return bib == arxiv or bib.endswith(arxiv) or arxiv.endswith(bib)


def fetch(ids: Sequence[str], pause: float = 3.0) -> dict[str, dict[str, Any]]:
    """Look identifiers up on the arXiv API, in batches, and return what it says."""
    found: dict[str, dict[str, Any]] = {}
    for start in range(0, len(ids), BATCH):
        chunk = list(ids[start : start + BATCH])
        query = urllib.parse.urlencode({"id_list": ",".join(chunk), "max_results": len(chunk)})
        request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": CLIENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                body = reply.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as exc:  # pragma: no cover - network
            for ident in chunk:
                found[ident] = {"error": str(exc)}
            continue
        for entry in re.findall(r"<entry>(.*?)</entry>", body, re.S):
            ident = re.search(r"<id>https?://arxiv\.org/abs/([^<v]+)", entry)
            title = re.search(r"<title>(.*?)</title>", entry, re.S)
            published = re.search(r"<published>(\d{4})", entry)
            authors = re.findall(r"<name>(.*?)</name>", entry)
            if ident is None:
                continue
            found[ident.group(1)] = {
                "title": re.sub(r"\s+", " ", title.group(1)).strip() if title else "",
                "year": published.group(1) if published else "",
                "authors": authors,
            }
        if start + BATCH < len(ids):
            time.sleep(pause)
    return found


def review(tex: Path, bibs: Sequence[Path]) -> dict[str, Any]:
    """One row per cited key, with the verdict of the lookup."""
    keys = sorted(cited_keys(tex))
    entries = bib_entries(bibs)
    missing = [k for k in keys if k not in entries]
    with_id = {}
    for key in keys:
        if key in entries:
            match = ARXIV_ID.search(entries[key].get("__raw__", ""))
            if match:
                with_id[key] = match.group(1)
    answers = fetch(sorted(set(with_id.values())))
    rows = []
    for key in keys:
        if key not in entries:
            continue
        entry = entries[key]
        row: dict[str, Any] = {
            "key": key,
            "arxiv": with_id.get(key, ""),
            "bib_title": entry.get("title", ""),
            "bib_year": entry.get("year", ""),
            "bib_first_author": surname(entry.get("author", "")),
        }
        if key not in with_id:
            checked = BY_HAND.get(key)
            row["verdict"] = "checked by hand" if checked else "no identifier and no check"
            if checked:
                row["source"] = checked
            rows.append(row)
            continue
        answer = answers.get(with_id[key])
        if answer is None or "error" in (answer or {}):
            row["verdict"] = "identifier did not resolve"
            row["detail"] = (answer or {}).get("error", "no entry returned")
            rows.append(row)
            continue
        row["arxiv_title"] = answer["title"]
        row["arxiv_year"] = answer["year"]
        row["arxiv_first_author"] = surname(answer["authors"][0]) if answer["authors"] else ""
        title_ok = normalise(answer["title"]) == normalise(entry.get("title", ""))
        author_ok = same_person(row["bib_first_author"], row["arxiv_first_author"])
        row["title_matches"] = title_ok
        row["first_author_matches"] = author_ok
        # arXiv gives the year of first posting; an entry may give the year of the venue
        row["year_differs"] = bool(row["bib_year"]) and row["bib_year"] != row["arxiv_year"]
        row["verdict"] = "ok" if title_ok and author_ok else "mismatch"
        rows.append(row)
    years = [r["key"] for r in rows if r.get("year_differs")]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    return {
        "cited": len(keys),
        "not_in_bib": missing,
        "counts": counts,
        "year_differs_from_arxiv": years,
        "entries": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("tex", type=Path)
    parser.add_argument("--bib", type=Path, nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=Path("results/paper/bibliography.json"))
    args = parser.parse_args(argv)
    # The bibliographies belong to the paper, not to the working directory: resolving them
    # against the latter reads another checkout's copies when the two have drifted apart.
    bib = args.bib
    if bib is None:
        root = args.tex.resolve().parents[2]
        bib = [root / "docs/report/references.bib", root / "docs/preprint/references_extra.bib"]
    report = review(args.tex, bib)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "entries"}, indent=1))
    for row in report["entries"]:
        if row["verdict"] not in ("ok",):
            print(f"  {row['verdict']:34} {row['key']:26} {row.get('arxiv', '')}")
    bad = sum(
        1
        for r in report["entries"]
        if r["verdict"] in ("mismatch", "identifier did not resolve", "no identifier and no check")
    )
    return 1 if bad or report["not_in_bib"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
