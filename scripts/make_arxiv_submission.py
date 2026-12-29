"""Package the preprint as an arXiv submission, and test-compile it (no model call).

Usage::

    python scripts/make_arxiv_submission.py --out dist/arxiv

arXiv unpacks a submission into one directory and runs LaTeX there. Two things in
the development tree break under that:

- ``\\graphicspath{{../figures/}}`` and every ``\\input{../figures/framework/...}``
  reach outside the paper's own directory, so the figures and generated tables
  would not be found;
- arXiv does not run BibTeX when a ``.bbl`` is supplied, and will not find
  ``../report/references.bib`` if it does, so the ``.bbl`` has to travel with the
  source.

This script rewrites those paths to a flat ``figures/`` tree, copies only the
files the paper actually loads, ships the ``.bbl``, and then compiles the result
in a scratch directory with nothing else on the path. It fails if the compile
errors, if a file is missing, if a citation or reference is undefined, or if the
page count differs from the development build -- so a green run is evidence the
tarball stands on its own, not a claim that it does.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

#: The paper, relative to the repository root.
PAPER = Path("docs/preprint/ucagent_paper.tex")
#: Where the development tree keeps what the paper loads.
FIGURES = Path("docs/figures")


def _loaded(src: str) -> tuple[set[str], set[str]]:
    """The graphics and the `\\input` files the paper actually loads."""
    graphics = set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", src))
    inputs = {m for m in re.findall(r"\\input\{([^}]*)\}", src)}
    return graphics, inputs


def _flatten(src: str) -> str:
    """Point the paper at a flat ``figures/`` tree beside it."""
    src = src.replace("{../figures/}", "{figures/}")
    src = src.replace("{../figures/framework/", "{figures/framework/")
    # the bibliography line keeps only the file that travels with the submission
    src = re.sub(r"\\bibliography\{[^}]*\}", r"\\bibliography{references_extra}", src)
    return src


def assemble(root: Path, out: Path) -> Path:
    """Write the submission tree and return its directory."""
    paper = root / PAPER
    src = paper.read_text(encoding="utf-8")
    graphics, inputs = _loaded(src)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures" / "framework").mkdir(parents=True, exist_ok=True)
    (out / paper.name).write_text(_flatten(src), encoding="utf-8")

    bbl = paper.with_suffix(".bbl")
    if not bbl.exists():
        raise SystemExit(f"no {bbl}: build the paper first, so that arXiv need not run BibTeX")
    shutil.copy2(bbl, out / bbl.name)

    for name in sorted(graphics):
        # resolved through \graphicspath, so the name is relative to docs/figures
        source = root / FIGURES / name
        if not source.exists():
            raise SystemExit(f"the paper loads {name}, which is not in {FIGURES}")
        target = out / "figures" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in sorted(inputs):
        source = (paper.parent / name).resolve()
        if not source.exists():
            raise SystemExit(f"the paper inputs {name}, which does not exist")
        shutil.copy2(source, out / "figures" / "framework" / source.name)
    return out


def compile_isolated(submission: Path) -> tuple[int, list[str]]:
    """Compile a copy of the submission in a scratch directory; return pages and complaints."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "sub"
        shutil.copytree(submission, work)
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", PAPER.name],
                cwd=work,
                capture_output=True,
                check=False,
            )
        log = (work / PAPER.with_suffix(".log").name).read_text(encoding="utf-8", errors="replace")
        complaints = [
            line
            for line in log.splitlines()
            if re.match(r"^!", line)
            or "LaTeX Error" in line
            or "not found" in line
            or re.search(r"(Citation|Reference) .* undefined", line)
        ]
        pdf = work / PAPER.with_suffix(".pdf").name
        if not pdf.exists():
            return 0, complaints or ["no PDF was produced"]
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=False)
        pages = int(re.search(r"^Pages:\s+(\d+)", info.stdout, re.M).group(1))
        return pages, complaints


def expected_pages(root: Path) -> int:
    """The page count of the development build, which the submission must match."""
    pdf = root / PAPER.with_suffix(".pdf")
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=False)
    return int(re.search(r"^Pages:\s+(\d+)", info.stdout, re.M).group(1))


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=Path("dist/arxiv"))
    parser.add_argument("--tar", action="store_true", help="also write <out>.tar.gz")
    args = parser.parse_args(argv)

    out = args.out if args.out.is_absolute() else args.root / args.out
    if out.exists():
        shutil.rmtree(out)
    assemble(args.root, out)
    pages, complaints = compile_isolated(out)
    want = expected_pages(args.root)

    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    size = sum((out / f).stat().st_size for f in files)
    print(f"submission: {out}")
    print(f"  {len(files)} files, {size / 1024:.0f} KiB")
    for f in files:
        print(f"    {f}")
    print(f"  isolated compile: {pages} pages (development build: {want})")
    if complaints:
        print("  complaints:")
        for c in complaints[:20]:
            print(f"    {c}")
        return 1
    if pages != want:
        print(f"  MISMATCH: the submission builds {pages} pages, the development tree {want}")
        return 1
    print("  clean: no error, no missing file, no undefined citation or reference")

    if args.tar:
        archive = out.with_suffix(".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            for f in files:
                tar.add(out / f, arcname=f)
        print(f"  wrote {archive} ({archive.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
