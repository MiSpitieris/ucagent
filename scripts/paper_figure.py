"""Figure 3: cost and observed error with a richer set of interventions (no model call).

Usage::

    python scripts/paper_figure.py --out docs/figures/framework

Two panels, each read from the numbers the experiment's own ``--paper`` stage wrote:

- **(a) FinQA with a larger model available.** The expert-only gate, the controller and the
  hand-built band cascade at the nominal 0.1 target, with the controller and the cascade shown
  at each of the three prices of one answer of the larger model. Source
  ``results/tier_cascade/paper.json`` (``scripts/tier_cascade.py --paper``).
- **(b) An expert who overlooks a wrong answer with probability 0.2.** The one-check gate, the
  controller allowed a second check, and the cheapest hand-built rule, at the nominal 0.1
  target on each benchmark, pooled over the drawn experts for which all three had a
  selection (all five, except four on MuSiQue). The hand-built rule is chosen per expert on
  calibration cost, as ``Reader.best_simple`` does. Source the cells of
  ``results/reviewer_study/readout.json`` (``scripts/reviewer_study.py``).

Both axes are the two quantities a reader has to see together: the cost per question and the
error actually observed on the held-out split. Neither panel hides a policy that failed to be
selected; those are stated in the panel instead of being dropped.

A sidecar ``<name>.json`` records every plotted value, so the figure can be checked against the
records without reading the PDF.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ucagent.experiments.figures import STYLE, _save

#: Categorical slots 1 to 3. Slots 1 and 2 are the project's existing validated pair; slot 3 is
#: new and the three were validated together on a white surface (lightness band, chroma floor,
#: colour-vision separation worst adjacent pair dE 23.7, normal-vision floor 27.9, contrast).
#: Every series also carries its own marker, so identity never rests on hue alone.
SERIES: dict[str, dict[str, Any]] = {
    "gate": {"color": "#2a78d6", "marker": "s", "label": "calibrated gate"},
    "controller": {"color": "#eb6834", "marker": "o", "label": "value-of-intervention controller"},
    "simple": {"color": "#8a63d2", "marker": "^", "label": "best hand-built rule"},
}
TEXT_PRIMARY, TEXT_MUTED, RULE = "#0b0b0b", "#52514e", "#b9b8b1"
#: The figure is drawn at 8 inches and printed at the text width of about 6.4 inches, a
#: scale of 0.8, so these sizes print at roughly 7.2 pt for annotations, 7.6 pt for ticks
#: and the legend, and 8.4 pt for panel titles.
FIGSIZE = (8.0, 3.8)
FONT_ANNOT, FONT_TICK, FONT_TITLE, FONT_LEGEND = 9.0, 9.5, 10.5, 9.5
TARGET = 0.1
LABELS = {
    "musique": "MuSiQue",
    "twowiki": "2Wiki 1",
    "twowiki2": "2Wiki 2",
    "finqa": "FinQA",
}


def tier_points(results: Path, alpha: float = TARGET) -> dict[str, Any]:
    """Panel (a): the gate once, and the controller and cascade at each price."""
    data = json.loads((results / "tier_cascade" / "paper.json").read_text(encoding="utf-8"))
    rows = [e for e in data["held_out"] if abs(float(e["alpha"]) - alpha) < 1e-9]
    rows.sort(key=lambda e: float(e["price"]))
    out: dict[str, Any] = {"alpha": alpha, "controller": [], "simple": []}
    out["gate"] = [
        {
            "price": None,
            "cost": float(rows[0]["gate"]["cost"]),
            "error": 100 * float(rows[0]["gate"]["error"]),
        }
    ]
    for e in rows:
        for key, arm in (("controller", "controller"), ("simple", "band2")):
            out[key].append(
                {
                    "price": float(e["price"]),
                    "cost": float(e[arm]["cost"]),
                    "error": 100 * float(e[arm]["error"]),
                }
            )
    return out


#: The drawn experts at a miss probability of 0.2, and the arms of panel (b), as named in
#: ``scripts/reviewer_study.py``.
DRAWS = ("m20", "m20s1", "m20s2", "m20s3", "m20s4")
GATE_ARM, CONTROLLER_ARM = "per_step_eps", "marginal_review"
SIMPLE_ARMS = ("per_step_eps", "review_band1", "review_band2", "review_band4")


def reviewer_points(results: Path) -> dict[str, Any]:
    """Panel (b): the three arms per benchmark, pooled over the draws where all three selected.

    Averaging each arm over a different set of draws would compare averages of different
    experts, so every mark of a benchmark averages the same draws.
    """
    data = json.loads((results / "reviewer_study" / "readout.json").read_text(encoding="utf-8"))
    cells = {
        (c["bench"], c["variant"], c["policy"]): c
        for c in data["cells"]
        if abs(float(c["alpha"]) - TARGET) < 1e-12 and c["variant"] in DRAWS
    }

    def selected(bench: str, draw: str, arm: str) -> dict[str, Any] | None:
        c = cells.get((bench, draw, arm))
        return c if c and c.get("feasible") and "test_cost" in c else None

    out: dict[str, Any] = {}
    for key, b in data["benchmarks"].items():
        rows = []
        for draw in DRAWS:
            rules = [r for r in (selected(key, draw, a) for a in SIMPLE_ARMS) if r]
            gate, ctrl = selected(key, draw, GATE_ARM), selected(key, draw, CONTROLLER_ARM)
            if gate and ctrl and rules:
                rows.append((gate, ctrl, min(rules, key=lambda r: r["calib_cost"])))
        n = len(rows)

        def mean(i: int, rows: list[tuple[Any, ...]] = rows, n: int = n) -> dict[str, float]:
            return {
                "cost": sum(float(r[i]["test_cost"]) for r in rows) / n,
                "error": 100 * sum(float(r[i]["test_error"]) for r in rows) / n,
            }

        out[key] = {
            "label": LABELS.get(key, b.get("label", key)),
            "gate": mean(0),
            "controller": mean(1),
            "simple": mean(2),
            "draws": n,
        }
    return out


def _target_line(ax: Any, text_at: float) -> None:
    ax.axhline(100 * TARGET, color=RULE, linestyle=":", linewidth=0.9, zorder=1)
    ax.annotate(
        "nominal target",
        xy=(text_at, 100 * TARGET),
        xytext=(0, 3),
        textcoords="offset points",
        fontsize=FONT_ANNOT,
        color=TEXT_MUTED,
        ha="right",
    )


def _mark(ax: Any, x: float, y: float, style: dict[str, Any], size: float = 8.5) -> None:
    ax.plot(
        x,
        y,
        linestyle="none",
        marker=style["marker"],
        markersize=size,
        color=style["color"],
        markeredgecolor="white",
        markeredgewidth=1.1,
        zorder=4,
    )


def panel_a(ax: Any, points: dict[str, Any]) -> None:
    """FinQA with a larger model available, at three prices for one of its answers."""
    costs = [p["cost"] for key in ("controller", "simple", "gate") for p in points[key]]
    near = 0.08 * (max(costs) - min(costs))
    for key in ("controller", "simple"):
        marks = sorted(points[key], key=lambda q: q["cost"])
        for i, p in enumerate(marks):
            _mark(ax, p["cost"], p["error"], SERIES[key])
            # two marks of a series closer than a label's width get their labels pushed apart,
            # the cheaper one to the left and the dearer one to the right
            left = i + 1 < len(marks) and marks[i + 1]["cost"] - p["cost"] < near
            right = i > 0 and p["cost"] - marks[i - 1]["cost"] < near
            dx, ha = (-2, "right") if left else (2, "left") if right else (0, "center")
            ax.annotate(
                f"{p['price']:g}",
                xy=(p["cost"], p["error"]),
                xytext=(dx, 8 if key == "controller" else -14),
                textcoords="offset points",
                fontsize=FONT_ANNOT,
                color=TEXT_MUTED,
                ha=ha,
            )
    # headroom, so that the label above the highest mark stays clear of the panel title
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.08 * (high - low))
    g = points["gate"][0]
    _mark(ax, g["cost"], g["error"], SERIES["gate"], size=9.5)
    ax.annotate(
        "expert only",
        xy=(g["cost"], g["error"]),
        xytext=(0, 9),
        textcoords="offset points",
        fontsize=FONT_ANNOT,
        color=TEXT_MUTED,
        ha="center",
    )
    _target_line(ax, text_at=ax.get_xlim()[1])
    ax.annotate(
        "labels: price of one answer\nof the larger model",
        xy=(0.02, 0.04),
        xycoords="axes fraction",
        fontsize=FONT_ANNOT,
        color=TEXT_MUTED,
        va="bottom",
    )
    ax.set_title(
        "(a) FinQA, a larger model as second reviewer",
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=FONT_TITLE,
    )
    ax.set_xlabel("cost per question")
    ax.set_ylabel("observed test error (%)")


#: A group whose marks span more than this fraction of the drawn range of cost is named at
#: both ends: its connector then reaches across another group, and one label at the cheap end
#: would leave the far mark to be read as the nearer group's.
_BOTH_ENDS = 0.15


def panel_b(ax: Any, points: dict[str, Any]) -> None:
    """A fallible expert: the gate, the controller and the cheapest hand-built rule."""
    keys = ("musique", "twowiki", "twowiki2", "finqa")
    groups = {
        key: sorted(
            (
                points[key][name]
                for name in ("gate", "controller", "simple")
                if points[key][name] is not None
            ),
            key=lambda q: q["cost"],
        )
        for key in keys
    }
    costs = [q["cost"] for g in groups.values() for q in g]
    span = max(costs) - min(costs)
    for key in keys:
        b = points[key]
        # one connector through the benchmark's three marks, ordered by cost: a grouping
        # device, not a trajectory, so that a mark is never attributed to the wrong benchmark
        group = groups[key]
        ax.plot(
            [q["cost"] for q in group],
            [q["error"] for q in group],
            color=RULE,
            linewidth=0.9,
            zorder=2,
        )
        # the gate is drawn last: on 2Wiki split 2 it lies almost under the controller's mark,
        # and the square on top leaves both visible where the circle on top hid the square;
        # the rule's triangle stays above the circle, which it touches on FinQA
        for name in ("controller", "simple", "gate"):
            p = b[name]
            if p is not None:
                _mark(ax, p["cost"], p["error"], SERIES[name])
        # the label sits at the group's cheapest mark, so that a mark lying near another
        # benchmark's connector is still named by the nearest label
        ax.annotate(
            b["label"],
            xy=(group[0]["cost"], group[0]["error"]),
            xytext=(-7, 0),
            textcoords="offset points",
            fontsize=FONT_ANNOT,
            color=TEXT_PRIMARY,
            va="center",
            ha="right",
        )
        if group[-1]["cost"] - group[0]["cost"] > _BOTH_ENDS * span:
            ax.annotate(
                b["label"],
                xy=(group[-1]["cost"], group[-1]["error"]),
                xytext=(0, 6),
                textcoords="offset points",
                fontsize=FONT_ANNOT,
                color=TEXT_PRIMARY,
                va="bottom",
                ha="center",
            )
    left, right = ax.get_xlim()
    ax.set_xlim(left - 0.25 * (right - left), right + 0.06 * (right - left))
    _target_line(ax, text_at=ax.get_xlim()[1])
    ax.set_title(
        "(b) An expert who misses one wrong answer in five",
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=FONT_TITLE,
    )
    ax.set_xlabel("cost per question")
    ax.set_ylabel("observed test error (%)")


CAPTION = (
    "Cost and observed error with a richer set of interventions, at a nominal 0.1 target. Each "
    "mark is one policy "
    "at the setting selected on its calibration split, read on the held-out split. "
    "(a) FinQA with a larger model available; labels give the price of one of its answers, and "
    "the gate never consults it. The agreement cascade and consultation without expert "
    "fallback had no selection at this target and cannot be drawn. "
    "(b) An expert who overlooks a wrong answer with probability 0.2, pooled over five "
    "independently drawn experts; the grey connector groups the three marks of one benchmark "
    "and carries no meaning of its own, and a group whose marks lie far apart in cost is named "
    "at both ends. On MuSiQue the gate had no selection for one of the five experts, and all "
    "three of its marks average the other four."
)


def figure(results: Path, out_dir: Path, name: str = "fig_richer") -> dict[str, Any]:
    """Draw both panels and write the figure with a sidecar of every plotted value."""
    tier, reviewer = tier_points(results), reviewer_points(results)
    with plt.style.context(str(STYLE)):
        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
        panel_a(axes[0], tier)
        panel_b(axes[1], reviewer)
        for ax in axes:
            ax.tick_params(labelsize=FONT_TICK)
        handles = [
            plt.Line2D(
                [],
                [],
                linestyle="none",
                marker=s["marker"],
                markersize=8.5,
                color=s["color"],
                markeredgecolor="white",
                markeredgewidth=1.1,
                label=s["label"],
            )
            for s in SERIES.values()
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=FONT_LEGEND,
            bbox_to_anchor=(0.5, -0.02),
        )
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        written = _save(fig, out_dir, name, CAPTION)
    values = {"panel_a": tier, "panel_b": reviewer, "files": [str(p) for p in written]}
    (out_dir / f"{name}.json").write_text(json.dumps(values, indent=1), encoding="utf-8")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures/framework"))
    parser.add_argument("--name", default="fig_richer")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(figure(args.results, args.out, args.name), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
