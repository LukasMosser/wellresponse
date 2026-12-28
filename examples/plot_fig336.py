"""Plot the measured costs and a startup-matched control from the scalar CSVs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

if __package__:
    from .fig336_compare import OUT, matrix, read
else:
    from fig336_compare import OUT, matrix, read

INK = "#142D40"
RED = "#AD3142"
BLUE = "#1265B0"
GOLD = "#BA6900"
TEAL = "#119F9E"
COLORS = [RED, BLUE, GOLD]
LABELS = ["Pressure", "Curvature", "Constraints"]
DOCS = Path(__file__).resolve().parents[1] / "docs"


def lines(ax, rows):
    costs = matrix(rows)
    x = np.arange(len(rows))
    ax.plot(x, np.log10(costs.sum(1)), color=INK, lw=3.7, label="Total", alpha=0.88)
    for y, c, name in zip(costs.T, COLORS, LABELS):
        ax.plot(
            x,
            np.log10(y),
            color=c,
            lw=1.85,
            label=name,
            marker="o" if len(rows) == 42 else None,
            ms=3,
        )
    ax.set(ylim=(-10.05, 3.65), yticks=range(-9, 4, 2), xlim=(0, x[-1]))
    ax.set_ylabel("Weighted cost  (log₁₀)")
    ax.grid(axis="y", color="#dfe7ed", lw=0.8)


def main():
    observed = read(OUT / "fig336_measured.csv")
    replay = [r for r in read(OUT / "fig336_replay.csv") if r["case"] == "ordered35h"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b9c9d2",
            "axes.axisbelow": True,
        }
    )
    fig, axs = plt.subplots(2, 2, figsize=(13.3, 8.4), gridspec_kw={"height_ratios": [1.28, 1]})
    fig.subplots_adjust(left=0.074, right=0.97, bottom=0.115, top=0.805, wspace=0.21, hspace=0.61)
    fig.text(
        0.05,
        0.943,
        "Three-well deconvolution   /   Objective contributions",
        weight="bold",
        size=21,
    )
    fig.text(
        0.05,
        0.901,
        "Both runs start near the same costs. The first update takes curvature in opposite directions.",
        size=12,
    )
    a, b, c, d = axs.ravel()
    lines(a, observed)
    lines(b, replay)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.976, 0.887),
        ncol=4,
        frameon=False,
        handlelength=2.5,
    )
    for ax, s in zip(
        [a, b, c, d],
        [
            "A    Figure 3.36   ·   digitized",
            "B    Replay   ·   35 h seed, ordered constraints",
            "C    Published shares   ·   measured separately",
            "D    Constraint costs   ·   replay only",
        ],
    ):
        ax.set_title(s, loc="left", size=12, pad=32 if ax in (c, d) else 11, weight="bold")
    a.annotate(
        "Minimum at 33",
        xy=(33, -5.89),
        xytext=(17, -8.05),
        color=GOLD,
        arrowprops={"arrowstyle": "->", "color": GOLD},
    )
    x = np.arange(len(observed))
    bottom = np.zeros_like(x, dtype=float)
    labels = ["P1", "P2", "P3", "Main", "Interference", "Constraints"]
    colors = ["#EE8884", "#CD5059", "#942C49", BLUE, TEAL, "#E9A739"]
    portions = np.column_stack(
        (
            matrix(observed, ["rows_P1", "rows_P2", "rows_P3"]) / 168,
            matrix(observed, ["main_share", "interference_share", "constraint_share"]),
        )
    )
    for y, color in zip(portions.T, colors):
        c.bar(x, 100 * y, width=0.94, bottom=bottom, color=color)
        bottom += 100 * y
    c.set(xlim=(-0.55, 41.55), ylim=(0, 100), ylabel="Share of total  (%)")
    c.legend(
        handles=[Patch(facecolor=color, label=label) for label, color in zip(labels, colors)],
        ncol=6,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.15),
        columnspacing=1,
        handlelength=0.9,
        handletextpad=0.35,
        fontsize=9,
    )
    for values, label, color in zip(
        matrix(replay, ["late_slope", "endpoint", "crossing"]).T,
        ["Unit slope", "Terminal value", "Crossing"],
        [GOLD, BLUE, TEAL],
    ):
        d.plot(np.log10(np.where(values > 0, values, np.nan)), label=label, color=color, lw=1.7)
    d.legend(loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(1, 1.15), fontsize=9)
    d.set(xlim=(0, len(replay) - 1), ylim=(-12, 2), ylabel="Weighted cost  (log₁₀)")
    d.grid(axis="y", color="#dfe7ed")
    for ax in [a, c]:
        ax.set(xticks=[0, 5, 10, 15, 20, 25, 30, 35, 41], xlabel="Plotted state")
    for ax in [b, d]:
        ax.set(xticks=[0, 20, 40, 60, 80, 100, 120, 140, len(replay) - 1], xlabel="Accepted update")
    fig.text(
        0.05,
        0.028,
        "Source  ·  Razminia (2021), p. 67.   Each column has its own iteration axis.   P1–P3 are inferred gauge assignments.   Zero costs are omitted on log axes.",
        color="#465f70",
        size=9,
    )
    fig.savefig(DOCS / "fig336.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
