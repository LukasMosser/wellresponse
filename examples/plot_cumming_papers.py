"""Compare the revised pressure error with the earlier fit and the thesis cost split."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, PercentFormatter

from wellresponse import averaged_step

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#152e45", "#496173"
TEAL, ORANGE, BLUE = "#00746b", "#b94722", "#315692"
RULE = "#dbe4e8"


def read(name):
    with (ROOT / "results" / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def comparison(ax):
    points = read("cumming_landmarks")
    t, solid, old = np.array(
        [[float(r[k]) for r in points] for k in ("hour", "solid_psi", "thesis_psi")]
    )
    knots = [
        r
        for r in read("paper_knots")
        if r["data"] == "thesis" and r["pair"] == "13" and r["case"] == "scaled"
    ]
    g, d = np.array([[float(r[k]) for r in knots] for k in ("hour", "derivative")])
    new = 1000 * averaged_step(t, g, np.log(d), 0.0, power=20.0)
    ax.set_xscale("log")
    ax.axhline(0, color=MUTED, lw=1)
    for y, label, color in [(old, "Earlier fit", BLUE), (new, "Revised fit", TEAL)]:
        ax.plot(t, 100 * (y / solid - 1), color=color, label=label, lw=2.4, marker="o", ms=4.8)
    ax.set(
        xticks=[400, 1000, 2649, 6000, 13200],
        xticklabels=["400", "1,000", "2,649", "6,000", "13,200"],
        xlim=(360, 15000),
        ylim=(-60, 14),
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y", color=RULE)
    ax.set_xlabel("Elapsed time (h)", labelpad=9)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)
    ax.set_title("Drawdown error against Fig. 3.37", loc="left", pad=14)


def fractions(ax):
    end = next(r for r in read("cumming_start") if r["figure"] == "3.36" and r["stage"] == "last")
    curves = [
        r for r in read("paper_fits") if r["data"] == "thesis" and r["case"] in ("v05", "scaled")
    ]
    x = [float(r["pressure_fraction"]) * 100 for r in [end, *curves]]
    ax.barh([2, 1, 0], x, color=[INK, BLUE, TEAL], height=0.42)
    for i, val in enumerate(x):
        ax.text(val + 2, 2 - i, f"{val:.1f}%", va="center", color=INK, weight="bold")
    ax.set(
        xlim=(0, 100),
        ylim=(-0.6, 2.6),
        yticks=[2, 1, 0],
        yticklabels=["Thesis", "Earlier fit", "Revised fit"],
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_title("Pressure share of final cost", loc="left", pad=14)
    ax.set_xlabel("Pressure cost / total cost", labelpad=9)
    ax.grid(axis="x", color=RULE)


def main():
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.09, right=0.955, wspace=0.36, top=0.75, bottom=0.235)
    fig.text(
        0.04,
        0.895,
        "Well 1 to well 3  |  Earlier and revised fits",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    comparison(a)
    fractions(b)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=INK)
        ax.set_axisbelow(True)
    fig.text(
        0.04,
        0.077,
        "Both fits use 1,117 digitized buildup readings. Drawdown is for an isolated 1,000 STB/day step at well 1.",
        color=MUTED,
    )
    fig.text(
        0.04,
        0.031,
        "The thesis cost split comes from the last bar in Fig. 3.36. The comparison uses the same curvature weights for both fits.",
        color=MUTED,
    )
    fig.savefig(ROOT / "docs" / "cumming-papers.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
