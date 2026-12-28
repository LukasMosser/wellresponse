"""Render Fig. 3.37 comparison from the sparse landmarks and exported inverse knots."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#152e45", "#496173"
TEAL, BLUE, ORANGE = "#007b73", "#305ab0", "#b24b28"
RULE = "#dbe4e8"


def read(name):
    with (ROOT / "results" / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def derivative(ax):
    points = read("cumming_landmarks")
    knots = [r for r in read("cumming_knots") if r["pair"] == "13" and r["data"] == "thesis"]
    x = np.array([float(r["hour"]) for r in points])
    chart = np.array([float(r["solid_D"]) for r in points])
    g, z = np.log([[float(r[k]) for r in knots] for k in ("hour", "derivative")])
    u = np.geomspace(400.0, 13200.0, 400)
    ax.loglog(
        u,
        np.exp(np.interp(np.log(u), g, z)),
        color=TEAL,
        lw=2.6,
        label="Refit to digitized buildups",
    )
    ax.loglog(x, chart, "o", ms=5.5, mew=1.5, mec=INK, mfc="white", label="Thesis fit, Fig. 3.37")
    ax.set(
        ylim=(3e-8, 0.65),
        xlim=(360, 15500),
        xticks=[400, 1000, 2500, 6000, 13200],
        xticklabels=["400", "1,000", "2,500", "6,000", "13,200"],
    )
    ax.set_yticks(np.power(10.0, np.arange(-7, 0)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Elapsed time (h)", labelpad=10)
    ax.set_title("Unit-rate pressure derivative", loc="left", pad=30)
    ax.text(0.0, 1.037, "dU/d ln t, in psi per STB/day", transform=ax.transAxes, color=MUTED)
    ax.legend(loc="upper left", frameon=False, fontsize=10.6, labelcolor=INK)
    ax.grid(color=RULE, lw=0.8)


def timing(ax):
    fits = {r["case"]: float(r["hour_1psi"]) for r in read("cumming_fits") if r["data"] == "thesis"}
    solid = next(
        float(r["h_drop_1psi"])
        for r in read("thesis_curves")
        if r["pair"] == "13" and r["source"] == "thesis_solid"
    )
    variants = [
        ("Thesis fit", solid, INK),
        ("Refit", fits["transfer"], TEAL),
        ("Previous seed", fits["old_seed"], TEAL),
        ("Half pressure weight", fits["pressure_half"], TEAL),
        ("Old floor (−70)", fits["old_floor"], ORANGE),
        ("Angle, same weights", fits["angle_same_scale"], ORANGE),
        ("Frobenius scaling¹", fits["frobenius"], BLUE),
    ]
    ax.axvline(solid, ls="--", color=INK, lw=1)
    for i, (_, value, color) in enumerate(variants):
        ax.hlines(i, 0, value, color=color, alpha=0.63, lw=2)
        ax.plot(value, i, "o", ms=8, color=color)
        ax.text(value + 100, i, f"{value:,.0f}", ha="left", va="center", color=color, weight="bold")
    ax.set(
        yticks=range(len(variants)),
        yticklabels=[r[0] for r in variants],
        ylim=(len(variants) - 0.45, -0.55),
        xlim=(0, 4650),
        xticks=[0, 1000, 2000, 3000, 4000],
        xticklabels=["0", "1,000", "2,000", "3,000", "4,000"],
    )
    ax.set_xlabel("Elapsed time (h)", labelpad=10)
    ax.set_title("Time to 1 psi of drawdown", loc="left", pad=30)
    ax.text(0.0, 1.037, "Well 1 alone produces 1,000 STB/day", transform=ax.transAxes, color=MUTED)
    ax.grid(axis="x", color=RULE, lw=0.8)


def iterations():
    data = read("cumming_iterations")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.9, 5.3))
    fig.subplots_adjust(left=0.085, right=0.956, top=0.77, bottom=0.21, wspace=0.30)
    fig.text(
        0.038,
        0.895,
        "How the initial guess affects convergence",
        color=INK,
        fontsize=20,
        weight="bold",
    )
    a.set_title("Total weighted squared residual", loc="left", pad=12)
    b.set_title("Time to 1 psi at well 3 (h)", loc="left", pad=12)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, lw=0.8)
        ax.axvline(50, color=MUTED, ls="--", lw=1)
        ax.set(xlim=(-1, 195), xticks=[0, 25, 50, 75, 100, 125, 150, 175])
        ax.set_xlabel("Accepted updates", labelpad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor=INK)
    b.set(ylim=(-80, 3000), yticks=range(0, 3001, 500))
    b.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    a.set_yscale("log")
    a.yaxis.set_minor_locator(NullLocator())
    for name, title, color in [
        ("plateau", "Plateau estimate", TEAL),
        ("previous", "Previous estimate", BLUE),
    ]:
        rows = [r for r in data if r["initial"] == name]
        for ax, column in ((a, "objective"), (b, "hour_1psi")):
            x = [int(row["update"]) for row in rows]
            y = [float(row[column]) for row in rows]
            ax.plot(x, y, color=color, label=title, lw=2.3)
            ax.plot(x[-1], y[-1], "o", color=color)
            ax.plot(x[50], y[50], "o", color=color)
            if ax is b:
                ax.annotate(
                    f"{y[50]:.0f}",
                    (50, y[50]),
                    xytext=(-8, 8) if name == "plateau" else (8, -16),
                    textcoords="offset points",
                    color=color,
                    weight="bold",
                    ha="right" if name == "plateau" else "left",
                )
    a.legend(frameon=False, fontsize=11, labelcolor=INK)
    fig.text(
        0.038,
        0.038,
        "Dashed lines mark update 50 in this solver. At convergence the two predictions differ by less than a minute.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(ROOT / "docs" / "cumming-iterations.png", dpi=130)
    plt.close(fig)


def main():
    plt.rcParams.update(
        {
            "font.size": 10.8,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.9, 6.35))
    fig.subplots_adjust(left=0.085, right=0.966, top=0.737, bottom=0.22, wspace=0.61)
    fig.text(
        0.038, 0.899, "Interference from well 1 at well 3", color=INK, fontsize=21, weight="bold"
    )
    derivative(a)
    timing(b)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelcolor=INK)
    fig.text(
        0.039,
        0.074,
        "¹ Frobenius scaling applies to both self and interference curves. The refit uses a separate self weight inferred from three single-well figures.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.039,
        0.031,
        "The 1,117 buildup readings were reconstructed from the thesis. The published derivative serves as the comparison curve.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(ROOT / "docs" / "cumming.png", dpi=148)
    plt.close(fig)
    iterations()


if __name__ == "__main__":
    main()
