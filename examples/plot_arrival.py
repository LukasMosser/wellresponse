"""Draw the arrival comparison and simultaneous error budget from saved CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, RULE = "#112d44", "#4e6272", "#dce5ea"
TEAL, BLUE, RUST = "#00796f", "#3864a3", "#b14621"


def read(name):
    with (ROOT / "results" / f"{name}.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def crossings(ax):
    fits = {(r["case"], r["selection"]): r for r in read("arrival_sensitivity")}
    fig = {r["source"]: float(r["h_drop_1psi"]) for r in read("thesis_curves") if r["pair"] == "13"}
    sim = float(fits["forward", ""]["hour_1psi"])
    rows = [
        ("Thesis model", fig["thesis_dashed"], TEAL),
        ("Thesis fit", fig["thesis_solid"], TEAL),
        ("Simulator", sim, INK),
        ("All readings", float(fits["baseline", "full"]["hour_1psi"]), RUST),
        ("Buildups only", float(fits["baseline", "buildups"]["hour_1psi"]), RUST),
        ("Alternative¹", float(fits["slope_low_floor", "full"]["hour_1psi"]), BLUE),
    ]
    ax.axvline(sim, color=INK, lw=1, ls="--", alpha=0.55)
    for i, (name, x, color) in enumerate(rows):
        ax.hlines(i, 0, x, color=color, linewidth=2, alpha=0.6)
        ax.plot(x, i, "o", color=color, markersize=8)
        ax.text(x + 85, i, f"{x:,.0f}", color=color, weight="bold", va="center", fontsize=11)
    ax.set(
        ylim=(5.6, -0.6),
        xlim=(0, 3600),
        yticks=range(6),
        yticklabels=[r[0] for r in rows],
        xticks=[0, 1000, 2000, 3000],
        xticklabels=["0", "1,000", "2,000", "3,000"],
    )
    ax.set_title("Hours to 1 psi at well 3", loc="left", pad=28)
    ax.text(0, 1.03, "Well 1 alone produces 1,000 STB/day", transform=ax.transAxes, color=MUTED)


def cancellation(ax):
    r = next(r for r in read("arrival_components_full") if float(r["hour"]) == 2000)
    errors = np.array([float(r[k]) for k in ("error_13", "error_23", "error_33", "joint")])
    np.testing.assert_allclose(errors[:3].sum(), errors[3], atol=1e-10)
    labels = ["Well 1", "Well 2", "Well 3", "Sum"]
    colors = [RUST, RUST, BLUE, INK]
    ax.axvline(0, color=INK, lw=1)
    ax.axhline(2.5, color=RULE, lw=1)
    ax.barh(np.arange(4), errors, height=0.38, color=colors)
    for i, (e, c) in enumerate(zip(errors, colors)):
        ax.text(
            e + np.sign(e) * 0.075,
            i,
            f"{e:+.3f}",
            va="center",
            ha="left" if e > 0 else "right",
            color=c,
            weight="bold",
            fontsize=11,
        )
    ax.set(
        ylim=(3.45, -0.45),
        xlim=(-2.55, 2.55),
        xticks=range(-2, 3),
        yticks=range(4),
        yticklabels=labels,
    )
    ax.set_title("Drawdown error at 2,000 h (psi)", loc="left", pad=28)
    ax.text(0, 1.03, "All wells follow the original schedule", transform=ax.transAxes, color=MUTED)


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.titlecolor": INK,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.6))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.72, bottom=0.21, wspace=0.37)
    fig.text(
        0.036,
        0.895,
        "Why well 1 appears to reach well 3 too early",
        color=INK,
        weight="bold",
        fontsize=21,
    )
    crossings(a)
    cancellation(b)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelcolor=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, lw=0.9)
    fig.text(
        0.036,
        0.076,
        "¹ Normalized slope changes with a lower derivative floor, using all readings. "
        "Thesis times are estimates from Figure 3.37.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.036,
        0.033,
        "Errors use fitted minus simulated drawdown at well 3 for the original constrained fit with all readings.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(ROOT / "docs" / "arrival.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
