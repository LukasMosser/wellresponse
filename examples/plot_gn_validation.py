"""Compare the isolated well 1 to well 3 predictions with the synthetic truth."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

if __package__:
    from .fig336_compare import OUT, matrix, read
else:
    from fig336_compare import OUT, matrix, read

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, GREEN, GOLD, PURPLE = "#152D46", "#007E7B", "#BA4B13", "#754992"
SERIES = {
    "halving": ("Converged Gauss–Newton", GREEN, "-"),
    "increments_50": ("Increments at 50", PURPLE, "--"),
    "structured_50": ("Structured at 50", GOLD, ":"),
}


def main():
    records = read(OUT / "gn_holdout.csv")
    scores = {r["case"]: r for r in read(OUT / "gn_validation.csv")}
    plt.rcParams.update(
        {"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK}
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.45), width_ratios=(1.22, 1))
    fig.subplots_adjust(left=0.078, right=0.97, bottom=0.21, top=0.72, wspace=0.25)
    fig.text(0.074, 0.902, "When does well 3 see a 1 psi drop?", weight="bold", fontsize=21)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#D5DFE6", linewidth=0.8)
        ax.set_xlabel("Hours since well 1 started producing", labelpad=9)
    left.set_title("Drawdown at well 3, psi", loc="left", weight="bold", pad=13)
    right.set_title("Predicted minus true drawdown, psi", loc="left", weight="bold", pad=13)
    left.set_yscale("log")
    left.yaxis.set_minor_locator(NullLocator())
    left.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    left.set_xlim(600, 5200)
    left.set_ylim(0.009, 100)
    left.axhline(1, color=INK, lw=1, alpha=0.6)
    right.axhline(0, color=INK, lw=1)
    right.set_xlim(0, 13300)
    right.set_xticks([0, 3000, 6000, 9000, 12000])
    for i, (name, (label, color, style)) in enumerate(SERIES.items()):
        rows = [r for r in records if r["case"] == name]
        t, y, fitted = matrix(rows, ("lag_h", "true_psi", "fitted_psi")).T
        if not i:
            left.plot(t, y, color=INK, lw=2.4, label="Simulator")
            left.scatter(float(scores[name]["true_1psi_h"]), 1, color=INK, s=48, zorder=5)
        left.plot(t, fitted, color=color, lw=2.2, ls=style, label=label)
        left.scatter(float(scores[name]["predicted_1psi_h"]), 1, color=color, s=48, zorder=5)
        right.plot(t, fitted - y, color=color, lw=2.2, ls=style)
    hours = [float(scores["halving"]["true_1psi_h"]), float(scores["halving"]["predicted_1psi_h"])]
    for h, c, offset in zip(hours, [INK, GREEN], [(-34, 31), (36, -43)]):
        left.annotate(
            f"{h:,.0f} h",
            (h, 1),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            color=c,
            weight="bold",
            arrowprops={"color": c, "arrowstyle": "-", "lw": 1},
        )
    right.set_ylim(min(-20, right.get_ylim()[0]), np.ceil(right.get_ylim()[1] / 10) * 10)
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.063, 0.87),
        ncol=4,
        frameon=False,
        handlelength=2.5,
        fontsize=10.5,
    )
    fig.text(
        0.075,
        0.037,
        "Synthetic test with well 1 alone at 1,000 STB/day. All three converged Gauss–Newton predictions overlap at this scale.",
        fontsize=10.5,
    )
    fig.savefig(DOCS / "gn-validation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
