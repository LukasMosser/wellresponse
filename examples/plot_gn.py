"""Render the published trajectory and two diagnostic Gauss–Newton replays."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

if __package__:
    from .fig336_compare import OUT, matrix, read
else:
    from fig336_compare import OUT, matrix, read

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, ORANGE, BLUE = "#182F45", "#BD4B16", "#007F83"
RUNS = {
    "ratio": {"label": "Damping fitted to the first drop", "color": ORANGE, "ls": "--", "lw": 2},
    "increments": {"label": "Frozen damping on increments", "color": BLUE, "lw": 2},
}


def main():
    ref = matrix(read(OUT / "fig336_measured.csv"))
    rows = read(OUT / "gn_comparison.csv")
    cases = {name: [r for r in rows if r["case"] == name] for name in RUNS}
    plt.rcParams.update(
        {"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK}
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.3))
    fig.subplots_adjust(left=0.075, right=0.969, bottom=0.122, top=0.814, wspace=0.20, hspace=0.45)
    fig.text(
        0.073, 0.94, "How far does the first curvature drop carry?", fontsize=21, weight="bold"
    )
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#DAE3E8", linewidth=0.8)
        ax.set_axisbelow(True)

    for col, (ax, title) in enumerate(
        zip(axes.flat, ("Pressure error", "Curvature", "Constraint violations"))
    ):
        ax.set_title(title, fontsize=14, loc="left", pad=10, weight="bold")
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 41])
        ax.set_xlim(-0.4, 41.4)
        ax.plot(ref[:, col], color=INK, lw=2.3, marker="o", ms=3.5, label="Figure 3.36")
        for name, style in RUNS.items():
            ax.plot(matrix(cases[name])[:, col], **style)
        if col == 1:
            ax.set_yticks(
                [0.0005, 0.001, 0.003, 0.01, 0.03], ["0.0005", "0.001", "0.003", "0.01", "0.03"]
            )
        else:
            ax.set_yticks(10.0 ** (np.arange(-4, 4, 2) if col == 0 else np.arange(-8, 3, 2)))

    ax = axes[1, 1]
    ax.set_title(
        "Largest error among the three costs", fontsize=14, loc="left", pad=10, weight="bold"
    )
    ax.set_xlim(-0.18, 3.18)
    ax.set_ylim(-0.35, 17.8)
    ax.set_xticks(range(4))
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylabel("Chart pixels", labelpad=8)
    ax.axhspan(0, 1, color="#D1EADB")
    ax.axhline(1, color="#477462", lw=1, ls=":")
    ax.text(3.11, 1.45, "1 pixel", ha="right", va="bottom", color="#386453")
    for name, style in RUNS.items():
        err = matrix(cases[name][:4], ["max_px"])[:, 0]
        ax.plot(err, marker="o", ms=6, **style)
        for i in (2, 3):
            ax.annotate(
                f"{err[i]:.2f}",
                (i, err[i]),
                xytext=(-9, 6),
                textcoords="offset points",
                ha="right",
                color=style["color"],
                weight="bold",
            )
    axes[1, 0].set_xlabel("State or accepted update", labelpad=8)
    ax.set_xlabel("First three updates", labelpad=8)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        ncol=3,
        frameon=False,
        handlelength=3,
        bbox_to_anchor=(0.064, 0.928),
        fontsize=11,
    )
    fig.text(
        0.074,
        0.026,
        "State 0 is the starting point. The three cost panels use log scales. One chart pixel corresponds to a factor of 1.14.",
        fontsize=10.5,
    )
    fig.savefig(DOCS / "gn.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
