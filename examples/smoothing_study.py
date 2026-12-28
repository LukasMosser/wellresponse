"""Does the chosen weight respond to noise on new single-well histories?

Run from the source root. Use --plot-only to redraw the README figure from
the two published CSVs. Only the figure requires the plots extra.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from wellresponse import fit
from wellresponse.forward import FAMILIES, make_case

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def trials():
    for family in FAMILIES:
        for seed in range(41001, 41004):
            case = make_case(family, "meter_noise", seed)
            t = case.t[1:]
            grid = np.geomspace(0.001, t[-1], 31)
            aligned = 0.01 * (np.log(grid[-1] / grid[0]) / 30) ** 2
            # The same error draw at three amplitudes. No rate noise.
            for scale in (0.1, 1.0, 10.0):
                p = case.true_pressure + scale * (case.pressure - case.true_pressure)
                for name, strength in (("default", 1.0), ("aligned", aligned), ("auto", "auto")):
                    model = fit(
                        t,
                        p[1:],
                        case.true_starts,
                        case.true_rates,
                        grid,
                        p0=case.p0,
                        smoothness=strength,
                    )
                    pred = model.predict(
                        case.validation_t[1:], case.validation_starts, case.validation_rates
                    )
                    truth = case.validation_pressure[1:]
                    yield {
                        "family": family,
                        "seed": seed,
                        "noise_pct": scale / 10,
                        "setting": name,
                        "smoothness": model.smoothness,
                        "test_pct": 100
                        * np.linalg.norm(pred - truth)
                        / np.linalg.norm(case.p0 - truth),
                        "warnings": " | ".join(model.warnings),
                    }


def read(name):
    with (RESULTS / name).open(newline="") as file:
        return list(csv.DictReader(file))


def plot():
    import matplotlib.pyplot as plt

    rows = [
        r
        for r in read("open_comparison.csv")
        if r["scenario"] == "noisy" and r["solver"] == "WellResponse"
    ]
    study = read("smoothing_noise.csv")

    def median(data, name, metric):
        return np.median([float(r[metric]) for r in data if r["setting"] == name])

    colors = {"auto": "#00766D", "aligned": "#3D5EAF", "default": "#B45317"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.8, 4.85), width_ratios=[1.23, 1])
    fig.subplots_adjust(left=0.15, right=0.975, bottom=0.17, top=0.76, wspace=0.32)
    fig.text(
        0.017,
        0.924,
        "Choosing the curvature weight from pressure data",
        fontsize=17,
        weight="bold",
        color="#172F45",
    )
    fig.text(
        0.017,
        0.86,
        "New rate schedule  •  fixed rates and initial pressure  •  five histories per family in panel A",
        fontsize=10,
        color="#475569",
    )
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, labelsize=9, colors="#334155", pad=6)
        a.set_axisbelow(True)
    families = sorted(
        FAMILIES,
        key=lambda f: median([r for r in rows if r["family"] == f], "default", "test_pct"),
        reverse=True,
    )
    ticks = np.arange(len(families))
    ax.set_title(
        "A    Median pressure error at 0.1% noise", loc="left", size=11, weight="bold", pad=12
    )
    ax.set_xscale("log")
    ax.set_yticks(ticks, [f.replace("_", " ").capitalize() for f in families])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#E1E7EC")
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01%", "0.03%", "0.1%", "0.3%", "1%"])
    ax.set_xlim(0.008, 1.25)
    ax.minorticks_off()
    for name, marker, shift in (("default", "s", 0), ("aligned", "^", -0.14), ("auto", "o", 0.14)):
        medians = [
            median([r for r in rows if r["family"] == f], name, "test_pct") for f in families
        ]
        ax.scatter(
            medians,
            ticks + shift,
            s=34,
            c=colors[name],
            marker=marker,
            edgecolor="white",
            linewidth=0.5,
            label={"auto": "Automatic", "aligned": "Aligned", "default": "Default"}[name],
        )
    ax.legend(
        ncol=3,
        bbox_to_anchor=(0.45, -0.11),
        loc="upper center",
        frameon=False,
        fontsize=9,
        handletextpad=0.3,
        columnspacing=1.1,
    )
    bx.set_title(
        "B    Automatic weights on 30 new cases", loc="left", size=11, weight="bold", pad=12
    )
    bx.set_yscale("log")
    bx.grid(axis="y", color="#E1E7EC")
    positions = np.arange(3)
    groups = [
        [
            float(r["smoothness"])
            for r in study
            if r["setting"] == "auto" and np.isclose(float(r["noise_pct"]), n)
        ]
        for n in (0.01, 0.1, 1.0)
    ]
    for sample in np.array(groups).T:
        bx.plot(positions, sample, lw=0.85, color="#B3CFCE", alpha=0.75)
    bx.plot(
        positions, np.median(groups, axis=1), "o-", color=colors["auto"], lw=2.4, label="Median"
    )
    bx.axhline(1.0, color=colors["default"], ls="--", lw=1.35, label="Default")
    bx.set_xticks(positions, ["0.01%", "0.1%", "1%"])
    bx.set_xlim(-0.18, 2.18)
    bx.set_xlabel("Pressure noise as a fraction of RMS drawdown", fontsize=9, labelpad=10)
    bx.set_ylabel("Curvature weight", fontsize=9)
    bx.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(ROOT / "docs/smoothing.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        rows = list(trials())
        with (RESULTS / "smoothing_noise.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if not args.no_plot:
        plot()
