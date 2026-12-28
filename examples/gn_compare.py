"""Score accepted Gauss–Newton updates against Razminia's figures.

One index for all three terms. A short run has missing direct predictions,
never a repeated last value. No PDF libraries or nonlinear fits are needed.
"""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

if __package__:
    from .fig336_compare import OUT, TERMS, distance, matrix, read, touches, write
else:
    from fig336_compare import OUT, TERMS, distance, matrix, read, touches, write


def gauge_share(row):
    # The colors are ordered by assumption in the printed bar chart.
    key = "nominal_P1" if "state" in row else "p1"
    return 100 * float(row[key]) / float(row["pressure"]) if row.get(key) else None


def score(target, run):
    if len(run) < 2 or len(target) < 2:
        raise ValueError("Need at least the initial and first accepted states")
    name = run[0]["case"]
    figure = "3.35" if name.endswith("335") else "3.36"
    if [int(r["update"]) for r in run] != list(range(len(run))):
        raise ValueError("Expected consecutive updates including the start")
    ref = matrix(target)
    calc = matrix(run)
    px = float(target[0]["pixels_per_decade"])
    d = distance(ref, calc, px)
    nearest = d.argmin(axis=1)
    direct = np.diag(d)
    segment = touches(ref, calc, 2 / px) | (d.min(axis=1) <= 2)
    details = []
    for i, j in enumerate(nearest):
        available = i < len(run)
        comparison = {
            "case": name,
            "figure": figure,
            "state": i,
            "max_px": direct[i] if available else None,
            "nearest_update": j,
            "nearest_max_px": d[i, j],
            "segment_2px": int(segment[i]),
            "gauge1_target_pct": gauge_share(target[i]),
            "gauge1_pct": gauge_share(run[i]) if available else None,
        }
        for col, term in enumerate(TERMS):
            comparison[term + "_target"] = ref[i, col]
            comparison[term] = calc[i, col] if available else None
        details.append(comparison)
    summary = {
        "case": name,
        "figure": figure,
        "targets": len(ref),
        "updates": len(calc) - 1,
        "compared": len(direct),
        "initial_max_px": direct[0],
        "first_curvature_change_pct": 100 * (calc[1, 1] / calc[0, 1] - 1),
        "target_change_pct": 100 * (ref[1, 1] / ref[0, 1] - 1),
        "first_max_px": direct[1],
        "prefix_1px": np.cumprod(direct <= 1).sum(),
        "direct_1px": np.sum(direct <= 1),
        "direct_2px": np.sum(direct <= 2),
        "any_1px": np.sum(d.min(axis=1) <= 1),
        "any_2px": np.sum(d.min(axis=1) <= 2),
        "segment_2px": np.sum(segment),
        "median_max_px": np.median(direct),
        "last_target_max_px": direct[-1] if len(calc) >= len(ref) else None,
    }
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=OUT, help="Folder with the measured and replay CSVs"
    )
    folder = parser.parse_args().out
    a = read(folder / "fig336_measured.csv")
    b = read(folder / "gn_fig335.csv")
    summaries, comparisons = [], []
    for name, rows in groupby(read(folder / "gn_trace.csv"), key=lambda r: r["case"]):
        summary, details = score(b if name.endswith("335") else a, list(rows))
        summaries.append(summary)
        comparisons.extend(details)
    write(folder / "gn_scores.csv", summaries)
    write(folder / "gn_comparison.csv", comparisons)


if __name__ == "__main__":
    main()
