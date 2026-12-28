"""Digitize and cross-check the two objective panels of Fig. 3.36.

The three colour traces are fitted simultaneously in the horizontal direction
without using the bar heights or black total. Only numerical diagnostics leave
memory. Run from the source root with the original Imperial PDF.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .fig336_bars import NAMES, ROWS, read_bars
    from .thesis_curves import DIGEST, OUT, PDF
else:
    from fig336_bars import NAMES, ROWS, read_bars
    from thesis_curves import DIGEST, OUT, PDF


def axes(rgb):
    """Read six labeled ticks in the small log-cost panel."""
    i = np.arange(365, 583)
    weight = 255 - rgb[i, 513].mean(axis=-1)
    dark = i[weight > 5]
    ticks = np.split(dark, np.flatnonzero(np.diff(dark) > 1) + 1)
    rows = [np.average(g, weights=weight[g - i[0]]) for g in ticks]
    decades = np.arange(4, -7, -2)
    scale, origin = np.polyfit(decades, rows, 1)
    if np.max(np.abs(rows - origin - scale * decades)) > 0.6:
        raise ValueError("Unexpected axis positions")
    return scale, origin


def fit_lines(x, centers, valid):
    """Fit three polylines at 42 equally spaced, shared x positions."""

    def project(nodes):
        basis = np.column_stack([np.interp(x, nodes, col) for col in np.eye(42)])
        heights = np.array(
            [np.linalg.lstsq(basis[v], c[v], rcond=None)[0] for c, v in zip(centers, valid)]
        )
        return heights.T, (heights @ basis.T - centers)[valid]

    def positions(params):
        return params[0] + params[1] * np.arange(42)

    # Robustly locate the shared x axis. A steep turn is blurred over
    # multiple columns and its centroid can miss the vertex.
    opt = least_squares(
        lambda p: project(positions(p))[1], [535.5, 8.82], loss="soft_l1", f_scale=0.4
    )
    nodes = positions(opt.x)
    heights, errors = project(nodes)
    if not opt.success or np.percentile(abs(errors), 95) > 0.5:
        raise ValueError("Line fit failed")
    return nodes, heights


def traces(rgb):
    """Return weighted costs, chart calibration and a held-out total check."""
    scale, origin = axes(rgb)
    x = np.arange(535, 898)
    y = np.arange(390, 563)[:, None]
    r, g, b = rgb[y, x].transpose(2, 0, 1).astype(float)
    # Opponent channels suppress greys. Reject orange leakage into red and
    # low-level resampling fringes. The legend overlaps the upper right.
    red = np.minimum(r - g, r - b) - 0.62 * np.maximum(g - b, 0)
    red[red < 25] = 0
    weights = np.array([red, b - g, g - b])
    legend = (y <= 458) & (x >= 818)
    weights[:, legend] = 0
    weights[weights < 14] = 0
    denominator = weights.sum(axis=1)
    centers = np.sum(weights * y, axis=1) / np.maximum(denominator, 1)
    nodes, rows = fit_lines(x, centers, denominator > 35)
    costs = 10 ** ((rows - origin) / scale)

    # Keep only dark near-neutral ink. Total is often hidden under red.
    # Compare interpolated *log totals*, matching the plotted line segments.
    high, low = np.maximum.reduce([r, g, b]), np.minimum.reduce([r, g, b])
    black = 255 - high
    black[legend | (black < 65) | (high - low > 28)] = 0
    m = black.sum(axis=0) > 45
    observed = (black[:, m] * y).sum(0) / black[:, m].sum(0)
    total_y = scale * np.log10(costs.sum(axis=1)) + origin
    error = observed - np.interp(x[m], nodes, total_y)
    nearest = np.argmin(abs(x[m, None] - nodes), axis=1)
    return costs, scale, [error[nearest == k] for k in range(42)]


def measure(rgb):
    bars = read_bars(rgb)
    values, scale, errors = traces(rgb)
    for k, (v, bar, err) in enumerate(zip(values, bars, errors)):
        # 169 painted rows span 168 tick intervals. The inclusive top
        # pixel belongs to the last painted (orange) layer.
        counts = dict(zip(NAMES, bar))
        main = sum(counts[f"M{i}"] for i in range(1, 4))
        cross = sum(counts[f"I{i}"] for i in range(1, 4))
        pressure = sum(counts[f"P{i}"] for i in range(1, 4))
        shares = np.array([pressure, main + cross, counts["constraint"] - 1]) / (ROWS - 1)
        total = v.sum()
        # Allocate the line cost by shade thickness only if the band is
        # resolved. An absent shade is left blank even in a wide band.
        # A one-row shade has order-one relative uncertainty.
        by_shade = {}
        for shade, count in counts.items():
            if shade == "constraint":
                continue
            cost, thickness = (v[0], pressure) if shade[0] == "P" else (v[1], main + cross)
            resolved = count and thickness >= 3
            by_shade["nominal_" + shade] = cost * count / thickness if resolved else None
        yield dict(
            state=k,
            pressure=v[0],
            curvature=v[1],
            constraint=v[2],
            objective=total,
            pixels_per_decade=-scale,
            pressure_share=shares[0],
            curvature_share=shares[1],
            constraint_share=shares[2],
            main_share=main / (ROWS - 1),
            interference_share=cross / (ROWS - 1),
            **{f"rows_{key}": value for key, value in counts.items()},
            **by_shade,
            max_share_gap_pp=100 * np.max(abs(v / total - shares)),
            visible_black_columns=len(err),
            black_within_pixel=np.count_nonzero(abs(err) <= 1),
            max_black_gap_px=max(abs(err)) if len(err) else None,
        )


def main():
    from pypdf import PdfReader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != DIGEST:
        parser.error("Expected the Imperial repository edition identified in docs/thesis-curves.md")
    rgb = np.asarray(PdfReader(args.pdf).pages[67].images[0].image.convert("RGB"), dtype=float)
    rows = list(measure(rgb))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "fig336_measured.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Largest share disagreement (percentage points)", max(r["max_share_gap_pp"] for r in rows)
    )
    print(
        "Black total columns within 1 pixel",
        sum(r["black_within_pixel"] for r in rows),
        "of",
        sum(r["visible_black_columns"] for r in rows),
    )


if __name__ == "__main__":
    main()
