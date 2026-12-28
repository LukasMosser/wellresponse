"""Read Razminia Fig. 3.37 as vector paths and compare selected numerical landmarks.

Requires Poppler's pdftocairo. No PDF, SVG, graphics or full paths are exported.
The figure has no local legend. Pair assignments are inferences, documented in
docs/thesis-curves.md. Run from a checkout containing the thesis and results.
"""

import argparse
import csv
import hashlib
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PDF = ROOT / "literature" / "Razminia-K-2021-PhD-Thesis.pdf"
DIGEST = "f7367b808bb2641815cafcc5c7762663c5f186fe6dd74f626c8f5eecde94cc4c"
# Rounded percentage RGB of the strokes in the SVG, in PDF drawing order.
PAIRS = {
    (100, 0, 0): ("11", "red"),
    (75, 75, 0): ("12", "olive"),
    (75, 0, 75): ("13", "magenta"),
    (0, 0, 100): ("22", "blue"),
    (63, 8, 18): ("23", "crimson"),
    (0, 100, 0): ("33", "green"),
}


def read_paths(pdf):
    """Return log10(hours), log10(D) from the line and grid coordinates."""
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            "This extraction was calibrated for the Imperial PDF in docs/thesis-curves.md"
        )
    svg = subprocess.check_output(["pdftocairo", "-svg", "-f", "69", "-l", "69", pdf, "-"])
    chunks = defaultdict(list)
    axes = [[], []]
    transforms = set()
    for path in ET.fromstring(svg).findall(".//{*}path"):
        opts = dict(path.attrib)
        # Cairo versions may use separate attributes or inline CSS.
        for prop in opts.get("style", "").split(";"):
            if ":" in prop:
                key, value = prop.split(":", 1)
                opts[key.strip()] = value.strip()
        rgb = tuple(round(float(x)) for x in re.findall(r"([\d.]+)%", opts.get("stroke", "")))
        if rgb not in PAIRS and rgb != (87, 87, 87):
            continue
        transforms.add(opts.get("transform"))
        if re.search("[a-zA-KN-Z]", opts["d"]) or opts["d"].count("M") != 1:
            raise ValueError("Expected a polyline in the Poppler SVG")
        points = np.fromstring(re.sub("[LM,]", " ", opts["d"]), sep=" ").reshape(-1, 2)
        if rgb in PAIRS:
            style = "solid" if opts.get("stroke-dasharray", "none") == "none" else "dashed"
            chunks[PAIRS[rgb][0], style].append(points)
        else:
            # Nine light grey major grid lines on each axis.
            axis = np.argmin(abs(points[-1] - points[0]))
            axes[axis].append(points[0, axis])
    if len(transforms) != 1 or tuple(map(len, axes)) != (9, 9) or len(chunks) != 12:
        raise ValueError("Unexpected Fig. 3.37 grid, transforms or strokes")
    calibration = []
    for grid, low in zip(axes, [-3, -7]):
        ticks = np.arange(9) + low
        coeffs = np.polyfit(sorted(grid), ticks, 1)
        np.testing.assert_allclose(np.polyval(coeffs, sorted(grid)), ticks, atol=0.0001, rtol=0)
        calibration.append(coeffs)
    for (pair, style), parts in chunks.items():
        x, y = np.vstack(sorted(parts, key=lambda p: p[0, 0])).T
        x, y = np.polyval(calibration[0], x), np.polyval(calibration[1], y)
        if np.any(np.diff(x) <= 0) or x[-1] < 4.99:
            raise ValueError(f"Unexpected ordering or incomplete trace for {pair} {style}")
        yield pair, style, len(parts), x, y


def crossing(x, y, target):
    """Time of the first upward crossing. Inputs are base-10 logarithms."""
    i = np.flatnonzero(y >= target)[0]
    if not i or y[i - 1] >= target:
        raise ValueError("No bracketing segment for the requested threshold")
    return 10 ** np.interp(target, y[i - 1 : i + 1], x[i - 1 : i + 1])


def drop_time(x, y, psi=1.0):
    """Integrate the visible derivative in ln(time) for an isolated 1,000 STB/d step."""
    # A straight log-log segment represents D(t) = D_left (t/t_left)^b.
    delta = np.diff(y) * np.log(10)
    mean = np.divide(np.expm1(delta), delta, out=np.ones_like(delta), where=delta != 0)
    area = np.cumsum(10 ** y[:-1] * np.diff(x) * np.log(10) * mean)
    target = psi / 1000
    j = np.searchsorted(area, target)
    remaining = target - (area[j - 1] if j else 0.0)
    ratio = remaining / 10 ** y[j]
    b = (y[j + 1] - y[j]) / (x[j + 1] - x[j])
    return 10 ** x[j] * np.exp(np.log1p(b * ratio) / b if b else ratio)


def spline(x, y, first, end, extra=True):
    """Project the visible log-log ordinates onto a candidate grid."""
    nodes = np.linspace(np.log10(first), np.log10(end), 30)
    if extra:
        nodes = np.r_[nodes, np.log10([17000, 1340000])]
    # Retain the left endpoint of the first partly visible interval.
    left = max(0, np.searchsorted(nodes, x[0] + 1e-4) - 1)
    nodes = nodes[left : np.searchsorted(nodes, x[-1]) + 1]
    basis = np.column_stack([np.interp(x, nodes, v) for v in np.eye(len(nodes))])
    z, _, rank, _ = np.linalg.lstsq(basis, y, rcond=None)
    if rank != len(nodes):
        raise ValueError("Insufficient support for candidate spline")
    slopes = np.diff(z) / np.diff(nodes)
    return np.sqrt(np.mean((basis @ z - y) ** 2)), slopes, left, nodes, z


def knot_summary(pair, x, y):
    """Fit one grid parameter and report alternative, explicitly assumed penalties."""
    main = pair[0] == pair[1]
    first = 0.001 if main else 1.0
    opt = minimize_scalar(
        lambda end: spline(x, y, first, end)[0], bounds=(13000, 13700), method="bounded"
    )
    rmse, slopes, hidden, nodes, z = spline(x, y, first, opt.x)
    # The startup slope is available for self curves only. Cross curves enter
    # through the bottom of the plot with earlier segments entirely hidden.
    b = np.r_[1.0, slopes] if main else slopes
    row = {
        "pair": pair,
        "end_fit_h": opt.x,
        "rmse_log10": rmse,
        "rmse_common_13400": spline(x, y, first, 13400)[0],
        "rmse_30_to_1340000": spline(x, y, first, 1340000, extra=False)[0],
        "invisible_intervals": hidden,
        "slope_first": slopes[0],
        "slope_second": slopes[1],
        "slope_third": slopes[2],
        "slope_min": slopes.min(),
        "slope_last": slopes[-1],
        "sum_angle_change_squared": np.sum(np.diff(np.arctan(b)) ** 2),
        "sum_slope_change_squared": np.sum(np.diff(b) ** 2),
    }
    if not main:
        # Sensitivity calculation only. The missing slopes are not measured.
        early = np.linspace(20.0, slopes[0], hidden + 2)[1:-1]
        row["ln_D_1h_if_linear_slopes"] = z[0] * np.log(10) - early.sum() * np.log(opt.x) / 29
    return row, (nodes, z, b, hidden)


def penalty_scenarios(curves):
    """Compare explicit assumptions. No objective values are fitted to the chart."""
    slope_cost = crossing_cost = 0.0
    intercepts = []
    for pair, (x, z, b, _) in curves.items():
        main = pair[0] == pair[1]
        slope_cost += np.sum(np.maximum(np.abs(b) - 1 if main else -b, 0) ** 2)
        intercepts.extend((z[-2:] - x[-2:]) * np.log(10))
        if not main:
            for well in pair:
                a, y, _, _ = curves[2 * well]
                u = np.union1d(x, a[(a > x[0]) & (a < x[-1])])
                diff = (np.interp(u, x, z) - np.interp(u, a, y)) * np.log(10)
                crossing_cost += np.sum(np.maximum(diff, 0) ** 2)
    late_cost = np.sum((np.asarray(intercepts) - np.mean(intercepts)) ** 2)
    for shape in ("angle", "slope", "normalized_slope"):
        for fill in (False, True):
            own = cross = 0.0
            for x, _, b, hidden in curves.values():
                if hidden and fill:
                    b = np.r_[np.linspace(20, b[0], hidden + 2)[:-1], b]
                changes = np.diff(np.arctan(b) if shape == "angle" else b)
                if shape == "normalized_slope":
                    # Full difference operator on ln(t), including the unobserved knots.
                    g = np.r_[np.linspace(0 if hidden else -3, x[-3], 30), x[-2:]]
                    op = np.diff(np.eye(len(g)), axis=0) / np.diff(g[:, None] * np.log(10), axis=0)
                    changes /= np.linalg.norm(np.vstack([op[0], np.diff(op, axis=0)]))
                if hidden:
                    cross += 0.01 * np.sum(changes**2)
                else:
                    own += 0.001 * np.sum(changes**2)
            for count in (1, 2):
                total = own + count * cross
                yield {
                    "curvature": shape,
                    "hidden": "linear_slopes" if fill else "omit",
                    "cross_multiplicity": count,
                    "main": own,
                    "cross": count * cross,
                    "combined": total,
                    "half_combined": total / 2,
                    "gamma_slope": 0.001 * slope_cost,
                    "gamma_crossing": 0.001 * crossing_cost,
                    "gamma_late": 0.001 * late_cost,
                    "gamma_total": 0.001 * (slope_cost + crossing_cost + late_cost),
                }


def local_landmarks():
    data = np.genfromtxt(
        OUT / "constrained_curves.csv", names=True, delimiter=",", dtype=None, encoding="utf8"
    )
    for pair in (12, 13, 23):
        for label in ("forward", "full", "buildups"):
            selection = "full" if label == "forward" else label
            sel = data[
                (data["pair"] == pair)
                & (data["selection"] == selection)
                & (data["fit"] == "constrained")
            ]
            d = sel["D_true" if label == "forward" else "D_estimated"]
            drop = 5000 - sel["true_psia" if label == "forward" else "predicted_psia"]
            x = np.log10(sel["hour"])
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log10(d)
                yield {
                    "pair": str(pair),
                    "source": label,
                    "h_D_0p001": crossing(x, y, -3),
                    "h_drop_1psi": crossing(x, np.log10(drop), 0),
                    "D_1000h": 10 ** np.interp(3, x, y),
                    "D_7000h": 10 ** np.interp(np.log10(7000), x, y),
                }


def write(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r.get("pair", "")):
            writer.writerow(
                {k: format(v, ".7g") if isinstance(v, float) else v for k, v in row.items()}
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    data, knots, curves = [], [], {}
    colors = dict(PAIRS.values())
    for pair, style, parts, x, y in read_paths(parser.parse_args().pdf):
        row = {
            "pair": pair,
            "source": "thesis_" + style,
            "color": colors[pair],
            "paths": parts,
            "vertices": len(x),
            "first_visible_h": 10 ** x[0],
            "D_1000h": 10 ** np.interp(3, x, y),
            "D_7000h": 10 ** np.interp(np.log10(7000), x, y),
        }
        if pair[0] != pair[1]:
            row.update(
                h_D_0p001=crossing(x, y, -3),
                h_drop_1psi=drop_time(x, y),
                h_drop_if_0p001psi_hidden=drop_time(x, y, 0.999),
            )
        if style == "solid":
            summary, curves[pair] = knot_summary(pair, x, y)
            knots.append(summary)
        data.append(row)
    data.extend(local_landmarks())
    write("thesis_curves.csv", data)
    write("thesis_curves_knots.csv", knots)
    write("thesis_curves_penalties.csv", list(penalty_scenarios(curves)))


if __name__ == "__main__":
    main()
