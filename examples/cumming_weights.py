"""Cross-check the trial weights with the separate unconstrained experiment.

Reconstruct the displayed curvature budget from Fig. 3.33 and the log slopes
from Fig. 3.34. No reads of Fig. 3.37 or calls to a deconvolution solver.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pdfplumber
from pypdf import PdfReader

if __package__:
    from .cumming_calibration import CHARTS, panel, write
    from .thesis_pressure import ROOT, SHA256, derivative
    from .thesis_refit import observations
else:
    from cumming_calibration import CHARTS, panel, write
    from thesis_pressure import ROOT, SHA256, derivative
    from thesis_refit import observations


def slope_budget(x, y, first, end, startup):
    """Find the log-log spline at the 30 inferred nodes, retaining visible intervals."""
    grid = np.linspace(np.log10(first), np.log10(end), 30)
    hidden = max(0, np.searchsorted(grid, x[0] + 1e-4) - 1)
    grid = grid[hidden:]
    matrix = np.column_stack([np.interp(x, grid, u) for u in np.eye(len(grid))])
    z, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank != len(z):
        raise ValueError("insufficient visible knots")
    b = np.diff(z) / np.diff(grid)
    # Equal increments minimize squared changes for the hidden turns.
    lower = (b[0] - startup) ** 2 / (hidden + 1)
    return lower + np.sum(np.diff(b) ** 2)


def independent_scales(reader, pages, end):
    page, _, _, _, col, _, top, bottom = CHARTS[33]
    rgb = np.asarray(reader.pages[page - 1].images[0].image.convert("RGB"), float)
    r, g, b = rgb[top:bottom, col].T
    # The light-blue interference shades have higher G/B than dark self shades.
    cyan = np.count_nonzero((b > r) & (g > 0.75 * b))
    chart = list(panel(reader, 33))[-1]
    pressure = chart["pressure"]
    red_rows = round(chart["pressure_fraction"] * len(g))
    per_pixel = pressure / red_rows
    summed = np.zeros(2)
    for i, j in zip(*np.triu_indices(3)):
        same = i == j
        summed[int(not same)] += slope_budget(
            *derivative(pages, 33, i, j), 0.001 if same else 1.0, end[i, j], 1.0 if same else 20.0
        )
    for count in (cyan - 1, cyan, cyan + 1):
        # The treatment in Fig. 3.36 increases the cross weight tenfold.
        yield {
            "cyan_pixels": count,
            "other_nonred_pixels": len(g) - red_rows - count,
            "self_sum": summed[0],
            "cross_sum_lower": summed[1],
            "cost_per_pixel": per_pixel,
            "self_coefficient": (len(g) - red_rows - count) * per_pixel / summed[0],
            "cross_coefficient_x10": count * per_pixel * 10 / summed[1],
        }


def flat_seed_check(t, p, starts, rates):
    """Recompute the pressure shares without using any fitted derivative."""
    lag = np.maximum(t[:, None] - starts, 0.0)
    jumps = np.diff(rates, axis=0, prepend=0.0)
    d = 5000.0 - p
    x = np.log(np.maximum(lag / 0.001, 1.0)) @ jumps
    c = np.nansum(x * d, axis=0) / np.sum(np.where(np.isfinite(d), x * x, 0.0), axis=0)
    own = x + np.minimum(lag / 0.001, 1.0) @ jumps
    cross = (np.log(np.maximum(lag, 1.0)) + np.minimum(lag, 1.0) ** 20 / 20) @ jumps
    for factor in (0.0, 0.1, 0.5, 1.0):
        levels = factor * np.sqrt(np.outer(c, c))
        np.fill_diagonal(levels, 0.0)
        err = d - (own * c + cross @ levels)
        ratio = np.nansum(err**2, axis=0) / np.nansum(d**2, axis=0)
        share = ratio / ratio.sum()
        yield {
            "factor": factor,
            "c1": c[0],
            "c2": c[1],
            "c3": c[2],
            "phi1000": 1000 * ratio.sum(),
            "phi500": 500 * ratio.sum(),
            "share1": share[0],
            "share2": share[1],
            "share3": share[2],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != SHA256:
        parser.error("expected the Imperial PDF identified in docs/thesis-pressure.md")
    args.out.mkdir(parents=True, exist_ok=True)
    with pdfplumber.open(args.pdf, pages=[64, 66, 70, 71]) as pdf:
        pages = {page.page_number: page for page in pdf.pages}
        t, p, s, q = observations(pages)
        first = np.array([s[np.flatnonzero(v)[0]] for v in q.T])
        last = np.array([t[np.isfinite(v)].max() for v in p.T])
        horizon = last[:, None] - first
        ends = np.maximum(horizon, horizon.T)
        rows = list(independent_scales(PdfReader(args.pdf), pages, ends))
        write(args.out / "cumming_weights.csv", rows)
        write(args.out / "cumming_seeds.csv", list(flat_seed_check(t, p, s, q)))


if __name__ == "__main__":
    main()
