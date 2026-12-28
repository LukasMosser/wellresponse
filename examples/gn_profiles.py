"""Profile a single damping parameter and read the independent lower-weight panel.

These sweeps keep the state and the damping metric fixed. The selected rows
are diagnostics only. Nothing here changes the replays in fig336_gn.py.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import qr, solve_triangular, svd

if __package__:
    from .fig336_gn import (
        OUT,
        PDF,
        calibration,
        components,
        counts,
        damping_rows,
        direction,
        inputs,
        matrix,
        problem,
        read,
        slope_metric,
        write,
    )
    from .thesis_curves import DIGEST
else:
    from fig336_gn import (
        OUT,
        PDF,
        calibration,
        components,
        counts,
        damping_rows,
        direction,
        inputs,
        matrix,
        problem,
        read,
        slope_metric,
        write,
    )
    from thesis_curves import DIGEST


def read_335(pdf):
    """Estimate the first two states from three colored polylines in Fig. 3.35."""
    from pypdf import PdfReader

    if hashlib.sha256(pdf.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original Imperial thesis PDF")
    img = np.array(PdfReader(pdf).pages[66].images[0].image.convert("RGB"), float)
    y = np.arange(375, 585)
    w = 255 - img[y, 514].mean(axis=1)
    dark = y[w > 20]
    ticks = np.split(dark, np.flatnonzero(np.diff(dark) > 1) + 1)
    rows = [np.average(g, weights=w[g - y[0]]) for g in ticks]
    scale, origin = np.polyfit(np.arange(4, -7, -2), rows, 1)
    # Three vertices span states 0–2. Use slopes on both sides of 1 to
    # estimate its height despite the slight blurring at the corner.
    x = np.arange(539, 572)
    basis = np.column_stack([np.interp(x, [539.5, 555.45, 571.4], col) for col in np.eye(3)])
    out = []
    for low, high, channel in [(395, 423, "red"), (502, 523, "blue"), (427, 446, "orange")]:
        yy = np.arange(low, high)[:, None]
        r, g, b = img[yy, x].transpose(2, 0, 1)
        weights = {"red": r - g, "blue": b - g, "orange": g - b}[channel].clip(min=0)
        centers = (yy * weights).sum(axis=0) / weights.sum(axis=0)
        height = np.linalg.lstsq(basis, centers, rcond=None)[0]
        out.append(10 ** ((height - origin) / scale))
    return [
        {"state": k, "pressure": p, "curvature": b, "constraint": c, "pixels_per_decade": -scale}
        for k, (p, b, c) in enumerate(np.array(out).T[:2])
    ]


def factorize(j, r, rows):
    """Factor L=QR and J R⁻¹=U S Vᵀ. Both matrices have full column rank here."""
    triangular = qr(rows, mode="r")[0][: j.shape[1]]
    scaled = solve_triangular(triangular.T, j.T, lower=True).T
    u, s, vt = svd(scaled, full_matrices=False)
    rhs = s * (u.T @ r)
    return triangular, s, vt, rhs


def family(j, r, rows):
    """Reuse one factorization to evaluate many damped directions."""
    triangular, s, vt, rhs = factorize(j, r, rows)

    def step(mu):
        coefs = -rhs / (s * s + mu)
        return solve_triangular(triangular, coefs @ vt)

    return step


def profiles(f, reference):
    goals = matrix(reference)
    px = float(reference[0]["pixels_per_decade"])
    roots = calibration(f, goals[1, 1] / goals[0, 1])
    z = f.initial
    j = f.evaluate(z, True)
    structured = damping_rows(j, "structured", counts(f))
    frozen = slope_metric(f)(j)
    for k, (name, rows, actual) in enumerate(
        [
            ("structured", structured, 100),
            ("increments", frozen, 256),
            ("increments", frozen, 32),
            ("increments", frozen, 4),
        ]
    ):
        update = max(1, k)
        j, r = f.evaluate(z, True), f.evaluate(z)
        step = family(j, r, rows)
        # The plotted paths were computed independently by augmented QR.
        d = direction(j, r, actual, rows)
        np.testing.assert_allclose(step(actual), d, atol=1e-8, rtol=1e-7)
        extra = [*roots, 100, 85, 125] if not k else [actual]
        for mu in np.unique(np.r_[0.0, np.logspace(-10, 8, 181), extra]):
            candidate = z + step(mu)
            values = components(f, candidate)
            costs = np.array([values[key] for key in ("pressure", "curvature", "constraint")])
            yield {
                "case": name,
                "update": update,
                "mu": mu,
                "pressure": costs[0],
                "curvature": costs[1],
                "constraint": costs[2],
                "descent": int(costs.sum() < r @ r),
                "max_px": px * np.max(abs(np.log10(costs / goals[update]))),
                "ratio_root": int(not k and mu in roots),
            }
        # Only advance the increment-metric path, with its original steps.
        if k:
            z = z + d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / "gn_fig335.csv", read_335(args.pdf))
    f = problem(inputs(None, args.pdf))
    values = list(profiles(f, read(OUT / "fig336_measured.csv")))
    write(args.out / "gn_damping.csv", values)


if __name__ == "__main__":
    main()
