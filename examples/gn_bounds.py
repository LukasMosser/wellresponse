"""Enclose a continuum of damped updates at a fixed iterate and metric.

All arithmetic is ordinary double precision. This is a numerical exclusion
test, without directed rounding or a claim about a different starting vector.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from wellresponse import averaged_step

if __package__:
    from .gn_profiles import (
        OUT,
        PDF,
        calibration,
        counts,
        damping_rows,
        direction,
        factorize,
        inputs,
        matrix,
        problem,
        read,
        slope_metric,
        write,
    )
else:
    from gn_profiles import (
        OUT,
        PDF,
        calibration,
        counts,
        damping_rows,
        direction,
        factorize,
        inputs,
        matrix,
        problem,
        read,
        slope_metric,
        write,
    )


def displacement(f, z, rows):
    """Write the step as M @ (1 / (s² + mu)) for all mu >= 0."""
    j, r = f.evaluate(z, True), f.evaluate(z)
    triangular, s, vt, rhs = factorize(j, r, rows)
    modes = solve_triangular(triangular, vt.T) * (-rhs)
    for mu in (0, 1, 100):
        np.testing.assert_allclose(
            modes @ (1 / (s * s + mu)), direction(j, r, mu, rows), rtol=1e-6, atol=1e-7
        )
    return modes, s * s


def pressure_floor(f, center, radius):
    """Bound weighted pressure SSE on a box of possible log derivatives."""
    if np.max(center + radius) > 100:
        return 0.0  # Subdivide before evaluating a very loose enclosure.
    mid, half = {}, {}
    for pair, g in f.grid.items():
        cols = f.cols[pair]
        power = 1 if pair[0] == pair[1] else 20
        # Positive integration of a pointwise increasing response preserves order.
        lo = averaged_step(f.lag, g, (center - radius)[cols], 0, power=power)
        hi = averaged_step(f.lag, g, (center + radius)[cols], 0, power=power)
        mid[pair], half[pair] = (hi + lo) / 2, abs(hi - lo) / 2
    residual = {i: v.copy() for i, v in f.observed.items()}
    width = {i: np.zeros_like(v) for i, v in f.observed.items()}
    for i, pair, m in f.mappings:
        residual[i] += m @ mid[pair]
        width[i] += abs(m) @ half[pair]  # Signed rate jumps can reverse endpoints.
    return sum(
        np.sum((f.weights[i] * np.maximum(abs(v) - width[i], 0)) ** 2) for i, v in residual.items()
    )


def intervals(f, z, rows, p_limit, k_window=None):
    """Split until each interval misses pressure or curvature. Fail if unresolved."""
    modes, s2 = displacement(f, z, rows)
    offset, linear = [], []
    for key, (op, target, scale) in f.blocks.items():
        if key.startswith("k"):
            offset.append(scale * (op @ z - target))
            linear.append(scale * op @ modes)
    k0, km = np.concatenate(offset), np.vstack(linear)

    def visit(lo, hi, depth):
        # Each scalar coefficient decreases monotonically with damping.
        lower, upper = 1 / (s2 + hi), 1 / (s2 + lo)
        mid, half = (upper + lower) / 2, (upper - lower) / 2
        value, radius = abs(k0 + km @ mid), abs(km) @ half
        k_min = np.sum(np.maximum(value - radius, 0) ** 2)
        k_max = np.sum((value + radius) ** 2)
        misses_k = k_window is not None and (k_max < k_window[0] or k_min > k_window[1])
        p_min = None
        if not misses_k:
            p_min = pressure_floor(f, z + modes @ mid, abs(modes) @ half)
        if misses_k or p_min > p_limit:
            yield {
                "mu_low": lo,
                "mu_high": hi,
                "pressure_min": p_min,
                "pressure_limit": p_limit,
                "curvature_min": k_min,
                "curvature_max": k_max,
                "curvature_low": k_window[0] if k_window is not None else None,
                "curvature_high": k_window[1] if k_window is not None else None,
                "excluded_by": "curvature" if misses_k else "pressure",
            }
            return
        if depth >= 60:
            raise ValueError(f"Damping interval [{lo}, {hi}] could not be excluded")
        if np.isinf(hi):
            split = 2 * lo if lo else 1.0
        else:
            split = np.sqrt(lo * hi) if lo else hi / 2
        yield from visit(lo, split, depth + 1)
        yield from visit(split, hi, depth + 1)

    yield from visit(0.0, np.inf, 0)


def checks(f, measured):
    ref = matrix(measured)
    ratio_mu, _ = calibration(f, ref[1, 1] / ref[0, 1])
    allowance = 10 ** (2 / float(measured[0]["pixels_per_decade"]))
    start = f.initial
    j = f.evaluate(start, True)
    for name, prior in [
        ("identity", []),
        ("diagonal", []),
        ("ratio", [ratio_mu]),
        ("structured", [100.0]),
        ("increments", [256.0, 32.0]),
    ]:
        z = start
        if name == "increments":
            rows = slope_metric(f)(j)
        else:
            metric = "structured" if name == "ratio" else name
            rows = damping_rows(j, metric, counts(f))
        for mu in prior:
            z = z + direction(f.evaluate(z, True), f.evaluate(z), mu, rows)
            if name != "increments":
                rows = damping_rows(f.evaluate(z, True), "structured", counts(f))
        update = len(prior) + 1
        p, k, _ = ref[update]
        if name == "increments":
            # A stronger pressure-only check at the third update.
            limit, window = 190, None
        else:
            limit, window = p * allowance, (k / allowance, k * allowance)
        parts = list(intervals(f, z, rows, limit, window))
        print(name, update, len(parts), flush=True)
        for part in parts:
            yield {"case": name, "update": update, **part}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", type=Path)
    source.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    f = problem(inputs(args.inputs, args.pdf))
    write(args.out / "gn_bounds.csv", list(checks(f, read(OUT / "fig336_measured.csv"))))


if __name__ == "__main__":
    main()
