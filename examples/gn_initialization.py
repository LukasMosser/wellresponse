"""Two scalar tests for Fig. 3.36: delay at startup and GN step length.

The curvature residual is affine both in line-source delay and along a fixed
search direction. Its squared norm is therefore an exact quadratic. The sum
of squared hinge and equality violations is convex along the same direction.
"""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .fig336_gn import (
        OUT,
        PDF,
        components,
        direction,
        inputs,
        matrix,
        problem,
        read,
        run,
        write,
    )
else:
    from fig336_gn import OUT, PDF, components, direction, inputs, matrix, problem, read, run, write


def curvature_roots(f, z, d, target):
    """Return the endpoints of {s : K(z + s d) <= target} for this experiment."""
    pieces = f.pieces(z)
    jac = f.pieces(z, True)
    r = np.concatenate([v for key, v in pieces.items() if key.startswith("k")])
    v = np.concatenate([op @ d for key, op in jac.items() if key.startswith("k")])
    roots = np.roots([v @ v, 2 * r @ v, r @ r - target])
    if len(roots) != 2:
        raise ValueError("Expected nonconstant curvature")
    return np.sort(roots.real) if np.isreal(roots).all() else None


def delays(f, target):
    """Common B for z_ij = log(A_ij) - B/t in hours. f starts with B=0."""
    direction_b = np.zeros_like(f.initial)
    for pair, g in f.grid.items():
        if pair[0] != pair[1]:
            direction_b[f.cols[pair]] = -1 / g
    return curvature_roots(f, f.initial, direction_b, target)


def bound(f, k, c, px, tolerance):
    """Use curvature to bound constraint cost even if the line search overshoots."""
    z = f.initial
    d = direction(f.evaluate(z, True), f.evaluate(z))
    factor = 10 ** (tolerance / px)
    interval = curvature_roots(f, z, d, k * factor)

    def constraint(alpha):
        return components(f, z + alpha * d)["constraint"]

    # The maximum of a convex function on a segment is at an endpoint.
    left = right = cap = capped = None
    if interval is not None:
        left, right = interval
        cap = max(constraint(left), constraint(right))
        lo, hi = max(0, left), min(1, right)
        if lo <= hi:
            capped = max(constraint(lo), constraint(hi))
    return {
        "tolerance_px": tolerance,
        "curvature_ceiling": k * factor,
        "alpha_low": left,
        "alpha_high": right,
        "constraint_floor": c / factor,
        "max_constraint": cap,
        "max_constraint_unit_interval": capped,
        "excluded_all_alpha": int(cap is None or cap < c / factor),
        "excluded_unit_interval": int(capped is None or capped < c / factor),
    }


def study(data, measured):
    target = matrix(measured)
    px = float(measured[0]["pixels_per_decade"])
    early, late = delays(problem(data, delay=0), target[0, 1])
    for name, b, level in [
        ("first_knot", 1, 0.5),
        ("baseline", 5, 0.5),
        ("tangent", 20, 0.5),
        ("delay35", 35, 0.5),
        ("line35", 35, 0.8),
        ("early_root", early, 0.5),
        ("late_root", late, 0.5),
    ]:
        f = problem(data, delay=b, amplitude=level)
        start, first = run(f, name, {"method": "line"}, max_steps=1)
        row = {
            "case": name,
            "delay": b,
            "level": level,
            "initial_P": start["pressure"],
            "initial_K": start["curvature"],
            "initial_C": start["constraint"],
            "line_alpha": first["alpha"],
            "line_P": first["pressure"],
            "line_K": first["curvature"],
            "line_C": first["constraint"],
        }
        for tolerance in [1, 2]:
            yield row | bound(f, target[1, 1], target[1, 2], px, tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", type=Path)
    source.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = inputs(args.inputs, args.pdf)
    write(args.out / "gn_starts.csv", list(study(data, read(OUT / "fig336_measured.csv"))))


if __name__ == "__main__":
    main()
