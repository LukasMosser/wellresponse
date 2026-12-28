"""Damped Gauss–Newton replays for Razminia's three-well test.

The only fit calibrated directly to the first observed change is 'ratio'.
Other controls use specified constants, some chosen after inspecting the plot.
Future objective values never enter the update or the acceptance rule.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import brentq

from wellresponse import averaged_step
from wellresponse.gauss_newton import damping_rows, direction, iterate

if __package__:
    from .fig336_compare import OUT, matrix, read, write
    from .fig336_continued import CROSS, SELF, Continued
    from .thesis_curves import PDF
else:
    from fig336_compare import OUT, matrix, read, write
    from fig336_continued import CROSS, SELF, Continued
    from thesis_curves import PDF


def inputs(folder, pdf):
    """Use local CLI inputs if available, otherwise extract from the thesis."""
    if folder is not None:
        p, q = [
            np.loadtxt(folder / name, delimiter=",", skiprows=1, ndmin=2)
            for name in ("pressure.csv", "rates.csv")
        ]
        return p[:, 0], p[:, 1:], q[:, 0], q[:, 1:]
    if __package__:
        from .cumming_reproduction import inputs as load
    else:
        from cumming_reproduction import inputs as load
    return next(load(pdf))[1]


def problem(
    data, *, amplitude=0.5, delay=5, energy=False, cross=1.2e-5, factor=100, distinct_crossings=True
):
    """Use the previous continued_mixed grid and objective unless specified."""
    return Continued(
        data,
        ordered=True,
        factor=factor,
        distinct_crossings=distinct_crossings,
        delay=delay,
        b=cross,
        energy=energy,
        amplitude=amplitude,
    )


def counts(f):
    return sum(len(v) for v in f.observed.values())


def slope_metric(f):
    """Pressure-column scaling in successive increments and terminal level."""

    # Each D maps z to consecutive differences and the last value.
    # D⁻¹ maps them back. Dividing a difference by its interval width
    # cancels in the column normalization, so unit differences suffice.
    def transform(n):
        return np.vstack([np.diff(np.eye(n), axis=0), np.eye(n)[-1]])

    op = block_diag(*(transform(len(g)) for g in f.grid.values()))
    inverse = np.linalg.inv(op)
    n = counts(f)

    def rows(j):
        norm = np.linalg.norm(j[:n] @ inverse, axis=0)
        return np.vstack([norm[:, None] * op, j[n:]])

    return rows


def components(f, z):
    parts = f.pieces(z)
    costs = {name: r @ r for name, r in parts.items()}
    return {
        "pressure": sum(costs[p] for p in ("p1", "p2", "p3")),
        "curvature": sum(costs["k" + pair] for pair in SELF + CROSS),
        "constraint": sum(costs[k] for k in ("crossing", "late_slope", "endpoint")),
        **costs,
        **{
            "n_" + k: np.count_nonzero(abs(parts[k]) > np.sqrt(f.gamma) * 1e-10)
            for k in ("crossing", "late_slope", "endpoint")
        },
    }


def calibration(f, target_ratio):
    """Find two possible damping constants from the first curvature ratio."""
    z = f.initial
    r, j = f.evaluate(z), f.evaluate(z, True)
    rows = damping_rows(j, "structured", counts(f))
    base = components(f, z)["curvature"]

    def discrepancy(mu):
        d = direction(j, r, mu, rows)
        return components(f, z + d)["curvature"] / base - target_ratio

    return tuple(brentq(discrepancy, lo, hi) for lo, hi in [(50, 130), (130, 500)])


def variants(mu):
    """The grid and seed stay fixed across the first optimizer comparisons."""
    lm = {"method": "lm", "metric": "structured", "damping": 100.0}
    slope = lm | {"metric": "increments", "damping": 256.0, "decrease": 8.0, "frozen": True}
    return {
        "halving": ({}, {"method": "halve"}),
        "reuse": ({}, {"method": "reuse"}),
        "line": ({}, {"method": "line"}),
        "identity": ({}, lm | {"metric": "identity", "damping": 1.0}),
        "diagonal": ({}, lm | {"metric": "diagonal", "damping": 1.0}),
        "diag100": ({}, lm | {"metric": "diagonal"}),
        "structured": ({}, lm),
        "frozen": ({}, lm | {"frozen": True}),
        "ratio": ({}, lm | {"damping": mu}),
        "slower": ({}, lm | {"decrease": 2.0}),
        "faster": ({}, lm | {"decrease": 10.0}),
        "increments": ({}, slope),
        "increments_refresh": ({}, slope | {"frozen": False}),
        "short": ({"factor": np.exp(2)}, lm),
        "double": ({"distinct_crossings": False}, lm),
        "delay35": ({"delay": 35}, lm),
        "line35": ({"delay": 35, "amplitude": 0.8}, {"method": "line"}),
        "higher": ({"amplitude": 0.7}, lm),
        "energy": ({"amplitude": 0.7, "energy": True}, lm),
        "energy_increments": ({"amplitude": 0.7, "energy": True}, slope),
        "transfer335": ({"cross": 1.2e-6}, lm),
        "increments335": ({"cross": 1.2e-6}, slope),
    }


def run(f, name, options, max_steps=50):
    options = options.copy()
    if options.get("metric") == "increments":
        options["metric"] = slope_metric(f)
    updates = iterate(
        f.evaluate,
        lambda z: f.evaluate(z, True),
        f.initial,
        n_pressure=counts(f),
        max_steps=max_steps,
        **options,
    )
    for k, state in enumerate(updates):
        z = state.x
        row = components(f, z)
        total = sum(row[key] for key in ("pressure", "curvature", "constraint"))
        np.testing.assert_allclose(total, state.objective, rtol=1e-11)

        def level(t, curve=z[f.cols["13"]]):
            return 1000 * averaged_step(t, f.grid["13"], curve, 0, power=20) - 1

        yield {
            "case": name,
            "update": k,
            "objective": total,
            **row,
            "alpha": state.alpha,
            "damping": state.damping,
            "trials": state.trials,
            "gain": state.gain,
            "step_norm": state.step_norm,
            "min_log_d": min(z),
            "max_log_d": max(z),
            "hour_1psi": brentq(level, 0, 13200) if level(13200) >= 0 else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", type=Path, help="Directory with the two Fig. 3.32 CSVs")
    source.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = inputs(args.inputs, args.pdf)
    k0, k1 = matrix(read(OUT / "fig336_measured.csv")[:2])[:, 1]
    roots = calibration(problem(data), k1 / k0)
    print("First ratio roots", roots)
    trace = []
    for name, (setup, options) in variants(roots[0]).items():
        rows = list(run(problem(data, **setup), name, options))
        trace.extend(rows)
        print(
            name,
            len(rows) - 1,
            rows[1]["curvature"] / rows[0]["curvature"],
            rows[-1]["objective"],
            flush=True,
        )
    write(args.out / "gn_trace.csv", trace)


if __name__ == "__main__":
    main()
