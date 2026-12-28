"""Replay competing objective definitions on the same Fig. 3.32 observations.

The plot guides the candidate settings. Each run solves a fixed
objective, with no per-update tuning. The short and long delays are calibration probes.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from wellresponse import MultiwellConstraints, averaged_step
from wellresponse.constraints import ShapePenalty

if __package__:
    from .cumming_papers import OUT, PDF, inputs, reconstruct, variants, write_csv
    from .fig336_continued import replay_continued
else:
    from cumming_papers import OUT, PDF, inputs, reconstruct, variants, write_csv
    from fig336_continued import replay_continued


def cases():
    previous = variants()
    off = previous["no_slope_bounds"]
    shape = off["shape"]

    def changes(**kwargs):
        return dict(off, shape=shape | kwargs)

    # The last group tests the scales suggested by the stack and by the
    # line-source seed calculation. These are deliberately rounded values.
    trial = dict(off, a=1.5e-5, b=1.2e-5)
    tail = dict(trial, tail_segments=15, max_nfev=850)
    ordered = dict(tail, shape=shape | {"ordered_constraints": True})
    short = dict(ordered, tail_segments=6, tail_factor=np.exp(2), line_source_time=5)
    return {
        "scaled": previous["scaled"],
        "no_bounds": off,
        "raw_gamma": changes(constraint_scaling="none", slopes=True),
        "no_crossing": changes(crossing=False),
        "frobenius": dict(previous["frobenius"], shape=shape),
        "printed": dict(previous["raw"], shape=shape),
        "smaller_main": trial,
        "delay5": dict(trial, line_source_time=5),
        "tail15": tail,
        "ordered15": ordered,
        "ordered5h": dict(ordered, line_source_time=5),
        "ordered35h": dict(ordered, line_source_time=35),
        "common": dict(ordered, line_source_time=5, a=1.25e-5, b=1.25e-5),
        "bounds15": dict(tail, shape=shape | {"slopes": True}),
        "ordered6": short,
        "distinct6": dict(short, shape=shape),
        "continued": {"ordered": False},
        "continued_ordered": {"ordered": True},
        "continued_long": {"ordered": True, "factor": 100},
        "continued_mixed": {"ordered": True, "factor": 100, "distinct_crossings": True},
        "frob15": dict(
            previous["frobenius"],
            shape=ordered["shape"],
            tail_segments=15,
            max_nfev=1000,
            line_source_time=5,
        ),
        "no_late": dict(changes(late_start=None), max_nfev=2000),
    }


PAIRS = np.triu_indices(3)
NAMES = [f"{i + 1}{j + 1}" for i, j in zip(*PAIRS)]


def penalties(fit, options):
    """Rebuild the fixed matrices on the actual six grids for postprocessing."""
    grid = np.array([fit.grid_for(i, j) for i, j in zip(*PAIRS)])
    spec = MultiwellConstraints(
        grid[1],
        **(
            {
                "history_nodes": 30,
                "late_start": 17000.0,
                "curvature": options.get("curvature", "slope_change"),
                "interference_smoothness": options.get("b", 1.2e-5) / 2,
            }
            | options["shape"]
        ),
    )
    ids = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
    shape = ShapePenalty(
        grid[0], ids, fit.power[PAIRS], options.get("a", 1.1e-4), spec, grid[:, 29]
    )
    np.testing.assert_allclose(shape.grids, grid)
    np.testing.assert_allclose(shape.effective_weight, fit.constraint_weight)
    return shape


def split_constraints(shape, z):
    """Separate the two kinds of late rows and count violated one-sided bounds."""
    blocks = {key: np.array([]) for key in ("slopes", "crossing", "late_slope", "endpoint")}
    for name, (matrix, rhs) in shape.blocks.items():
        raw = np.maximum(matrix @ z - rhs, 0)
        if name == "late":
            # Unit slopes, terminal values relative to well 1, then negatives.
            n_values = shape.copies.sum() - 1
            rows = raw.reshape(2, -1)
            blocks["late_slope"] = rows[:, :-n_values]
            blocks["endpoint"] = rows[:, -n_values:]
        else:
            blocks[name] = raw
    costs = {k: shape.effective_weight * np.sum(v**2) for k, v in blocks.items()}
    counts = {"n_" + k: np.count_nonzero(v > 1e-10) for k, v in blocks.items()}
    return costs, counts


def replay(data, name, options):
    if name.startswith("continued"):
        yield from replay_continued(data, name, options)
        return
    t, p, starts, q = data
    history = []
    fit = reconstruct(t, p, starts, q, on_iteration=lambda z, c: history.append((z, c)), **options)
    shape = penalties(fit, options)
    for k, (z, terms) in enumerate(history):
        # Recompute gauge costs via a separate forward call. Datum, weights
        # and rates stay fixed in this experiment.
        error = replace(fit, log_derivative=z).predict(t) - p
        per_well = 1000 * np.nansum(error**2, axis=0) / fit.pressure_divisor
        vector = z[PAIRS].ravel()
        turns = shape.evaluate(vector)["curvature"].reshape(6, -1)
        per_pair = np.sum(turns**2, axis=1)
        costs, counts = split_constraints(shape, vector)
        check = {
            "pressure": sum(per_well),
            "curvature": sum(per_pair),
            "slopes": costs["slopes"],
            "crossing": costs["crossing"],
            "late": costs["late_slope"] + costs["endpoint"],
        }
        for key, cost in check.items():
            np.testing.assert_allclose(cost, terms.get(key, 0.0), rtol=1e-8, atol=1e-13)

        def level(hour, curve=z[2, 0]):
            return 1000 * averaged_step(hour, shape.grids[2], curve, 0.0, power=20) - 1

        yield dict(
            case=name,
            update=k,
            objective=sum(terms.values()),
            pressure=terms["pressure"],
            curvature=terms["curvature"],
            constraint=sum(costs.values()),
            main=sum(per_pair[shape.is_main]),
            interference=sum(per_pair[~shape.is_main]),
            **{f"p{i + 1}": v for i, v in enumerate(per_well)},
            **dict(zip(["k" + pair for pair in NAMES], per_pair)),
            **costs,
            **counts,
            gamma=shape.effective_weight,
            hour_1psi=brentq(level, 0, 13200) if level(13200) >= 0 else None,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, data = next(inputs(args.pdf))
    rows = []
    for name, options in cases().items():
        run = list(replay(data, name, options))
        print(name, len(run) - 1, run[-1]["hour_1psi"], run[-1]["objective"], flush=True)
        rows.extend(run)
    write_csv(args.out / "fig336_replay.csv", rows)


if __name__ == "__main__":
    main()
