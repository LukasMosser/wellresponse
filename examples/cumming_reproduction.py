"""Reconstruct the three-well experiment and test a slope-change interpretation.

The inverse calculation sees ONLY the measured pressures, signed schedule
and the settings below. The plotted derivatives enter the scoring functions
after fitting. See docs/cumming.md for how the settings were obtained.
"""

import argparse
from pathlib import Path

import numpy as np
import pdfplumber

from wellresponse import MultiwellConstraints, averaged_step, fit_multiwell, pressure_weights
from wellresponse.weights import buildup_pressures

if __package__:
    from .arrival_diagnosis import thresholds
    from .constrained_three_wells import OUT, P0, write_csv
    from .imperial_three_wells import experiment, models
    from .thesis_curves import PDF, drop_time, read_paths
    from .thesis_pressure import unit_response
    from .thesis_refit import observations
else:
    from arrival_diagnosis import thresholds
    from constrained_three_wells import OUT, P0, write_csv
    from imperial_three_wells import experiment, models
    from thesis_curves import PDF, drop_time, read_paths
    from thesis_pressure import unit_response
    from thesis_refit import observations


def reconstruct(
    t,
    p,
    starts,
    rates,
    *,
    a=1.1e-4,
    b=1.2e-5,
    phi=1000.0,
    initial="plateau",
    by_pair=True,
    curvature="slope_change",
    floor=-160.0,
    on_iteration=None,
    pressure_target=None,
    line_source_time=None,
    line_source_level=None,
    shape=None,
    max_nfev=500,
    tail_segments=1,
    tail_factor=100.0,
):
    """Here a and b weight squared turns per DISTINCT self and cross curve."""

    def grid(first):
        end = t.max() - starts[0]
        tail = np.geomspace(17000.0, tail_factor * end, tail_segments + 1)
        return np.r_[np.geomspace(first, end, 30), tail]

    options = {
        "late_start": 17000.0,
        "weight": 0.001,
        "curvature": curvature,
        "history_nodes": 30 if by_pair else None,
        # A.43 sums over ordered pairs. The solver doubles this weight.
        "interference_smoothness": b / 2,
    }
    spec = MultiwellConstraints(grid(1.0), **(options | (shape or {})))
    weights = (
        phi
        if pressure_target is not None
        else pressure_weights(p, P0, normalization="drawdown", weight=phi)
    )
    return fit_multiwell(
        t,
        p,
        starts,
        rates,
        grid(0.001),
        p0=P0,
        reciprocal=True,
        initial=initial,
        smoothness=a,
        constraints=spec,
        interference_power=20.0,
        pressure_weight=weights,
        pressure_target=pressure_target,
        line_source_time=line_source_time,
        line_source_level=line_source_level,
        derivative_bounds=np.exp([floor, 70.0]),
        ftol=1e-8,
        max_nfev=max_nfev,
        on_iteration=on_iteration,
    )


def variants():
    # Hold the main reconstruction fixed while testing identifiable assumptions.
    return {
        "transfer": {},
        "old_seed": {"initial": None},
        "common_grid": {"by_pair": False},
        "pressure_half": {"phi": 500.0},
        "pressure_single_scale": {"phi": 4500.0},
        "old_floor": {"floor": -70.0},
        "intermediate_floor": {"floor": -120.0},
        "angle_same_scale": {"curvature": "angle"},
        "lower_self_only": {"a": 2e-5},
        "five_pixels": {"b": 1.3e-5},
        "six_pixels": {"b": 1.6e-5},
        "seven_pixels": {"b": 1.8e-5},
        "multiwell_scale": {"a": 2e-5, "b": 1.6e-5, "phi": 500.0},
        "raw_printed": {"a": 0.001, "b": 0.02},
        "frobenius": {"a": 0.001, "b": 0.02, "curvature": "normalized_slope"},
        "angle": {"a": 0.001, "b": 0.02, "curvature": "angle"},
    }


def isolated(model, i=2, j=0):
    def step(t):
        return averaged_step(
            t, model.grid_for(i, j), model.log_derivative[i, j], 0.0, power=model.power[i, j]
        )

    return step


def relative_error(fitted, truth):
    return 100 * np.linalg.norm(fitted - truth) / np.linalg.norm(truth)


def score(model, ref, lag, i=2, j=0):
    """Compare at identical log-spaced lags, including the weak early signal."""
    x, y = ref
    d = 10 ** np.interp(np.log10(lag), x, y)
    u = unit_response(lag, ref, 1.0 if i == j else 7.0)
    dhat = model.derivative_at(lag, i, j)
    uhat = isolated(model, i, j)(lag)
    return {
        "pressure_pct": relative_error(uhat, u),
        "derivative_pct": relative_error(dhat, d),
        "log10_derivative_rms": np.sqrt(np.mean(np.log10(dhat / d) ** 2)),
    }


def compare(model, t, p, ref, simulator=None):
    """Separate agreement with the plotted inverse result from physical accuracy."""
    lag = np.geomspace(400.0, 13200.0, 201)
    step = isolated(model)
    timing = thresholds(step, 13200.0)
    cost = model.penalty_residuals["curvature"].reshape(6, -1)
    out = dict(
        **timing,
        **score(model, ref, lag),
        derivative_1000h=model.derivative_at(1000.0, 2, 0),
        derivative_7000h=model.derivative_at(7000.0, 2, 0),
        train_rmse_psi=np.sqrt(np.nanmean(model.residuals**2)),
        objective=model.objective,
        **model.terms,
        self_cost=np.sum(cost[[0, 3, 5]] ** 2),
        cross_cost=np.sum(cost[[1, 2, 4]] ** 2),
        pressure_fraction=model.terms["pressure"] / model.objective,
        nfev=model.nfev,
        rank=model.data_rank,
        parameters=model.parameter_count,
        optimality=model.optimality,
        first_log_d=model.log_derivative[2, 0, 0],
        readings=np.isfinite(p).sum(),
        warnings=" | ".join(model.warnings),
    )
    if simulator is not None:
        full = np.geomspace(0.001, t.max(), 201)
        out.update(
            true_pressure_pct=relative_error(step(full), simulator.step(full)),
            true_derivative_pct=relative_error(
                model.derivative_at(full, 2, 0), simulator.derivative(full)
            ),
        )
    return out


def inputs(pdf):
    with pdfplumber.open(pdf, pages=[64, 70, 71]) as doc:
        yield "thesis", observations({p.page_number: p for p in doc.pages})
    t, p, s, q = experiment()
    yield "synthetic_buildups", (t, buildup_pressures(t, p, s, q), s, q)
    yield "synthetic_full", (t, p, s, q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {(pair, style): (x, y) for pair, style, _, x, y in read_paths(args.pdf)}
    ref = paths["13", "solid"]
    # Export sparse engineering landmarks. Read the original vector graphics only locally.
    lags = np.array(
        [
            400.0,
            600.0,
            800.0,
            1000.0,
            1500.0,
            1859.0,
            2000.0,
            2649.0,
            3000.0,
            4000.0,
            5000.0,
            6000.0,
            7000.0,
            8000.0,
            10000.0,
            12000.0,
            13200.0,
        ]
    )
    points = [{"hour": u} for u in lags]
    for style in ("solid", "dashed"):
        xy = paths["13", style]
        for row, d, u in zip(
            points,
            10 ** np.interp(np.log10(lags), *xy),
            1000 * unit_response(lags, xy, 7.0),
            strict=True,
        ):
            visible = row["hour"] >= 10 ** xy[0][0]
            row[style + "_D"] = d if visible else None
            row[style + "_psi"] = u if visible else None
        print(
            style, "0.1, 1 and 10 psi times", *[float(drop_time(*xy, v)) for v in [0.1, 1.0, 10.0]]
        )
    results, pairs, knots = [], [], []
    for label, (t, p, s, q) in inputs(args.pdf):
        simulator = None if label == "thesis" else models()[2][0]
        for case, options in variants().items():
            if label != "thesis" and case not in ("transfer", "six_pixels", "multiwell_scale"):
                continue
            row = {"data": label, "case": case}
            try:
                fit = reconstruct(t, p, s, q, **options)
            except RuntimeError as exc:
                row["status"] = str(exc)
            else:
                row.update(status="ok", **compare(fit, t, p, ref, simulator))
                if case == "transfer":
                    for r, d, u in zip(
                        points,
                        fit.derivative_at(lags, 2, 0),
                        1000 * isolated(fit)(lags),
                        strict=True,
                    ):
                        r[label + "_D"] = d
                        r[label + "_psi"] = u
                    for i, j in zip(*np.triu_indices(3)):
                        pair = f"{i + 1}{j + 1}"
                        xy = paths[pair, "solid"]
                        lag = np.geomspace(max(10 ** xy[0][0], 0.001), 13200.0, 201)
                        pairs.append(
                            dict(data=label, pair=pair, first=lag[0], **score(fit, xy, lag, i, j))
                        )
                        for k, u in enumerate(fit.grid_for(i, j)):
                            knots.append(
                                {
                                    "data": label,
                                    "pair": pair,
                                    "hour": u,
                                    "initial": fit.initial_derivative[i, j, k],
                                    "derivative": fit.derivative[i, j, k],
                                    "pressure": fit.unit_pressure[i, j, k],
                                    "tail": int(k >= 30),
                                }
                            )
            results.append(row)
            print(
                label,
                case,
                row["status"],
                row.get("hour_1psi"),
                row.get("pressure_pct"),
                row.get("derivative_pct"),
                flush=True,
            )
    for suffix, rows in [
        ("fits", results),
        ("pairs", pairs),
        ("landmarks", points),
        ("knots", knots),
    ]:
        write_csv(args.out / f"cumming_{suffix}.csv", rows)


if __name__ == "__main__":
    main()
