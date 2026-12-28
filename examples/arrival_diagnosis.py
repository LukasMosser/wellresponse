"""Why is the reconstructed well 1 to well 3 signal early?

The fitting experiments use only the observed joint histories. After each
fit we compare with the independent simulator. The last two checks use
known synthetic truth explicitly to separate sampling and cancellation.
"""

import numpy as np
from scipy.optimize import brentq

from wellresponse import MultiwellConstraints, averaged_step, fit_multiwell, pressure_weights
from wellresponse.forward import simulate

if __package__:
    from .constrained_three_wells import OUT, P0, buildup_pressures, lag_grid, write_csv
    from .imperial_three_wells import experiment, models
else:
    from constrained_three_wells import OUT, P0, buildup_pressures, lag_grid, write_csv
    from imperial_three_wells import experiment, models


def refit(
    t,
    p,
    s,
    q,
    *,
    normalization="drawdown",
    phi=1000.0,
    gamma=0.001,
    smoothing=0.01,
    crossing=True,
    slopes=True,
    late_start=17000.0,
    curvature="angle",
    log_floor=-70.0,
    ftol=1e-8,
):
    end = t[-1] - s[0]
    shape = MultiwellConstraints(
        lag_grid(1.0, end),
        late_start=late_start,
        interference_smoothness=smoothing,
        weight=gamma,
        crossing=crossing,
        slopes=slopes,
        curvature=curvature,
    )
    pw = pressure_weights(p, P0, normalization=normalization, weight=phi)
    return fit_multiwell(
        t,
        p,
        s,
        q,
        lag_grid(0.001, end),
        p0=P0,
        reciprocal=True,
        smoothness=0.001,
        pressure_weight=pw,
        constraints=shape,
        interference_power=20.0,
        derivative_bounds=(np.exp(log_floor), np.exp(70.0)),
        ftol=ftol,
        max_nfev=500,
    )


def thresholds(step, end):
    """Solve for crossing times on a continuous, nondecreasing unit step."""

    def crossing(level):
        if 1000 * step(end) < level:
            return None
        return brentq(lambda u: 1000 * step(u) - level, 0, end)

    return {
        "hour_0p1psi": crossing(0.1),
        "hour_1psi": crossing(1.0),
        "hour_10psi": crossing(10.0),
        "drop_1000h": 1000 * step(1000.0),
        "drop_2000h": 1000 * step(2000.0),
        "final_psi": 1000 * step(end),
    }


def compare(model, ref, end):
    def step(u):
        return averaged_step(
            u, model.grid_for(2, 0), model.log_derivative[2, 0], 0.0, power=model.power[2, 0]
        )

    lag = np.geomspace(0.001, end, 201)

    def error(estimate, truth):
        return 100 * np.linalg.norm(estimate - truth) / np.linalg.norm(truth)

    return dict(
        **thresholds(step, end),
        pressure_pct=error(step(lag), ref.step(lag)),
        derivative_pct=error(model.derivative_at(lag, 2, 0), ref.derivative(lag)),
        train_rmse=np.sqrt(np.nanmean(model.residuals**2)),
        rank=model.data_rank,
        parameters=model.parameter_count,
        nfev=model.nfev,
        **model.terms,
        warnings=" | ".join(model.warnings),
    )


def contributions(model, t, p, starts, q, links):
    """Attribute simultaneous drawdown error at gauge 3, in psi, to each source."""
    valid = np.isfinite(p[:, 2])
    t = t[valid]
    rows = []
    for j in range(3):
        # Keep the original production levels of this one source only.
        qj = np.zeros_like(q)
        qj[:, j] = q[:, j]
        actual = -simulate(t, starts, q[:, j], links[2][j])
        estimate = P0 - model.predict(t, starts, qj)[:, 2]
        rows.append(estimate - actual)
    joint = np.sum(rows, axis=0)
    np.testing.assert_allclose(joint, model.residuals[valid, 2], atol=1e-9)
    return [
        {
            "hour": u,
            "error_13": a,
            "error_23": b,
            "error_33": c,
            "joint": a + b + c,
            "if_13_exact": b + c,
        }
        for u, a, b, c in zip(t, *rows)
    ]


def main():
    t, p, starts, q = experiment()
    end = t[-1]
    links = models()
    ref = links[2][0]
    # This interpolation control replaces all fitted 1–3 knots by known
    # physics. A numerical floor only affects negligible early derivatives.
    grid = lag_grid(1.0, end)[:-2]
    z = np.log(np.maximum(ref.derivative(grid), np.exp(-70)))

    def sampled(u):
        return averaged_step(u, grid, z, 0.0, power=20.0)

    rows = [
        dict(case="forward", **thresholds(ref.step, end)),
        dict(case="forward_on_knots", **thresholds(sampled, end)),
    ]
    options = {
        "baseline": {},
        "low_floor": {"log_floor": -160.0},
        "normalized_slope": {"curvature": "normalized_slope"},
        "slope_low_floor": {"curvature": "normalized_slope", "log_floor": -160.0},
        # The software's iteration and stopping conventions are unknown.
        # These runs test SciPy cost-change sensitivity alone.
        "loose_ftol": {"ftol": 0.01},
        "slope_low_loose_ftol": {
            "curvature": "normalized_slope",
            "log_floor": -160.0,
            "ftol": 0.01,
        },
        "pooled_drawdown": {"normalization": "pooled_drawdown"},
        "centered": {"normalization": "centered"},
        "absolute_pressure_energy": {"normalization": "pressure"},
        "half_pressure": {"phi": 500.0},
        "slope_low_half_pressure": {
            "phi": 500.0,
            "curvature": "normalized_slope",
            "log_floor": -160.0,
        },
        "pressure_x10": {"phi": 10000.0},
        "pressure_div10": {"phi": 100.0},
        "gamma_x10": {"gamma": 0.01},
        "gamma_div10": {"gamma": 0.0001},
        "cross_smoothing_div10": {"smoothing": 0.001},
        "cross_smoothing_div100": {"smoothing": 0.0001},
        "no_crossing": {"crossing": False},
        "no_slope_limits": {"slopes": False},
        "no_late_line": {"late_start": None},
    }
    OUT.mkdir(exist_ok=True)
    for selection, obs in [("full", p), ("buildups", buildup_pressures(t, p, starts, q))]:
        for case, controls in options.items():
            row = {"case": case, "selection": selection}
            try:
                model = refit(t, obs, starts, q, **controls)
            except RuntimeError as exc:
                row.update(status=str(exc))
            else:
                row.update(status="ok", **compare(model, ref, end))
                if case == "baseline":
                    parts = contributions(model, t, obs, starts, q, links)
                    write_csv(OUT / f"arrival_components_{selection}.csv", parts)
            print(selection, case, row.get("hour_1psi"), row["status"], flush=True)
            rows.append(row)
    write_csv(OUT / "arrival_sensitivity.csv", rows)


if __name__ == "__main__":
    main()
