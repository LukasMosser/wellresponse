"""A production/injection pair with one common interference response.

The generator uses analytic solutions. Training pressures and new-schedule
pressures are generated separately. No derivative or validation pressure is
passed to fit_multiwell().
"""

from pathlib import Path

import numpy as np
from scipy.special import exp1

from wellresponse import fit_multiwell

DATUM = np.array([260.0, 268.0])
GRID = np.geomspace(0.03, 75.0, 19)
STARTS = np.arange(0.0, 75.0, 5.0)
RATES = np.array(
    [
        [40, 0],
        [0, -80],
        [65, -80],
        [55, 0],
        [55, -30],
        [0, -45],
        [70, 0],
        [0, 0],
        [45, -50],
        [45, -80],
        [75, 0],
        [20, 0],
        [20, -35],
        [0, -55],
        [50, 0],
    ],
    dtype=float,
)
FUTURE = np.array(
    [
        [0, -50],
        [0, 0],
        [60, -20],
        [60, -40],
        [10, -60],
        [70, -50],
        [40, 0],
        [0, -35],
        [50, 0],
        [35, -80],
        [30, -60],
        [0, 0],
        [60, 0],
        [0, -60],
        [0, 0],
    ],
    dtype=float,
)


def truth(lag, i, j, *, derivative=False):
    """Analytic dP/dln(t) or unit pressure. Units are bar per unit rate."""
    t = np.maximum(lag, 0.0)
    if i == j:
        a, b = [(0.12, 0.20), (0.10, 0.35)][i]
        return a * (t / (t + b) if derivative else np.log1p(t / b))
    x = np.divide(0.85, t, out=np.full_like(t, np.inf), where=t > 0)
    return 0.045 * (np.exp(-x) if derivative else exp1(x))


def pressures(t, rates):
    p = np.broadcast_to(DATUM, (len(t), 2)).copy()
    for i, j in np.ndindex(2, 2):
        jumps = np.diff(rates[:, j], prepend=0.0)
        p[:, i] -= truth(t[:, None] - STARTS, i, j) @ jumps
    return p


def experiment():
    t = (STARTS[:, None] + np.geomspace(0.015, 5.0, 29)).ravel()
    clean = pressures(t, RATES)
    rng = np.random.default_rng(614)
    measured = clean + rng.normal(0.0, 0.02, clean.shape)
    measured[::17, 0] = np.nan
    measured[4::11, 1] = np.nan
    # One independent meter observation per rate interval, shared across gauges.
    qm = RATES.copy()
    free = qm != 0
    free[0, 0] = False
    free[1, 1] = False
    qm[free] += rng.normal(0.0, 1.0, free.sum())
    weights = np.where(free, 0.02**2, np.inf)
    result = fit_multiwell(
        t, measured, STARTS, qm, GRID, rate_weight=weights, smoothness=0.003, reciprocal=True
    )
    validation = pressures(t, FUTURE)
    predicted = result.predict(t, STARTS, FUTURE)
    return result, t, measured, qm, predicted, validation


if __name__ == "__main__":
    fit, t, p, qm, ph, pv = experiment()
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)

    def rms(a):
        return np.sqrt(np.nanmean(a * a))

    print("Train RMSE [bar]", rms(fit.residuals))
    print("New schedule RMSE [bar]", rms(ph - pv))
    print("Input, recovered rate RMSE", rms(qm - RATES), rms(fit.rates - RATES))
    print("Fitted datum", fit.p0)
    print("Warnings", fit.warnings)
    rows = []
    for i, j in [(0, 0), (1, 1), (0, 1)]:
        d = truth(GRID, i, j, derivative=True)
        print(
            "Pair",
            i,
            j,
            "relative L2 derivative error",
            np.linalg.norm(fit.derivative[i, j] - d) / np.linalg.norm(d),
        )
        rows.extend(
            zip(
                [i] * len(GRID),
                [j] * len(GRID),
                GRID,
                d,
                fit.derivative[i, j],
                truth(GRID, i, j),
                fit.unit_pressure[i, j],
            )
        )
    np.savetxt(
        out / "pair_response.csv",
        rows,
        delimiter=",",
        fmt="%.12g",
        comments="",
        header="gauge,source,lag,true_derivative,fit_derivative,true_step,fit_step",
    )
    np.savetxt(
        out / "pair_prediction.csv",
        np.column_stack([t, pv, ph]),
        delimiter=",",
        fmt="%.12g",
        comments="",
        header="time,true_producer_bar,true_injector_bar,pred_producer_bar,pred_injector_bar",
    )
