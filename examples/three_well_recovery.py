"""Can simultaneous histories predict one-well-at-a-time production?"""

import csv

import numpy as np

from wellresponse import fit_multiwell
from wellresponse.forward import simulate

if __package__:
    from .imperial_three_wells import OUT, experiment, models
else:
    from imperial_three_wells import OUT, experiment, models


def recover(t, p, s, q, *, bounds=None):
    # Fixed reported pressure datum and rate levels. No reservoir properties
    # or simulator responses are passed into the inverse problem.
    return fit_multiwell(
        t,
        p,
        s,
        q,
        np.geomspace(0.001, t[-1], 24),
        p0=5000.0,
        reciprocal=True,
        smoothness=1.0,
        ftol=1.0e-7,
        derivative_bounds=bounds,
        max_nfev=450,
    )


def holdouts(m, curves=None, *, horizon=None):
    """Score six reciprocal pairs, once each, with one source at 1000 STB/d."""
    links = models()
    # An extended grid may encode late-time assumptions past the test.
    # Use the measured horizon for both constrained and ordinary fits.
    t = np.geomspace(0.001, m.grid[-1] if horizon is None else horizon, 201)
    for j in range(3):
        q = 1000.0 * np.eye(3)[j : j + 1]
        predicted = m.predict(t, [0.0], q)
        target = simulate(t, [0.0], q, links, p0=5000.0)
        for i in range(j, 3):
            error = predicted[:, i] - target[:, i]
            truth = links[i][j].derivative(t)
            est = m.derivative_at(t, i, j)
            if curves is not None:
                curves.append(
                    np.column_stack(
                        [
                            np.full_like(t, 10 * (j + 1) + (i + 1)),
                            t,
                            target[:, i],
                            predicted[:, i],
                            truth,
                            est,
                        ]
                    )
                )
            yield {
                "pair": f"{j + 1}{i + 1}",
                "rmse_psi": np.sqrt(np.mean(error**2)),
                "max_psi": np.max(abs(error)),
                "prediction_pct": 100 * np.linalg.norm(error) / np.linalg.norm(5000 - target[:, i]),
                "derivative_pct": 100 * np.linalg.norm(est - truth) / np.linalg.norm(truth),
                "last_derivative_ratio": est[-1] / truth[-1],
            }


def main():
    training = experiment()
    rows = []
    OUT.mkdir(exist_ok=True)
    for label, limit in [("bounded", (1e-12, 10.0)), ("unbounded", None)]:
        model = recover(*training, bounds=limit)
        diagnostic = {
            "fit": label,
            "train_rmse_psi": np.nanmean(model.residuals**2) ** 0.5,
            "rank": model.data_rank,
            "params": model.parameter_count,
            "nfev": model.nfev,
            "warnings": " | ".join(model.warnings),
        }
        print(diagnostic)
        curves = []
        rows.extend({**diagnostic, **r} for r in holdouts(model, curves))
        if limit is not None:
            np.savetxt(
                OUT / "three_wells_isolated.csv",
                np.vstack(curves),
                delimiter=",",
                header="pair,hour,true_psia,predicted_psia,D_true,D_estimated",
                comments="",
                fmt="%.15g",
            )
            np.savetxt(
                OUT / "three_wells_fitted.csv",
                np.column_stack([training[0], training[1], model.predicted]),
                delimiter=",",
                header="hour,p1,p2,p3,fit1,fit2,fit3",
                comments="",
                fmt="%.15g",
            )
    with (OUT / "three_wells_holdout.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["pair"], float(r["derivative_pct"]), float(r["prediction_pct"]))


if __name__ == "__main__":
    main()
