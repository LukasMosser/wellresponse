"""Razminia section 3.2.1, tested on the original v0.2 three-well experiment.

The fitting function sees pressure, rate history and the known 5,000 psi
datum only. Reference steps and derivatives enter after optimization.
Run this file from the source checkout to reproduce results/constrained_*.csv.
"""

import csv
from pathlib import Path

import numpy as np

from wellresponse import MultiwellConstraints, fit_multiwell, pressure_weights
from wellresponse.weights import buildup_pressures

if __package__:
    from .imperial_three_wells import OUT, experiment
    from .three_well_recovery import holdouts
else:
    from imperial_three_wells import OUT, experiment
    from three_well_recovery import holdouts

P0 = 5000.0
LATE_START = 17000.0


def lag_grid(first, horizon):
    """30 sampled-range nodes and two nodes for the closed-reservoir tail."""
    return np.r_[np.geomspace(first, horizon, 30), LATE_START, 100 * horizon]


def recover(
    t,
    pressure,
    starts,
    rates,
    *,
    weight=0.001,
    late=True,
    crossing=True,
    interference_smoothness=0.01,
    relative_pressure=True,
):
    """Table 3.1 with the oil-example overrides on p. 65 of the thesis.

    This implementation normalizes each gauge's pressure sum of squares
    by its observed drawdown energy. The thesis does not specify scaling.
    Set relative_pressure=False to apply phi directly to errors in psi.
    """
    horizon = t[-1] - starts[0]
    pressure_weight = pressure_weights(
        pressure, P0, weight=1000.0, normalization="drawdown" if relative_pressure else "none"
    )

    shape = MultiwellConstraints(
        interference_grid=lag_grid(1.0, horizon),
        interference_smoothness=interference_smoothness,
        late_start=LATE_START if late else None,
        late_slope=1.0,
        crossing=crossing,
        weight=weight,
    )
    return fit_multiwell(
        t,
        pressure,
        starts,
        rates,
        lag_grid(0.001, horizon),
        p0=P0,
        reciprocal=True,
        interference_power=20.0,
        pressure_weight=pressure_weight,
        smoothness=0.001,
        constraints=shape,
        ftol=1e-8,
        max_nfev=500,
    )


def write_csv(path: Path, rows):
    with path.open("w", newline="") as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    # The same pressure matrix, schedules and isolated tests as the old
    # benchmark. The second mask follows the buildup selection in the thesis.
    t, p, starts, rates = experiment()
    selections = {"full": p, "buildups": buildup_pressures(t, p, starts, rates)}
    settings = {
        "constrained": {},
        "no_shape": {"weight": 0.0},
        "no_late_line": {"late": False},
        "no_crossing_penalty": {"crossing": False},
        "table_3_1_smoothing": {"interference_smoothness": 0.001},
        "unscaled_pressure": {"relative_pressure": False},
    }
    scores, diagnostics, curves = [], [], []
    for selection, pressures in selections.items():
        for name, options in settings.items():
            label = {"selection": selection, "fit": name}
            count = int(np.isfinite(pressures).sum())
            try:
                m = recover(t, pressures, starts, rates, **options)
            except RuntimeError as error:
                # An exhausted budget is part of the result.
                diagnostics.append(dict(**label, readings=count, status=str(error)))
                print(selection, name, str(error), flush=True)
                continue
            rms = np.sqrt(np.nanmean(m.residuals**2))
            diagnostics.append(
                dict(
                    **label,
                    readings=count,
                    status="ok",
                    rmse_psi=rms,
                    rank=m.data_rank,
                    parameters=m.parameter_count,
                    nfev=m.nfev,
                    optimality=m.optimality,
                    objective=m.objective,
                    **m.terms,
                    warnings=" | ".join(m.warnings),
                )
            )

            isolated = []
            for row in holdouts(m, isolated, horizon=t[-1] - starts[0]):
                scores.append({**label, **row})
                if row["pair"] == "13":
                    print(
                        selection,
                        name,
                        f"1 to 3 pressure {row['prediction_pct']:.2f}%, "
                        f"derivative {row['derivative_pct']:.2f}%",
                        flush=True,
                    )
            for pair, hour, ref, pred, d_true, d_fit in np.vstack(isolated):
                curves.append(
                    dict(
                        **label,
                        pair=int(pair),
                        hour=hour,
                        true_psia=ref,
                        predicted_psia=pred,
                        D_true=d_true,
                        D_estimated=d_fit,
                    )
                )
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "constrained_diagnostics.csv", diagnostics)
    write_csv(OUT / "constrained_holdout.csv", scores)
    write_csv(OUT / "constrained_curves.csv", curves)


if __name__ == "__main__":
    main()
