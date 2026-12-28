"""Daily pressure holdout on Volve, with a separate known-response control."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import exp1

from wellresponse import fit_multiwell

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "volve"))
from audit import CUT, DAY, END, START, load, windows
from baseline import WELLS, features, forecast

PRE = 128
DATES = pd.date_range(START, END)
N = int((DATES <= CUT).sum())
CUTOFF = PRE + N
TOTAL = PRE + len(DATES)
STARTS = np.arange(TOTAL, dtype=float)
TIMES = STARTS[PRE:] + 1.0
GRID = np.geomspace(0.5, TOTAL, 10)
SMOOTHNESS = 25.0  # Fixed for all receivers, source counts and synthetic controls.
LOWER, UPPER = 1e-12, 0.1
FTOL = 1e-7


def inputs(df):
    """Use signed volumes per calendar day, without dividing by reported uptime."""
    days = pd.date_range(START - PRE * DAY, END)
    rows = df.loc[df.date.between(days[0], END)]
    q = rows.volume.where(rows.kind == "production", -rows.volume)
    rates = rows.assign(q=q).pivot(index="date", columns="well", values="q").reindex(days)
    if rates.shape != (TOTAL, 7) or not np.isfinite(rates.values).all():
        raise ValueError("Expected seven complete rate schedules including prehistory")
    pressure = rows.pressure.where(rows.screen)
    gauges = rows.assign(p=pressure).pivot(index="date", columns="well", values="p")
    return rates, gauges.loc[DATES, WELLS]


def estimate(q, train, own, connected=None, cap=UPPER):
    """Restrict pressure and rate inputs to the cutoff. Predict with recorded later rates."""
    model = fit_multiwell(
        TIMES[:N],
        train[:, None],
        STARTS[:CUTOFF],
        q[:CUTOFF],
        GRID,
        receiver_sources=[own],
        smoothness=SMOOTHNESS,
        duration=1.0,
        connected=connected,
        ftol=FTOL,
        derivative_bounds=(LOWER, cap),
        max_nfev=2000,
    )
    pred = model.predict(TIMES, STARTS, q, duration=1.0)[:, 0]
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite fitted pressures")
    # Extending the rate schedule cannot change an earlier prediction.
    np.testing.assert_allclose(pred[:N], model.predicted[:, 0], rtol=1e-8, atol=1e-7)
    return model, pred


def metrics(err):
    return {
        "days": err.size,
        "bias_bar": err.mean(),
        "mae_bar": np.abs(err).mean(),
        "rmse_bar": np.sqrt(np.mean(err**2)),
    }


def diagnostics(fit, residual, cap=UPPER):
    z = fit.log_derivative
    active = z[np.isfinite(z)]
    return {
        "smoothness": SMOOTHNESS,
        "ftol": FTOL,
        "lower": LOWER,
        "upper": cap,
        "lower_hits": np.count_nonzero(active <= np.log(LOWER) + 1e-4),
        "upper_hits": np.count_nonzero(active >= np.log(cap) - 1e-4),
        "nfev": fit.nfev,
        "objective": fit.objective,
        "optimality": fit.optimality,
        "termination": fit.termination,
        "data_rank": fit.data_rank,
        "parameter_count": fit.parameter_count,
        "train_mae_bar": np.nanmean(np.abs(residual)),
        "warnings": " | ".join(fit.warnings),
    }


def field(df, rates, gauges):
    fits, scores = [], []
    q = rates.to_numpy()
    ridge = [features(column) for column in q.T]
    for well in WELLS:
        own = rates.columns.get_loc(well)
        train = gauges[well].iloc[:N].to_numpy(copy=True)
        predictions = {"persistence": np.full(len(DATES) - N, train[-1])}
        for name, x in [("ridge_own", ridge[own]), ("ridge_seven", np.hstack(ridge))]:
            predictions[name], _ = forecast(
                x, np.pad(train, (0, len(x) - N), constant_values=np.nan), N
            )
        for cap, suffix in [(UPPER, ""), (UPPER / 2, "_half_cap"), (UPPER * 2, "_double_cap")]:
            for label, schedule, receiver in [
                ("positive_own", q[:, [own]], 0),
                ("positive_seven", q, own),
            ]:
                name = label + suffix
                print(f"Fitting {well} with {name}", flush=True)
                fit, pred = estimate(schedule, train, receiver, cap=cap)
                predictions[name] = pred[N:]
                fits.append(dict(well=well, model=name, **diagnostics(fit, pred[:N] - train, cap)))

        # Only now read the evaluation pressures and form event masks.
        target = gauges[well].iloc[N:].to_numpy()
        if not np.isfinite(target).all():
            raise ValueError(f"Incomplete test pressures for {well}")
        periods = [("all", CUT + DAY, END)]
        periods.extend(
            ("shut_in", row["start"], row["end"])
            for row in windows(df.loc[df.well == well])
            if row["split"] == "test"
        )
        for selection, begin, end in periods:
            mask = (DATES[N:] >= begin) & (DATES[N:] <= end)
            for name, pred in predictions.items():
                scores.append(
                    dict(
                        well=well,
                        selection=selection,
                        start=begin,
                        end=end,
                        model=name,
                        **metrics((pred - target)[mask]),
                    )
                )
    return pd.DataFrame(scores), pd.DataFrame(fits)


def summary(scores):
    """Pool over well-days. Squared errors must be averaged before taking a root."""
    result = []
    for (selection, model), group in scores.groupby(["selection", "model"]):
        w = group.days / group.days.sum()
        result.append(
            {
                "selection": selection,
                "model": model,
                "days": group.days.sum(),
                "bias_bar": w @ group.bias_bar,
                "mae_bar": w @ group.mae_bar,
                "rmse_bar": np.sqrt(w @ group.rmse_bar.pow(2)),
            }
        )
    return pd.DataFrame(result)


def synthetic_truth(rates):
    """Independent analytic step integrals. Return daily pressure and exact node targets."""
    t = np.arange(1, TOTAL + 1, dtype=float)
    y = np.full(TOTAL, 345.0)
    step = np.zeros((rates.shape[1], len(GRID)))
    derivative = np.zeros_like(step)
    for j, well in enumerate(rates):
        own = well == "15/9-F-1 C"
        if own:
            a, tau = 0.012, 0.5
            integral = a * ((t + tau) * np.log1p(t / tau) - t)
            step[j] = a * np.log1p(GRID / tau)
            derivative[j] = a * GRID / (GRID + tau)
        elif well in ("15/9-F-11", "15/9-F-4"):
            a, tau = (0.0025, 8.0) if well == "15/9-F-11" else (0.0015, 4.0)
            integral = a * ((t + tau) * exp1(tau / t) - t * np.exp(-tau / t))
            step[j] = a * exp1(tau / GRID)
            derivative[j] = a * np.exp(-tau / GRID)
        else:
            continue

        def unit_step(x, a=a, tau=tau, own=own):
            return a * (np.log1p(x / tau) if own else exp1(tau / x))

        # Check the analytic primitive against direct quadrature at several lags.
        for end in (1, 2, 30, CUTOFF, TOTAL):
            mean, _ = quad(unit_step, end - 1, end)
            previous = integral[end - 2] if end > 1 else 0.0
            np.testing.assert_allclose(integral[end - 1] - previous, mean, atol=1e-12, rtol=1e-10)

        # A step change on day s contributes the mean of G over that day's lag range.
        changes = np.diff(rates[well].to_numpy(), prepend=0.0)
        means = np.diff(integral, prepend=0.0)
        y -= np.convolve(changes, means)[:TOTAL]
    return y[PRE:], step, derivative


def synthetic(rates):
    y, step, derivative = synthetic_truth(rates)
    active = derivative.max(axis=1) > 0
    own = rates.columns.get_loc("15/9-F-1 C")
    inside = (GRID >= 1) & (GRID <= 128)
    cases, pairs = [], []
    for name, graph in [("seven_unknown", None), ("known_links", active[None, :])]:
        print(f"Fitting synthetic {name}", flush=True)
        fit, pred = estimate(rates.to_numpy(), y[:N], own, graph)
        cases.append(
            dict(model=name, **metrics(pred[N:] - y[N:]), **diagnostics(fit, pred[:N] - y[:N]))
        )
        for j, well in enumerate(rates):
            ref = derivative[j, inside]
            recovered = fit.derivative[0, j, inside]
            pairs.append(
                {
                    "model": name,
                    "source": well,
                    "connected": active[j],
                    "derivative_peak_true": ref.max(),
                    "derivative_peak_fit": recovered.max(),
                    "derivative_mae": np.mean(np.abs(ref - recovered)),
                    "step_mae": np.mean(np.abs(step[j, inside] - fit.unit_pressure[0, j, inside])),
                }
            )
    return pd.DataFrame(cases), pd.DataFrame(pairs)


def main(workbook):
    df = load(workbook)
    rates, gauges = inputs(df)
    scores, fits = field(df, rates, gauges)
    pooled = summary(scores)
    control, pairs = synthetic(rates)
    tables = {
        "scores": scores,
        "summary": pooled,
        "fits": fits,
        "synthetic": control,
        "pairs": pairs,
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(
            out / f"volve_{name}.csv", index=False, float_format="%.9g", date_format="%Y-%m-%d"
        )
    print(pooled.to_string(index=False))
    print(control.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    main(parser.parse_args().workbook)
