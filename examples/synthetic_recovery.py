"""Blind prediction on a new rate schedule with a known, continuous truth.

From the repository root run: uv run python examples/synthetic_recovery.py
Only NumPy and the installed wellresponse package are needed.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from wellresponse import fit

P0 = 3000.0
SIGMA_P = 0.20
SIGMA_Q = 30.0
ROUGHNESS_SCALE = 0.12
GRID = np.geomspace(0.001, 144.0, 31)
INTERIOR = np.geomspace(0.01, 70.0, 151)
FULL = np.geomspace(GRID[0], GRID[-1], 201)
STARTS = np.array([0.0, 16.0, 24.0, 44.0, 63.0, 90.0, 102.0])
RATES = np.array([600.0, 0.0, 800.0, 350.0, 0.0, 700.0, 0.0])
TEST_STARTS = np.array([0.0, 9.0, 39.0, 70.0])
TEST_RATES = np.array([450.0, 900.0, 0.0, 500.0])
FLOWING = RATES != 0
METHODS = ("fixed", "adjusted", "anchored", "exact_rates")
METRICS = (
    "train_rmse_psi",
    "new_schedule_rmse_psi",
    "derivative_rrmse_pct",
    "full_derivative_rrmse_pct",
    "rate_rmse_stb_d",
    "abs_p0_error_psi",
)


def unit_drawdown(lag):
    """Exact causal step in psi per STB/d. No solver interpolation is used."""
    u = np.maximum(lag, 0.0)
    return 0.04 * np.log1p(u / 0.08) + 0.03 * np.log1p(u / 30.0)


def derivative(u):
    return 0.04 * u / (u + 0.08) + 0.03 * u / (u + 30.0)


def experiment(starts, rates, end, samples):
    """Fresh equilibrium test. Superpose rate jumps on the closed form."""
    times = []
    for a, b in zip(starts, np.r_[starts[1:], end], strict=True):
        times.append(a)
        times.extend(a + np.geomspace(0.001, 0.99 * (b - a), samples))
    t = np.array([*times, end])
    pressure = np.full_like(t, P0)
    for start, change in zip(starts, np.diff(rates, prepend=0.0), strict=True):
        pressure -= change * unit_drawdown(t - start)
    return t, pressure


def rms(x):
    return np.sqrt(np.mean(x**2))


def invert(t, p, measured, method):
    supplied = measured.copy()
    weights = None
    if method == "exact_rates":
        supplied = RATES.copy()
    elif method in ("adjusted", "anchored"):
        weights = np.full_like(supplied, SIGMA_Q**-2)
        if method == "anchored":
            # A separately calibrated first flowing interval contributes
            # extra information. Its noise draw is deliberately discarded.
            supplied[0] = RATES[0]
            weights[0] = np.inf
    elif method != "fixed":
        raise ValueError(method)
    return fit(
        t,
        p,
        STARTS,
        supplied,
        GRID,
        p0=None,
        pressure_weight=SIGMA_P**-2,
        rate_weight=weights,
        penalty="curvature",
        smoothness=ROUGHNESS_SCALE**-2,
        duration=0.0,
        max_nfev=300,
    )


def estimate(model, lags):
    # Evaluate the fitted derivative on a separate, denser grid.
    return np.exp(np.interp(np.log(lags), np.log(model.grid), model.log_derivative))


def score(model, t_test, p_test, method, seed):
    prediction = model.predict(t_test, TEST_STARTS, TEST_RATES)
    d = estimate(model, INTERIOR)
    row = {
        "seed": seed,
        "method": method,
        "train_rmse_psi": rms(model.residuals),
        "new_schedule_rmse_psi": rms(prediction - p_test),
        "derivative_rrmse_pct": 100 * rms(d / derivative(INTERIOR) - 1.0),
        "full_derivative_rrmse_pct": 100 * rms(estimate(model, FULL) / derivative(FULL) - 1.0),
        "rate_rmse_stb_d": rms((model.rates - RATES)[FLOWING]),
        "abs_p0_error_psi": abs(model.p0 - P0),
        "pressure_rank": model.data_rank,
        "parameters": model.parameter_count,
        "nfev": model.nfev,
        "warnings": " | ".join(model.warnings),
    }
    if not np.isfinite([row[k] for k in METRICS]).all():
        raise RuntimeError(f"Nonfinite error for {method} at seed {seed}")
    return row


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def controls(t, pressure, t_test, p_test):
    """Same noiseless training record, correct rates versus a shared 20% bias."""
    baseline = invert(t, pressure, RATES, "fixed")
    biased = invert(t, pressure, 1.20 * RATES, "fixed")
    # Curvature annihilates constant offsets of z. The ambiguous fits must
    # agree on training pressures but disagree on physical derivative scale.
    np.testing.assert_allclose(biased.predicted, baseline.predicted, rtol=0, atol=1e-5)
    np.testing.assert_allclose(biased.derivative * 1.20, baseline.derivative, rtol=2e-5)
    return [
        score(baseline, t_test, p_test, "clean", "none"),
        score(biased, t_test, p_test, "meter_high_20pct", "none"),
    ]


def check_regression(control, rows, summary):
    """Broad checks for this specific response, sampling plan and noise model."""
    if control[0]["new_schedule_rmse_psi"] >= 0.01 or control[0]["derivative_rrmse_pct"] >= 0.5:
        raise AssertionError("Noiseless response recovery degraded")
    if control[1]["new_schedule_rmse_psi"] <= 15:
        raise AssertionError("Failure control did not expose the rate-scale ambiguity")
    for row in rows:
        if row["method"] == "adjusted" and row["pressure_rank"] >= row["parameters"]:
            raise AssertionError("Missing rate-scale null direction")
    if len(rows) == 100 * len(METHODS):
        upper = {r["method"]: r for r in summary if r["percentile"] == 95}
        for name, derivative_limit, prediction_limit in [
            ("adjusted", 10.0, 10.0),
            ("anchored", 4.0, 0.35),
        ]:
            row = upper[name]
            if (
                row["train_rmse_psi"] >= 0.25
                or row["derivative_rrmse_pct"] >= derivative_limit
                or row["new_schedule_rmse_psi"] >= prediction_limit
            ):
                raise AssertionError(f"95th-percentile recovery degraded for {name}")


def main(runs, out):
    t, pressure = experiment(STARTS, RATES, 144.0, 40)
    t_test, p_test = experiment(TEST_STARTS, TEST_RATES, 110.0, 50)
    control = controls(t, pressure, t_test, p_test)
    rows = []
    curves = {name: [] for name in METHODS}
    for seed in range(71574, 71574 + runs):
        rng = np.random.Generator(np.random.PCG64(seed))
        p = pressure + SIGMA_P * rng.standard_normal(t.size)
        q = RATES.copy()
        q[FLOWING] += SIGMA_Q * rng.standard_normal(FLOWING.sum())
        for name in METHODS:
            try:
                model = invert(t, p, q, name)
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f"Fit failed for {name} at seed {seed}") from exc
            rows.append(score(model, t_test, p_test, name, seed))
            curves[name].append(estimate(model, FULL))

    summary = []
    bands = []
    for name in METHODS:
        records = [r for r in rows if r["method"] == name]
        for p in (50, 95):
            summary.append(
                {
                    "method": name,
                    "seeds": runs,
                    "percentile": p,
                    **{k: np.percentile([r[k] for r in records], p) for k in METRICS},
                }
            )
        q05, q50, q95 = np.percentile(curves[name], [5, 50, 95], axis=0)
        for i, u in enumerate(FULL):
            bands.append(
                {
                    "method": name,
                    "lag_h": u,
                    "true_derivative": derivative(u),
                    "p05_derivative": q05[i],
                    "p50_derivative": q50[i],
                    "p95_derivative": q95[i],
                }
            )
    out.mkdir(exist_ok=True, parents=True)
    for file, data in (
        ("runs", rows),
        ("summary", summary),
        ("controls", control),
        ("curves", bands),
    ):
        write(out / f"synthetic_{file}.csv", data)
    print(f"{runs} paired trials, {len(t)} training and {len(t_test)} test observations")
    print("method           quantile  train psi   test psi   derivative %   rate STB/d")
    for row in [*control, *summary]:
        print(
            f"{row['method']:<17}{row.get('percentile', '-'):>6} "
            f"{row['train_rmse_psi']:>11.4f} {row['new_schedule_rmse_psi']:>10.4f} "
            f"{row['derivative_rrmse_pct']:>14.4f} {row['rate_rmse_stb_d']:>12.4f}"
        )
    check_regression(control, rows, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    opts = parser.parse_args()
    if opts.runs < 1:
        parser.error("--runs must be positive")
    main(opts.runs, opts.out)
