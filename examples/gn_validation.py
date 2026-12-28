"""Check the diagnostic solver on independent three-well synthetic data.

No PDF, digitized objective values or deconvolved reference curves are read.
Use only own-well buildups for fitting. Test withheld flowing pressures and
a new experiment with only well 1 producing. Check the inverse integral by
separate numerical quadrature and direct superposition of signed rate jumps.
"""

import argparse
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, least_squares

from wellresponse import averaged_step
from wellresponse.gauss_newton import iterate
from wellresponse.weights import buildup_pressures

if __package__:
    from .fig336_gn import OUT, counts, problem, slope_metric, write
    from .imperial_three_wells import experiment, models
else:
    from fig336_gn import OUT, counts, problem, slope_metric, write
    from imperial_three_wells import experiment, models


def quadrature(lag, knots, z, power):
    """Integrate exp(z) cell by cell in log time with 24-point Gauss quadrature."""
    tau = np.log(knots)
    nodes, weights = leggauss(24)

    def integral(left, right):
        half = (right - left) / 2
        points = (right + left)[..., None] / 2 + half[..., None] * nodes
        return half * (np.exp(np.interp(points, tau, z)) @ weights)

    startup = np.exp(z[0]) / power
    prefix = startup + np.r_[0, np.cumsum(integral(tau[:-1], tau[1:]))]
    # All evaluation lags are inside the model's terminal knot.
    x = np.log(np.maximum(lag, knots[0]))
    if np.any(x > tau[-1]):
        raise ValueError("Lag beyond the synthetic validation grid")
    cell = np.searchsorted(tau, x, side="right") - 1
    pressure = prefix[cell] + integral(tau[cell], x)
    return np.where(lag <= knots[0], startup * np.clip(lag / knots[0], 0, 1) ** power, pressure)


def reconvolve(f, z, t, starts, rates):
    """Dense, direct rate superposition without the inverse solver's lag maps."""
    lag = t[:, None] - starts
    jumps = np.diff(rates, axis=0, prepend=0)
    predicted = np.full((len(t), 3), 5000.0)
    for pair, grid in f.grid.items():
        i, j = [int(char) - 1 for char in pair]
        unit = quadrature(lag, grid, z[f.cols[pair]], 1 if i == j else 20)
        predicted[:, i] -= unit @ jumps[:, j]
        if i != j:
            predicted[:, j] -= unit @ jumps[:, i]
    return predicted


def candidates(f):
    """Use one common initial vector, grid, weights and data mask for all fits."""
    fun = f.evaluate

    def jac(z):
        return f.evaluate(z, True)

    configurations = {
        "halving": {"method": "halve"},
        "structured": {"method": "lm", "metric": "structured", "damping": 100},
        "increments": {
            "method": "lm",
            "metric": slope_metric(f),
            "damping": 256,
            "decrease": 8,
            "frozen": True,
        },
    }
    for name, options in configurations.items():
        # Keep the thesis checkpoint separate from the solver agreement test.
        states = iterate(fun, jac, f.initial, max_steps=800, n_pressure=counts(f), **options)
        previous_loss = np.inf
        for step, current in enumerate(states):
            if current.objective >= previous_loss:
                raise AssertionError("Solver accepted an uphill step")
            previous_loss = current.objective
            if step == 50:
                yield name + "_50", current.x, step, "checkpoint"
        end = "budget" if step == 800 else "no_descent"
        yield name, current.x, step, end
    # An independent optimizer on the same residual. Give it a separate
    # convergence budget to distinguish an unfinished run from a model error.
    fit = least_squares(
        fun,
        f.initial,
        jac=jac,
        method="trf",
        bounds=(-160, 70),
        max_nfev=1000,
        ftol=1e-8,
        xtol=1e-12,
        gtol=1e-10,
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    yield "scipy_trf", fit.x, fit.njev - 1, f"scipy_status_{fit.status}"


def rmse(x):
    return np.sqrt(np.mean(x * x))


def percent(fitted, truth):
    return 100 * np.linalg.norm(fitted - truth) / np.linalg.norm(truth)


def validation():
    t, p, s, q = experiment()
    training = buildup_pressures(t, p, s, q)
    used = np.isfinite(training)
    withheld = np.isfinite(p) & ~used & (t[:, None] > 0)
    f = problem((t, training, s, q))
    truth = models()[2][0]
    lag = np.geomspace(400, 13200, 201)
    grid = f.grid["13"]
    arrival = brentq(lambda h: 1000 * truth.step(h) - 1, 1, 13200)
    u_true, d_true = truth.step(lag), truth.derivative(lag)
    for name, z, steps, stop in candidates(f):
        predicted = reconvolve(f, z, t, s, q)
        # f.pressure reports observation minus prediction at fitted readings.
        direct = np.concatenate([(p - predicted)[used[:, i], i] for i in range(3)])
        internal = np.concatenate(list(f.pressure(z, False).values()))
        max_diff = np.max(abs(direct - internal))
        np.testing.assert_allclose(internal, direct, atol=1e-8, rtol=0)
        curve = z[f.cols["13"]]
        u = quadrature(lag, grid, curve, 20)
        np.testing.assert_allclose(
            u, averaged_step(lag, grid, curve, 0, power=20), atol=1e-12, rtol=1e-10
        )
        d = np.exp(np.interp(np.log(lag), np.log(grid), curve))

        def drop(h, values=curve):
            return 1000 * averaged_step(h, grid, values, 0, power=20) - 1

        hour = brentq(drop, 0, 13200) if drop(13200) >= 0 else None
        r = f.evaluate(z)
        metrics = {
            "case": name,
            "updates": steps,
            "stop": stop,
            "train_n": used.sum(),
            "withheld_n": withheld.sum(),
            "objective": r @ r,
            "gradient_inf_half_objective": np.linalg.norm(f.evaluate(z, True).T @ r, np.inf),
            "max_reconvolution_difference_psi": max_diff,
            "train_rmse_psi": rmse(direct),
            "withheld_rmse_psi": rmse((predicted - p)[withheld]),
            "step13_error_pct": percent(u, u_true),
            "derivative13_error_pct": percent(d, d_true),
            "true_1psi_h": arrival,
            "predicted_1psi_h": hour,
        }
        curves = [
            {
                "case": name,
                "lag_h": t0,
                "true_psi": 1000 * p0,
                "fitted_psi": 1000 * p1,
                "true_derivative_psi": 1000 * d0,
                "fitted_derivative_psi": 1000 * d1,
            }
            for t0, p0, p1, d0, d1 in zip(lag, u_true, u, d_true, d, strict=True)
        ]
        yield metrics, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    results, curves = [], []
    for row, holdout in validation():
        results.append(row)
        curves.extend(holdout)
        print(row["case"], row["stop"], row["step13_error_pct"], row["predicted_1psi_h"])
    write(folder / "gn_validation.csv", results)
    write(folder / "gn_holdout.csv", curves)


if __name__ == "__main__":
    main()
