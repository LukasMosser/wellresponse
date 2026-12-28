"""Positive recovery control, quadrature oracle and validation against independent physics."""

import numpy as np
import pytest

from examples.fig336_compare import OUT, matrix, read
from examples.fig336_continued import PAIRS
from examples.gn_validation import quadrature
from wellresponse.gauss_newton import iterate
from wellresponse.response import _response


@pytest.mark.parametrize("method", ["halve", "lm"])
def test_six_reciprocal_responses_from_three_independent_rate_patterns(method):
    # Manufacture an identifiable problem without curvature or shape penalties.
    # Each test starts with constant rates. Rows are linearly independent.
    rates = np.array([[100, 20, -5], [0, 80, 10], [10, -30, 60.0]])
    grid = np.geomspace(1, 1000, 8)
    lag = np.geomspace(1, 1000, 53)
    truth = np.empty((len(PAIRS), len(grid)))
    observations = np.zeros((len(lag), 3, 3))
    sources = []
    for k, pair in enumerate(PAIRS):
        i, j = (int(v) - 1 for v in pair)
        power = 1 if i == j else 20
        level = 0.01 * (i + 1) if i == j else 0.0001 * (i + j + 1)
        beta = 0 if i == j else 0.4
        truth[k] = np.log(level) + beta * np.log(grid)
        # Exact integral for flat self effects or a power-law cross derivative.
        area = np.log(lag) if beta == 0 else (lag**beta - 1) / beta
        unit = level * (1 / power + area)
        design = np.zeros_like(rates)
        design[:, i] = rates[:, j]
        if i != j:
            design[:, j] = rates[:, i]
        observations += unit[:, None, None] * design
        sources.append((design, power))

    def system(x, jac=False):
        blocks = []
        for z, (design, power) in zip(x.reshape(truth.shape), sources, strict=True):
            y = _response(lag, grid, z, 0, power, jac)
            if jac:
                blocks.append((y[:, None, None, :] * design[:, :, None]).reshape(-1, len(grid)))
            else:
                blocks.append(y[:, None, None] * design)
        return np.hstack(blocks) if jac else (sum(blocks) - observations).ravel()

    rng = np.random.default_rng(13)
    start = truth.ravel() + rng.normal(0, 0.3, truth.size)
    states = list(
        iterate(
            system, lambda x: system(x, True), start, method=method, metric="diagonal", max_steps=40
        )
    )
    assert np.linalg.matrix_rank(system(states[-1].x, True)) == truth.size
    np.testing.assert_allclose(states[-1].x, truth.ravel(), atol=1e-8, rtol=0)


@pytest.mark.parametrize("power", [1, 20])
def test_direct_quadrature_including_startup(power):
    grid = np.geomspace(0.1, 1e4, 30)
    z = np.random.default_rng(42).normal(-3, 2, len(grid))
    lag = np.r_[-1, 0, 0.05, grid, np.geomspace(0.11, 9000, 32)]
    exact = _response(lag, grid, z, 0, power)
    np.testing.assert_allclose(quadrature(lag, grid, z, power), exact, rtol=1e-12, atol=1e-14)


def test_holdout_scores_and_solver_agreement():
    scores = {r["case"]: r for r in read(OUT / "gn_validation.csv")}
    curves = read(OUT / "gn_holdout.csv")
    assert len(scores) == 6 and len(curves) == 6 * 201
    control = scores["scipy_trf"]
    for case, row in scores.items():
        assert (int(row["train_n"]), int(row["withheld_n"])) == (313, 840)
        assert float(row["max_reconvolution_difference_psi"]) < 1e-8
        run = [r for r in curves if r["case"] == case]
        lag, truth, estimate, d, fitted = matrix(
            run, ("lag_h", "true_psi", "fitted_psi", "true_derivative_psi", "fitted_derivative_psi")
        ).T
        assert np.interp(1, truth, lag) == pytest.approx(float(row["true_1psi_h"]), abs=0.5)
        assert np.interp(1, estimate, lag) == pytest.approx(float(row["predicted_1psi_h"]), abs=0.5)
        for key, observed, predicted in [
            ("step13_error_pct", truth, estimate),
            ("derivative13_error_pct", d, fitted),
        ]:
            relative = np.sqrt(np.sum((observed - predicted) ** 2) / np.sum(observed**2))
            assert float(row[key]) == pytest.approx(100 * relative)
        if case.endswith("_50"):
            assert row["stop"] == "checkpoint"
            assert float(row["objective"]) > float(control["objective"])
        else:
            assert float(row["objective"]) == pytest.approx(float(control["objective"]), abs=1e-10)
            assert float(row["gradient_inf_half_objective"]) < 1e-6
            assert float(row["predicted_1psi_h"]) == pytest.approx(
                float(control["predicted_1psi_h"]), abs=0.2
            )
