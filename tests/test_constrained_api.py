"""End-to-end checks against line-source data and an independent dense linear solve."""

from itertools import pairwise

import numpy as np
import pytest
from scipy.special import exp1, exprel

from wellresponse import MultiwellConstraints, fit_multiwell

SELF = np.geomspace(0.03, 48.0, 10)
CROSS = np.geomspace(0.3, 48.0, 10)
STARTS = np.array([0.0, 5.0, 13.0, 18.0, 25.0, 36.0, 41.0])
RATES = np.array([[2, 0], [2, -1], [0, -2], [3, -2], [2, 0], [0, -1], [1, -3]], float)
DATUM = np.array([107.0, 91.0])
PRIOR = DATUM + [0.0, 0.18]
PRIOR_WEIGHT = np.array([np.inf, 2.5])
SHAPE_WEIGHT = 0.5


def line_source(t, starts, rates):
    lag = t[:, None] - starts
    pressure = np.broadcast_to(DATUM, (len(t), 2)).copy()
    for i, j in np.ndindex(2, 2):
        radius = [0.25, 0.30][i] if i == j else 3.5
        response = np.zeros_like(lag)
        response[lag > 0] = 0.5 * exp1(radius**2 / (4 * lag[lag > 0]))
        pressure[:, i] -= response @ np.diff(rates[:, j], prepend=0.0)
    return pressure


def solve(late_slope):
    t = np.unique(np.r_[np.linspace(0, 48, 133), (STARTS[:, None] + [0.01, 0.05, 0.3]).ravel()])
    pressure = line_source(t, STARTS, RATES)
    pressure[3::8, 0] = np.nan
    pressure[6::11, 1] = np.nan
    pw = np.column_stack([1 + t / 48, 0.75 + t / 96])
    measured = RATES.copy()
    measured[2, 1] += 0.13
    measured[4, 0] -= 0.16
    measured[-1, 1] -= 0.15
    rw = np.full_like(measured, np.inf)
    rw[2, 1], rw[4, 0], rw[-1, 1] = 0.75, 2.0, 3.25
    rw[measured == 0] = 0.5  # Shut-ins must remain zero even with finite weights.
    model = fit_multiwell(
        t,
        pressure,
        STARTS,
        measured,
        SELF,
        p0=PRIOR,
        p0_weight=PRIOR_WEIGHT,
        rate_weight=rw,
        pressure_weight=pw,
        smoothness=0.001,
        reciprocal=True,
        interference_power=20,
        constraints=MultiwellConstraints(
            interference_grid=CROSS,
            late_start=12.0,
            weight=SHAPE_WEIGHT,
            late_slope=late_slope,
            interference_smoothness=0.0001,
        ),
    )
    return model, t, pressure, pw, measured, rw


@pytest.fixture(scope="module")
def experiment():
    # Deliberate mismatch to activate all penalty terms, including slope violations.
    return solve(late_slope=1.0)


def test_reciprocal_grid_and_derivative_queries(experiment):
    model = experiment[0]
    assert model.parameter_count == 3 * len(SELF) + 1 + 3
    np.testing.assert_array_equal(model.derivative[0, 1], model.derivative[1, 0])
    for i, j in np.ndindex(2, 2):
        grid, power = (SELF, 1) if i == j else (CROSS, 20)
        np.testing.assert_array_equal(model.grid_for(i, j), grid)
        np.testing.assert_array_equal(model.derivative_at([-1.0, 0.0], i, j), [0.0, 0.0])
        with pytest.raises(ValueError, match="grid"):
            model.derivative_at([grid[-1] + 0.1], i, j)
        d = model.derivative[i, j]
        np.testing.assert_allclose(model.derivative_at(grid, i, j), d, rtol=1e-12)
        mid = np.sqrt(grid[1:] * grid[:-1])
        expected = np.sqrt(d[1:] * d[:-1])
        np.testing.assert_allclose(model.derivative_at(mid, i, j), expected, rtol=1e-12)
        np.testing.assert_allclose(
            model.derivative_at([grid[0] / 2], i, j), [d[0] / 2**power], rtol=1e-12
        )
        np.testing.assert_allclose(model.unit_pressure[i, j, 0], d[0] / power, rtol=1e-12)


def level_design(model, t):
    # Each column is a finite rate pulse, integrated directly from dP/d(log t).
    # Level indexing differs from the jump representation in the forward solve.
    lags = t[:, None] - STARTS
    columns = np.zeros((len(t), 2, len(STARTS), 2))
    for i, j in np.ndindex(2, 2):
        grid, power = (SELF, 1) if i == j else (CROSS, 20)
        d = model.derivative[i, j]
        step = d[0] / power * np.clip(lags / grid[0], 0, 1) ** power
        for k, (a, b) in enumerate(pairwise(grid)):
            slope = np.log(d[k + 1] / d[k]) / np.log(b / a)
            width = np.log(np.clip(lags, a, b) / a)
            step += d[k] * width * exprel(slope * width)
        columns[:, i, :, j] = np.diff(step, axis=1, append=0.0)
    return columns


def test_linear_profile_includes_priors_missing_pressures_and_shared_rates(experiment):
    model, t, pressure, pw, measured, rw = experiment
    columns = level_design(model, t)
    free = (measured != 0) & np.isfinite(rw)
    fixed = measured.copy()
    fixed[free] = 0
    base = np.einsum("tijk,jk->ti", columns, fixed)
    base[:, 0] += PRIOR[0]
    datum_column = np.broadcast_to([0.0, 1.0], pressure.shape)
    design = np.concatenate([datum_column[..., None], columns[:, :, free]], axis=2)

    valid = np.isfinite(pressure)
    scale = np.sqrt(pw[valid])
    penalties = np.sqrt(np.r_[PRIOR_WEIGHT[1], rw[free]])
    prior = np.r_[PRIOR[1], measured[free]]
    matrix = np.vstack([scale[:, None] * design[valid], np.diag(penalties)])
    target = np.r_[scale * (pressure - base)[valid], prior * penalties]
    optimum = np.linalg.lstsq(matrix, target, rcond=None)[0]

    assert model.p0[0] == PRIOR[0]
    np.testing.assert_array_equal(model.rates[~free], fixed[~free])
    np.testing.assert_allclose(np.r_[model.p0[1], model.rates[free]], optimum, rtol=0, atol=1e-10)
    prediction = base + design @ optimum
    np.testing.assert_allclose(model.predicted, prediction, rtol=0, atol=1e-10)
    np.testing.assert_allclose(model.predict(t), prediction, rtol=0, atol=1e-10)
    np.testing.assert_allclose(model.residuals, pressure - prediction, rtol=0, atol=1e-10)
    assert model.terms["pressure"] == pytest.approx(np.sum(pw[valid] * model.residuals[valid] ** 2))
    assert model.terms["rates"] == pytest.approx(
        np.sum(rw[free] * (model.rates[free] - measured[free]) ** 2)
    )
    assert model.terms["datum"] == pytest.approx(PRIOR_WEIGHT[1] * (model.p0[1] - PRIOR[1]) ** 2)


def test_isolated_source_predictions_on_new_schedule(experiment):
    # The infinite line source approaches a flat derivative. Compare the same
    # training inputs with a closed-reservoir late slope as a negative control.
    model = solve(late_slope=0.0)[0]
    closed = experiment[0]
    t = np.linspace(0, 48, 161)
    for q in (np.array([[2.0, 0.0]]), np.array([[0.0, -1.5]])):
        reference = line_source(t, [0.0], q)
        predicted = model.predict(t, [0.0], q)
        control = closed.predict(t, [0.0], q)
        # Check both receivers independently so a large self signal cannot hide lost interference.
        norm = np.linalg.norm(DATUM - reference, axis=0)
        relative = np.linalg.norm(predicted - reference, axis=0) / norm
        control_error = np.linalg.norm(control - reference, axis=0) / norm
        assert np.all(relative < 0.1)
        assert np.all(relative < control_error)


def test_objective_reconstructed_from_physical_curves(experiment):
    model, _, pressure, pw, measured, rw = experiment
    movable = (measured != 0) & np.isfinite(rw)
    cost = np.nansum(pw * (model.predicted - pressure) ** 2)
    cost += PRIOR_WEIGHT[1] * (model.p0[1] - PRIOR[1]) ** 2
    cost += np.sum(rw[movable] * (model.rates[movable] - measured[movable]) ** 2)
    # Every ordered pair contributes curvature, each unique curve contributes shape.
    overlap = np.union1d(SELF[SELF >= CROSS[0]], CROSS)
    cross_log = np.interp(np.log(overlap), np.log(CROSS), np.log(model.derivative[0, 1]))
    intercepts = []
    for i, j in ((0, 0), (1, 1), (0, 1)):
        grid = SELF if i == j else CROSS
        z = np.log(model.derivative[i, j])
        slope = np.diff(z) / np.diff(np.log(grid))
        angle = np.arctan(np.r_[1 if i == j else 20, slope])
        cost += (0.001 if i == j else 2 * 0.0001) * np.sum(np.diff(angle) ** 2)
        if i == j:
            excess = cross_log - np.interp(np.log(overlap), np.log(grid), z)
            cost += SHAPE_WEIGHT * np.sum(np.maximum(excess, 0) ** 2)
            slope_violation = np.abs(slope) - 1
        else:
            slope_violation = -slope
        cost += SHAPE_WEIGHT * np.sum(np.maximum(slope_violation, 0) ** 2)
        late = np.log(np.r_[12.0, grid[grid > 12.0]])
        intercepts.extend(np.interp(late, np.log(grid), z) - late)
    cost += SHAPE_WEIGHT * len(intercepts) * np.var(intercepts)
    assert model.objective == pytest.approx(cost, rel=1e-9)
