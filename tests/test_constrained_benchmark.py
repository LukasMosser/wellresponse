"""Manufactured solution and regression on the unchanged Imperial reconstruction."""

import numpy as np
import pytest

from examples.arrival_diagnosis import contributions, thresholds
from examples.constrained_three_wells import buildup_pressures, experiment, recover
from examples.imperial_three_wells import models
from wellresponse import MultiwellConstraints, fit, fit_multiwell


def test_manufactured_uniform_depletion_has_exact_solution():
    # In a perfectly mixed tank, drawdown equals a constant times total
    # cumulative withdrawal. There are no fitted knots in the generator.
    starts = np.array([0.0, 0.5, 1.5, 5.0])
    rates = np.array([[1.0, 0.0], [0.1, 0.8], [1.6, 0.1], [0.0, 1.0]])
    t = np.linspace(0, 10, 201)
    jumps = np.diff(rates.sum(axis=1), prepend=0.0)
    volume = np.maximum(0.0, t[:, None] - starts) @ jumps
    p0 = np.array([100.0, 120.0])
    p = p0 - 0.07 * volume[:, None]
    main = np.geomspace(0.01, 10.0, 6)
    shape = MultiwellConstraints(
        np.geomspace(0.1, 10.0, 6), late_start=5.0, weight=1.0, interference_smoothness=1.0
    )
    model = fit_multiwell(
        t, p, starts, rates, main, p0=p0, reciprocal=True, interference_power=1.0, constraints=shape
    )
    assert model.objective < 1e-18
    assert model.data_rank == model.parameter_count == 18
    for i, j in np.ndindex(2, 2):
        np.testing.assert_allclose(model.derivative[i, j], 0.07 * model.grid_for(i, j), rtol=1e-8)
        np.testing.assert_allclose(model.unit_pressure[i, j], model.derivative[i, j], rtol=1e-8)


def test_datum_prior_and_single_well_queries():
    t = np.linspace(0.0, 2.0, 90)
    model = fit(t, 50.0 - t, [0.0], [1.0], [0.1, 0.5, 2.0], p0=50.1, p0_weight=2.0)
    assert model.terms["datum"] == pytest.approx(2 * (model.p0 - 50.1) ** 2)
    np.testing.assert_allclose(model.derivative_at(model.grid), model.derivative)
    with pytest.raises(IndexError):
        model.grid_for(0, 1)


def test_buildup_selection_excludes_idle_wells_and_includes_last_shut_in_point():
    t = np.arange(7)
    q = np.array([[0, 1], [1, 0], [0, 2]])
    p = np.ones((len(t), 2))
    selected = buildup_pressures(t, p, [0, 2, 4], q)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(selected[:, 0])), [5, 6])
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(selected[:, 1])), [3, 4])
    assert np.all(p == 1.0)


def test_reconstructed_three_well_response():
    """Regression envelopes capture a partial recovery. They are not accuracy criteria."""
    t, p, s, q = experiment()
    assert np.isfinite(p).sum() == 1156
    assert np.isfinite(buildup_pressures(t, p, s, q)).sum() == 313
    m = recover(t, p, s, q)
    np.testing.assert_allclose(m.predict(t), m.predicted, atol=1e-9)
    np.testing.assert_array_equal(m.rates, q)
    np.testing.assert_array_equal(m.derivative[0, 2], m.derivative[2, 0])
    assert m.data_rank < m.parameter_count
    assert m.grid_for(0, 2)[0] == 1.0 and m.grid_for(0, 0)[0] == 0.001
    # Only the experiment horizon is scored. All later knots encode priors.
    lag = np.geomspace(0.001, t[-1], 201)
    response = models()[2][0]
    true_drop = 1000 * response.step(lag)
    true_d = response.derivative(lag)
    estimated = 5000.0 - m.predict(lag, [0.0], [[1000.0, 0.0, 0.0]])[:, 2]
    norm = np.linalg.norm
    assert norm(estimated - true_drop) / norm(true_drop) < 0.35
    assert norm(m.derivative_at(lag, 2, 0) - true_d) / norm(true_d) < 0.17
    assert 75.0 < estimated[-1] < 110.0

    # An early isolated signal coexists with a small residual on the original schedule.
    truth = thresholds(response.step, t[-1])
    assert truth["hour_1psi"] == pytest.approx(2631.52, abs=0.1)
    assert thresholds(response.step, 500.0)["hour_1psi"] is None
    rows = contributions(m, t, p, s, q, models())
    r = next(r for r in rows if r["hour"] == 2000)
    assert r["error_13"] > 1.0
    assert r["error_33"] < -1.0
    assert abs(r["joint"]) < 0.25
