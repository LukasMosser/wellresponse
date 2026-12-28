"""Pressure normalization and the separate normalized slope hypothesis."""

from itertools import pairwise

import numpy as np
import pytest

from wellresponse import MultiwellConstraints, fit, pressure_weights
from wellresponse.constraints import ShapePenalty


def test_energy_uses_just_the_available_pressures_and_preserves_meter_weights():
    p = np.array([[7.0, 18.0], [6.0, np.nan], [np.nan, 19.0]])
    change = np.array([10.0, 20.0])
    weights = pressure_weights(p, change, normalization="drawdown", weight=[1000.0, 2000.0])
    np.testing.assert_allclose(weights, [[40.0, 400.0]] * 3)
    np.testing.assert_allclose(pressure_weights(p, change, normalization="pooled_drawdown"), 1 / 30)
    np.testing.assert_allclose(pressure_weights(p, normalization="centered"), 2.0)
    np.testing.assert_allclose(pressure_weights(p[:, 0], normalization="pressure"), 1 / 85)
    np.testing.assert_array_equal(pressure_weights(p, weight=[2.0, 3.0]), [[2.0, 3.0]] * 3)


def test_gauge_specific_normalization_cancels_changes_of_units_and_datum():
    p = np.array([[7.0, 18.0], [4.0, 19.0]])
    p0 = np.array([10.0, 20.0])
    shift, scale = 14.0, np.array([10.0, 0.3])
    w = pressure_weights(p, p0, normalization="drawdown")
    w2 = pressure_weights(p * scale + shift, p0 * scale + shift, normalization="drawdown")
    np.testing.assert_allclose(w, w2 * scale**2)


@pytest.mark.parametrize(
    "args,opts",
    [
        (([1.0, np.inf],), {}),
        (([1.0],), {"weight": 0}),
        (([1.0],), {"normalization": "wrong"}),
        (([1.0],), {"normalization": "drawdown"}),
        (([1.0], 1.0), {"normalization": "drawdown"}),
        (([np.nan],), {"normalization": "pressure"}),
        (([1.0, 1.0],), {"normalization": "centered"}),
    ],
)
def test_invalid_normalizations(args, opts):
    with pytest.raises(ValueError):
        pressure_weights(*args, **opts)


def test_squared_normalized_slope_residuals_use_grid_and_ordered_pairs():
    g = np.array([0.01, 0.2, 1.0, 4.0, 10.0])
    h = np.array([0.1, 0.4, 2.0, 4.0, 10.0])
    powers = np.array([1.0, 20.0, 1.0])
    settings = MultiwellConstraints(
        h, curvature="normalized_slope", weight=0, interference_smoothness=0.01
    )
    shape = ShapePenalty(g, np.array([[0, 1], [1, 2]]), powers, 0.001, settings)
    curves = np.random.default_rng(0).normal(size=(3, 5))
    actual = shape.evaluate(curves.ravel())["curvature"].reshape(3, -1)
    for k, (grid, weight) in enumerate([(g, 0.001), (h, 0.02), (g, 0.001)]):
        inv = 1 / np.diff(np.log(grid))
        jumps = np.diff(np.diff(curves[k]) * inv, prepend=powers[k])
        # Row 0 has two coefficients. All others have three.
        norm2 = 2 * inv[0] ** 2 + sum(a * a + (a + b) ** 2 + b * b for a, b in pairwise(inv))
        np.testing.assert_allclose(actual[k], jumps * np.sqrt(weight / norm2), atol=1e-15)


def test_a_very_small_explicit_floor_is_opt_in():
    args = ([1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [0.0], [1.0], [1.0, 2.0, 3.0])
    start = [np.exp(-90.0), 1.0, 1.0]
    with pytest.raises(ValueError, match="bounds"):
        fit(*args, initial=start)
    m = fit(*args, initial=start, derivative_bounds=(np.exp(-160.0), 10.0), p0=4.0)
    assert np.isfinite(m.predicted).all()
    with pytest.raises(ValueError, match="allowed log range"):
        fit(*args, derivative_bounds=(1e-310, 10.0))
