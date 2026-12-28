"""The steep interference continuation must survive near-zero lags."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from wellresponse.response import _response, averaged_step


@pytest.mark.parametrize("duration", [0.0, 0.01, 1.0])
@pytest.mark.parametrize("first", [1.0, 0.03])
def test_steep_continuation_and_first_sensitivity(first, duration):
    grid = first * np.array([1.0, 1.7, 8.0])
    z = np.log([0.3, 0.4, 1.0])
    lag = first * np.array([[-0.1, 0.0, 0.001, 0.01], [0.1, 0.2, 0.5, 1.0]])
    upper = np.maximum(lag, 0.0) / first
    if duration:
        lower = np.maximum(lag - duration, 0.0) / first
        expected = 0.3 * first * (upper**21 - lower**21) / (420 * duration)
    else:
        expected = 0.3 * upper**20 / 20
    actual = averaged_step(lag, grid, z, duration, power=20)
    jac = _response(lag, grid, z, duration, 20, jac=True)
    # An absolute tolerance would hide lost digits and even wrong signs.
    assert_allclose(actual, expected, rtol=2e-14, atol=0)
    assert_allclose(jac[..., 0], expected, rtol=2e-14, atol=0)
    assert_allclose(jac[..., 1:], 0, rtol=0, atol=0)
    assert_allclose(
        averaged_step(lag[1, 0], grid, z, duration, power=20), expected[1, 0], rtol=2e-14, atol=0
    )


def test_steep_continuation_crosses_first_knot_in_a_window():
    # Constant derivative beyond the first knot gives a logarithmic pressure.
    grid = np.array([1.0, 2.0, 5.0])
    z = np.zeros_like(grid)
    lag = np.array([1.0, 1.02, 1.25, 2.1, 4.0])
    duration = 0.4

    def pressure(t):
        return t**20 / 20 if t < 1 else 1 / 20 + np.log(t)

    expected = [quad(pressure, t - duration, t, points=[1.0])[0] / duration for t in lag]
    actual = averaged_step(lag, grid, z, duration, power=20)
    assert_allclose(actual, expected, rtol=2e-12, atol=0)
    jac = _response(lag, grid, z, duration, 20, jac=True)
    # A uniform offset to every log node scales the whole response.
    assert_allclose(jac.sum(axis=-1), expected, rtol=2e-12, atol=0)
    h = 1e-5
    for j, v in enumerate(np.eye(len(z))):
        plus = averaged_step(lag, grid, z + h * v, duration, power=20)
        minus = averaged_step(lag, grid, z - h * v, duration, power=20)
        assert_allclose(jac[:, j], (plus - minus) / (2 * h), rtol=1e-7, atol=5e-10)
