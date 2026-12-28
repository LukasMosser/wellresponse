"""Single-well analytical forward operator against independent reference integrals."""

from itertools import pairwise

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from wellresponse.kernel import design, penalty, step, step_jacobian


def quadrature(t, grid, z, basis=None):
    """Integrate on log time, splitting at knots and using ordinary interpolation."""
    if t <= 0:
        return 0.0
    x = np.log(grid)
    y = np.ones_like(grid) if basis is None else np.eye(len(grid))[basis]
    total = min(t / grid[0], 1.0) * np.exp(z[0]) * y[0]

    def integrand(s):
        return np.exp(np.interp(s, x, z)) * np.interp(s, x, y)

    for left, right in pairwise(x):
        if left < np.log(t):
            total += quad(integrand, left, min(right, np.log(t)), epsabs=1e-13, epsrel=1e-13)[0]
    return total


@pytest.mark.parametrize("size", [2, 9])
def test_nonuniform_clipped_cells_and_sensitivities(size):
    rng = np.random.default_rng(77688)
    g = np.exp(np.sort(rng.uniform(-7.0, 10.0, size)))
    z = rng.normal(size=size)
    z[1] = z[0] + 1e-13
    lags = np.r_[-1, 0, g[0] / 2, g, np.exp(rng.uniform(np.log(g[0]), np.log(g[-1]), 32))]
    p = step(lags, g, z)
    jac = step_jacobian(lags, g, z)
    assert_allclose(p, [quadrature(t, g, z) for t in lags], rtol=2e-13, atol=1e-14)
    for i in range(size):
        expected = [quadrature(t, g, z, i) for t in lags]
        assert_allclose(jac[:, i], expected, rtol=5e-13, atol=1e-14)
    # Raising every log derivative by dz multiplies the entire response by exp(dz).
    assert_allclose(jac.sum(axis=-1), p, rtol=3e-15)
    assert (jac >= 0).all()


def test_jacobian_against_central_differences():
    g = np.array([0.01, 0.02, 0.3, 0.9, 6.0, 100.0])
    z = np.array([-1.0, -1.0, -1.0 + 1e-11, 0.6, -0.4, 0.9])
    t = np.r_[0.0, 0.003, g, np.geomspace(0.01, 100.0, 28)].reshape(2, 3, 6)
    jac = step_jacobian(t, g, z)
    assert jac.shape == (*t.shape, len(g))
    for i, dz in enumerate(np.eye(len(z)) * 2e-5):
        fd = (step(t, g, z + dz) - step(t, g, z - dz)) / 4e-5
        assert_allclose(jac[..., i], fd, rtol=3e-9, atol=2e-10)


def test_clipped_flat_cell_left_node_dominates():
    g = [1.0, np.e]
    z = [0.0, 0.0]
    # Remove storage to isolate a quarter cell. A full-cell test would
    # miss an incorrect interchange of left and right nodal sensitivities.
    jac = step_jacobian(np.exp(0.25), g, z) - step_jacobian(1, g, z)
    assert_allclose(jac, [7 / 32, 1 / 32], rtol=3e-15)
    p = step(0.5, g, z)
    assert isinstance(p, np.ndarray) and p.shape == () and p == 0.5
    assert step_jacobian([], g, z).shape == (0, 2)
    assert step([], g, z).shape == (0,)


def test_closed_forms_and_causality():
    g = np.geomspace(0.01, 1e4, 31)
    t = np.r_[-100.0, 0.0, g, np.geomspace(1e-8, 1e4, 113)]
    assert_allclose(step(t, g, np.log(3 * g)), 3 * np.maximum(t, 0), rtol=3e-14)
    radial = np.clip(t / g[0], 0, 1) + np.log(np.maximum(t, g[0]) / g[0])
    assert_allclose(step(t, g, np.zeros_like(g)), radial, rtol=1e-14)
    for exponent in (-0.75, 0.5):
        expected = (
            np.clip(t / g[0], 0, 1) + ((np.maximum(t, g[0]) / g[0]) ** exponent - 1) / exponent
        )
        assert_allclose(step(t, g, exponent * np.log(g / g[0])), expected, rtol=3e-14)


def test_steep_positive_and_negative_slopes_no_intermediate_overflow():
    g = [1, np.e]
    z = np.array([-500.0, 500.0])
    scale = np.exp(500.0)
    with np.errstate(all="raise"):
        assert_allclose(step(g[-1], g, z) / scale, 0.001, rtol=1e-14)
        jac = step_jacobian(g[-1], g, z) / scale
        assert_allclose(jac, [1e-6, 0.000999], rtol=1e-14)
        assert_allclose(step(g[-1], g, z[::-1]) / scale, 1.001, rtol=1e-14)
        jac = step_jacobian(g[-1], g, z[::-1]) / scale
        assert_allclose(jac, [1.000999, 1e-6], rtol=1e-14)


def test_rectangles_with_signed_rates_and_unsorted_observations():
    g = np.array([0.01, 0.6, 3.0, 10.0])
    z = np.array([-1.0, 1.0, 1.0, 0.3])
    t = np.array([3.5, -1, 10, 0, 2, 2.001, 4.5, 0.04, 8])
    starts = np.array([0, 2, 3.5, 4.5])
    rates = np.array([3, 0, -1, 2])
    expected = [
        sum(dq * quadrature(ti - s, g, z) for s, dq in zip(starts, [3, -3, -1, 3])) for ti in t
    ]
    C = design(t, starts, g, z)
    assert C.shape == (len(t), len(starts))
    assert_allclose(C @ rates, expected, atol=2e-14, rtol=1e-13)
    assert_allclose(C.sum(axis=1), step(t, g, z), rtol=1e-14)
    assert_allclose(design(t, [0], g, z), step(t, g, z)[:, None])
    C_split = design(t, [0, 1, 2, 3.5, 4.5], g, z)
    assert_allclose(C_split @ [3, 3, 0, -1, 2], expected, atol=2e-14, rtol=1e-13)


def test_faint_rectangles_late_in_the_record():
    # A pulse straddling a response knot, then much older pulses where
    # the two cumulative responses can coincide in double precision.
    t = np.array([1e8 + 0.5, 1e12, 1e16])
    g = np.array([1.0, 1e8, 1e16])
    radial = design(t, [0, 1], g, np.zeros_like(g))
    assert_allclose(radial[:, 0], -np.log1p(-1 / t), rtol=2e-14)
    storage = design(t, [0, 1], [1e16, 2e16], [0, 0])
    assert_allclose(storage[:, 0], 1e-16, rtol=2e-14)
    linear = design(t, [0, 1], g, np.log(g))
    assert_allclose(linear[:, 0], 1.0, rtol=2e-14)


def test_regularization_conventions():
    g = np.exp([0.0, 1, 3, 7])
    D, k = penalty(g)
    assert_allclose(D, [[-1, 1, 0, 0], [1, -1.5, 0.5, 0], [0, 0.5, -0.75, 0.25]])
    assert_allclose(k, [1, 0, 0])
    assert_allclose(D @ np.log(g), k, atol=2e-15)
    D, k = penalty(g, "slope")
    assert_allclose(np.linalg.norm(D, ord="fro"), 1.0)
    assert_allclose(D @ np.log(g), np.full(3, 1 / np.sqrt(2 * (1 + 0.25 + 0.0625))))
    assert_allclose(k, np.zeros(3))
    # Onur et al. Eq. 8 example, 21 knots across five decades.
    D, _ = penalty(np.geomspace(2.0, 2e5, 21))
    assert_allclose(np.sum(D**2), 350.063, rtol=0, atol=0.0005)


@pytest.mark.parametrize("grid", [[], [1], [0, 1], [-1, 1], [1, 1], [2, 1], [1, np.nan], [[1, 2]]])
def test_invalid_nodes(grid):
    with pytest.raises(ValueError):
        penalty(grid)
    with pytest.raises(ValueError):
        step(1.0, grid, [0, 0])


@pytest.mark.parametrize("op", [step, step_jacobian])
def test_domain_and_input_validation(op):
    g = [1.0, 2.0]
    z = [0.1, 0.0]
    assert_allclose(op(np.nextafter(2.0, np.inf), g, z), op(2.0, g, z))
    for t in (2.00000001, np.inf, np.nan, 1j):
        with pytest.raises(ValueError):
            op(t, g, z)
    for bad_z in ([0], [[1, 2]], [1, np.inf], [1, np.nan], [1j, 0]):
        with pytest.raises(ValueError):
            op(1, g, bad_z)


def test_bad_schedule_and_penalty():
    for starts in ([], [0, 0], [0, 2, 1], [np.nan], [[1, 2]]):
        with pytest.raises(ValueError):
            design([1.0], starts, [1, 2], [0, 0])
    with pytest.raises(ValueError):
        design([[1.0]], [0], [1, 2], [0, 0])
    with pytest.raises(ValueError):
        penalty([1, 2], "second_derivative")
