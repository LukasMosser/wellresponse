"""Independent checks on a unit-radius, unit-diffusivity annular FV model."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import ive, j1, kve, roots_legendre, y1

from wellresponse.forward.radial import RadialFV


@pytest.mark.parametrize("storage,skin", [(0, 0), (0, 2), (0.2, 0), (5.0, 1.5)])
def test_fixed_outer_steady_log_profile(storage, skin):
    m = RadialFV(100.0, "constant_pressure", storage, skin, 96)
    t = 1e8
    assert_allclose(m.profile(t), np.log(100.0 / m.radii), atol=3e-11, rtol=0)
    assert_allclose(m.step(t), np.log(100.0) + skin, atol=3e-11, rtol=0)
    assert abs(m.derivative(t)) < 1e-12


@pytest.mark.parametrize("storage,skin", [(0, 0), (0, 2), (2, 0), (5.0, 1.5)])
def test_closed_material_balance_and_late_slope(storage, skin):
    m = RadialFV(100.0, "closed", storage, skin, 128)
    t = np.geomspace(1e-8, 1e8, 101)
    volume = (m.outer_radius**2 - 1) / 2
    assert_allclose(m.volumes.sum(), volume, rtol=1e-14)
    produced = m.profile(t) @ m.volumes + storage * m.step(t)
    assert_allclose(produced, t, rtol=5e-11, atol=0)
    assert_allclose(m.derivative(t[-1]) / t[-1], 1 / (volume + storage), rtol=1e-13)
    if storage > 0 and skin > 0:
        flux = (m.step(t) - m.profile(t)[:, 0]) / skin
        assert_allclose(storage * m.derivative(t) / t + flux, 1, atol=2e-9, rtol=0)


def test_causal_step_skin_and_storage():
    t = np.array([[-1.0, 0, 1e-12], [1e-5, 0.2, 1e2]])
    bare = RadialFV(cells=64)
    resistance = RadialFV(skin=2.0, cells=64)
    well = RadialFV(storage=0.5, skin=2.0, cells=64)
    for method in (well.step, well.derivative):
        assert method(0.0).shape == ()
        assert method([]).shape == (0,)
        assert method(t).shape == t.shape
        assert_allclose(method(t)[0], [0.0, 0.0, 2e-12], rtol=1e-10, atol=0)
    assert_allclose(resistance.step(t) - bare.step(t), np.where(t > 0, 2.0, 0.0))
    assert_allclose(resistance.derivative(t), bare.derivative(t))
    assert well.profile(t).shape == (2, 3, 65)
    assert np.all(well.derivative(t) >= 0)
    assert np.all(np.diff(well.step(t).ravel()) >= 0)


def infinite_reference(t, derivative=False):
    # Van Everdingen & Hurst (1949), VI-24. Change variables v = u sqrt(t)
    # to keep the decay scale fixed. Differentiate the integral for dP/dln t.
    def integrand(v):
        u = v / np.sqrt(t)
        a = v * v * np.exp(-v * v) if derivative else -np.expm1(-v * v)
        return a / (u**3 * (j1(u) ** 2 + y1(u) ** 2))

    value, _ = quad(integrand, 0, np.inf, epsabs=1e-14, epsrel=5e-11)
    return 4 * value / (np.pi**2 * np.sqrt(t))


def test_early_time_against_infinite_domain_bessel_quadrature():
    # For these times the outer boundary is remote compared to sqrt(t).
    t = np.geomspace(1e-6, 10, 8)
    p = np.array([infinite_reference(u) for u in t])
    d = np.array([infinite_reference(u, True) for u in t])
    m = RadialFV(100, "closed", cells=256)
    assert_allclose(m.step(t), p, rtol=0.0023, atol=0)
    assert_allclose(m.derivative(t), d, rtol=0.0008, atol=0)


@pytest.mark.parametrize("boundary", ["closed", "constant_pressure"])
@pytest.mark.parametrize("skin,storage", [(0.0, 0.2), (0.7, 2.0)])
def test_finite_radius_transfer_with_dynamic_well(boundary, skin, storage):
    # A separate continuum boundary-value solution on the positive real axis.
    s = np.array([1e-3, 1e-2, 0.5, 10, 1e3])
    a = np.sqrt(s)
    outer = 30.0
    b = outer * a
    order, sign = (1, 1) if boundary == "closed" else (0, -1)
    ratio = sign * np.exp(-2 * (b - a)) * kve(order, b) / ive(order, b)
    impedance = (kve(0, a) + ratio * ive(0, a)) / (a * (kve(1, a) - ratio * ive(1, a)))
    expected = (impedance + skin) / (1 + storage * s * (impedance + skin))

    # s * integral_0^infty exp(-st) P(t) dt, via u=sqrt(st).
    # Truncate at u=8 where exp(-u^2) is below 2e-28.
    m = RadialFV(outer, boundary, storage, skin, cells=128)
    x, weight = roots_legendre(200)
    u = 4 * (x + 1)
    transformed = m.step(u[None, :] ** 2 / s[:, None]) @ (weight * 8 * u * np.exp(-(u**2)))
    assert_allclose(transformed, expected, rtol=1.6e-4, atol=0)


@pytest.mark.parametrize("boundary", ["closed", "constant_pressure"])
@pytest.mark.parametrize("skin,storage", [(0.0, 0.0), (2.0, 1.0)])
def test_mesh_refinement_and_log_derivative(boundary, skin, storage):
    t = np.geomspace(1e-3, 1e4, 301)
    models = [RadialFV(20, boundary, storage, skin, cells) for cells in (32, 64, 128)]
    for name in ("step", "derivative"):
        a, b, c = (getattr(model, name)(t) for model in models)
        ratio = np.max(abs(a - b)) / np.max(abs(b - c))
        assert 3.5 < ratio < 4.5
    m = models[-1]
    h = 1e-5
    numerical = (m.step(t * np.exp(h)) - m.step(t * np.exp(-h))) / (2 * h)
    assert_allclose(m.derivative(t), numerical, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize(
    "option",
    [
        {"outer_radius": 1},
        {"outer_radius": np.inf},
        {"storage": -1},
        {"skin": -0.01},
        {"skin": np.nan},
        {"cells": 1},
        {"cells": 2.5},
        {"boundary": "open"},
    ],
)
def test_invalid_parameters(option):
    with pytest.raises(ValueError):
        RadialFV(**option)


def test_invalid_query_times():
    m = RadialFV(cells=8)
    for bad in ([np.inf], np.nan, [1j]):
        with pytest.raises(ValueError):
            m.step(bad)
