"""Validate the inverse independently of visual matches to published figures."""

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import least_squares

from wellresponse import averaged_step, design, fit, penalty, step
from wellresponse.solver import _Profile

DATA = Path(__file__).resolve().parents[1] / "digitized" / "imperial"


def data(name):
    return np.genfromtxt(DATA / (name + ".csv"), delimiter=",", names=True)


@pytest.mark.parametrize("power", [1.0, 2.0, 3.5])
def test_day_means_include_the_early_continuation_and_crossings(power):
    g = np.array([0.1, 0.3, 0.7, 1.2, 6.0, 15.0])
    z = np.array([-2.0, -0.6, 0.3, 0.9, 0.8, 0.5])

    def integrand(x):
        if x <= 0:
            return 0.0
        if x < g[0]:
            return np.exp(z[0]) * (x / g[0]) ** power / power
        return step(x, g, z) + np.exp(z[0]) * (1 / power - 1)

    ends = np.array([-0.3, 0.0, 0.01, 0.2, 0.82, 1.5, 4.0, 8.0, 15.0])
    expected = [quad(integrand, u - 1, u, points=np.r_[0.0, g], epsabs=1e-12)[0] for u in ends]
    np.testing.assert_allclose(
        averaged_step(ends, g, z, 1.0, power=power), expected, rtol=3e-10, atol=1e-13
    )


@pytest.mark.parametrize("duration", [0.0, 0.8])
def test_profiled_jacobian_including_moving_linear_subspace(duration):
    rng = np.random.default_rng(124)
    grid = np.geomspace(0.15, 15.0, 6)
    t = np.r_[0.0, 0.11, np.arange(0.4, 15.0, 0.62)]
    q = np.array([[2.0, -1.0], [0.0, -1.2], [2.5, 0.0], [1.0, -2.0]])
    p = rng.normal(size=(len(t), 2)) + np.array([80.0, 121.0])
    p[2:4, 1] = np.nan
    W = rng.uniform(0.5, 3.0, size=p.shape)
    rw = np.array([[np.inf, 3.0], [4.0, 5.0], [0.2, 0.5], [0.8, np.inf]])
    obj = _Profile(
        t,
        p,
        np.array([0.0, 4.0, 8.0, 12.0]),
        q,
        grid,
        np.array([np.nan, 120.0]),
        rw,
        W,
        "curvature",
        0.07,
        np.array([[0, 1], [1, 2]]),
        np.array([1.0, 2.0, 1.0]),
        duration,
    )
    z = rng.normal(size=obj.n)
    J = obj.evaluate(z, jacobian=True)
    for _ in range(4):
        v = rng.normal(size=z.size)
        h = 1.0e-5
        fd = (obj.evaluate(z + h * v) - obj.evaluate(z - h * v)) / (2 * h)
        np.testing.assert_allclose(J @ v, fd, atol=2e-7, rtol=2e-7)


def test_vs_joint_unprofiled_optimizer_and_mixed_rate_precision():
    t = np.r_[0.0, np.geomspace(0.06, 31.0, 160)]
    starts = np.array([0.0, 3.0, 6.0, 10.0, 16.0, 21.0])
    q = np.array([4.0, 0.0, 2.0, 1.0, 0.0, -2.0])
    grid = np.geomspace(0.05, 31.0, 10)
    G = lambda z: design(t, starts, grid, z)
    truth = np.log(grid / (1.0 + grid))
    p = 70.0 - G(truth) @ q + 0.05 * np.sin(2 * t)
    measured = q + [0.0, 0.0, 0.2, 0.0, 0.0, 0.15]
    pw = 1 + t / 10.0
    rw = np.array([np.inf, 1.0, 4.0, np.inf, 1.0, 7.0])
    f = fit(
        t,
        p,
        starts,
        measured,
        grid,
        pressure_weight=pw,
        rate_weight=rw,
        smoothness=0.08,
        initial=0.5,
    )
    D, k = penalty(grid)

    def joint(x):
        z, p0 = x[: len(grid)], x[len(grid)]
        y = measured.copy()
        y[[2, 5]] = x[-2:]
        return np.r_[
            np.sqrt(pw) * (p0 - G(z) @ y - p),
            np.sqrt(rw[[2, 5]]) * (y - measured)[[2, 5]],
            np.sqrt(0.08) * (D @ z - k),
        ]

    other = least_squares(
        joint,
        np.r_[np.zeros(len(grid)), 69.0, 1.5, -1.5],
        jac="3-point",
        ftol=1.0e-13,
        xtol=1.0e-13,
        gtol=1.0e-13,
    )
    assert other.success
    assert f.objective == pytest.approx(2 * other.cost, rel=1e-8)
    np.testing.assert_allclose(f.log_derivative, other.x[: len(grid)], atol=1e-6)
    np.testing.assert_allclose(f.rates[[2, 5]], other.x[-2:], atol=1e-6)
    np.testing.assert_array_equal(f.rates[[0, 1, 3, 4]], q[[0, 1, 3, 4]])
    np.testing.assert_allclose(f.predict(t), p - f.residuals, atol=1e-11)
    assert f.terms["pressure"] == pytest.approx(pw @ f.residuals**2)
    assert f.p0 == pytest.approx(other.x[len(grid)], abs=1e-6)


@pytest.mark.parametrize(
    "key,rate_max,deriv_max",
    [
        ("time_inferred", 2.5e-5, 0.009),
        ("time_plot", 0.001, 0.07),
        ("time_boundary_only", 0.0011, 0.031),
    ],
)
def test_published_case_with_three_timestamp_assumptions(key, rate_max, deriv_max):
    p, q = data("2002_pressure"), data("2008_table1")
    f = fit(
        p[key],
        p["p_red_5pct"],
        q["start"],
        q["q_measured"],
        np.geomspace(2, 2e5, 21),
        p0=60,
        rate_weight=44.8676,
        smoothness=1.21351,
        initial=0.5,
    )
    assert max(abs(f.rates - q["q_onur"])) < rate_max
    assert max(abs(f.derivative / data("2002_nodes")["d_purple_solid"] - 1)) < deriv_max
    assert f.data_rank < f.parameter_count
    assert any("scale" in w for w in f.warnings)
    if key == "time_inferred":
        assert max(abs(f.rates - q["q_von_schroeter"])) < 8.5e-5
        assert f.objective == pytest.approx(304.2846313, rel=1e-8)


@pytest.mark.parametrize("rate_weight,limit", [(None, 0.525), (44.87, 0.138)])
def test_2001_publication_separate_first_slope_model(rate_weight, limit):
    p, q = data("2001_pressure"), data("2001_rates")
    f = fit(
        p["time"],
        p["p_red"],
        q["start"],
        q["q_nominal_green"],
        np.geomspace(2, 2e5, 21),
        penalty="slope",
        rate_weight=rate_weight,
        smoothness=424.8,
        initial=0.5,
    )
    rms = np.sqrt(np.mean(f.residuals**2))
    assert limit - 0.003 < rms < limit
    key = "fixed_red" if rate_weight is None else "adjusted_red"
    assert np.sqrt(np.mean((f.log_derivative - np.log(data("2001_nodes")[key])) ** 2)) < 0.022


def test_missing_samples_pressure_datum_and_changes_of_units():
    t = np.arange(1.0, 32.0)
    grid = np.geomspace(0.3, 31.0, 10)
    s = [0.0, 4.0, 9.0, 15.0]
    q = np.array([2.0, 0.0, 1.0, 0.0])
    p = 113.0 - design(t, s, grid, np.log(grid / (grid + 0.8))) @ q
    p[[0, 5]] = np.nan
    f = fit(t, p, s, q, grid, rate_weight=3.0, smoothness=0.2)
    h = fit(
        t * 24, 10 * p + 300, np.array(s) * 24, q * 5, grid * 24, rate_weight=12.0, smoothness=20.0
    )
    np.testing.assert_allclose(h.derivative, 2 * f.derivative, rtol=1.0e-5)
    np.testing.assert_allclose(h.predicted, 10 * f.predicted + 300, atol=1.0e-6)
    np.testing.assert_allclose(h.rates, 5 * f.rates, rtol=1.0e-6)
    assert np.isnan(f.residuals).sum() == 2 and np.all(np.isfinite(f.predicted))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate_weight": 0},
        {"pressure_weight": -1.0},
        {"pressure_weight": np.nan},
        {"penalty": "typo"},
        {"smoothness": -1.0},
        {"initial": 0.0},
        {"duration": -1.0},
        {"rates": [0.0, 0.0]},
        {"starts": [2.0, 1.0]},
        {"pressure": [np.nan] * 4},
        {"grid": [1.0, 2.0]},
        {"p0": np.inf},
        {"t": [1.0, np.inf, 3.0, 4.0]},
        {"rates": [1, 2, 3]},
        {"max_nfev": 0},
        {"grid": [0.1, 1.0, 1.0, 4.0]},
    ],
)
def test_bad_inputs(kwargs):
    args = {
        "t": [1.0, 2.0, 3.0, 4.0],
        "pressure": [10.0, 8.0, 9.0, 11.0],
        "starts": [0.0, 2.0],
        "rates": [1.0, 0.0],
        "grid": [0.1, 1.0, 4.0],
    }
    with pytest.raises(ValueError):
        fit(**(args | kwargs))


def test_nonconvergence_is_explicit():
    with pytest.raises(RuntimeError, match="failed"):
        fit(
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 8.0, 9.0, 11.0],
            [0.0, 2.0],
            [1.0, 0.0],
            [0.1, 1.0, 4.0],
            max_nfev=1,
        )
