"""Independent closed-rectangle checks, including the Imperial case."""

import numpy as np
import pytest

from examples.imperial_three_wells import models, schedule
from wellresponse.forward import ClosedRectangle, LineSource, RadialWell, simulate


def test_neumann_modes_against_all_six_thermal_image_sums():
    # Separated Neumann heat kernel. At t>=500 h both dimensions are
    # resolved to machine precision with 60 Fourier modes.
    t = np.array([500.0, 1500.0, 7000.0, 10000.0, 100000.0])
    n = np.arange(1.0, 61.0)
    for i, row in enumerate(models()):
        for j, m in enumerate(row):
            ref = 2 * np.pi * m.diffusivity * m.scale * t / np.prod(m.size)
            for x, y, length in zip(m.source, m.receiver, m.size):
                k = n * np.pi / length
                ref *= 1 + 2 * np.sum(
                    np.cos(k * x) * np.cos(k * y) * np.exp(-m.diffusivity * t[:, None] * k**2),
                    axis=1,
                )
            # Finite well and storage only affect the direct self term.
            np.testing.assert_allclose(m.derivative(t), ref, atol=3e-6 if i == j else 1e-12, rtol=0)
            np.testing.assert_allclose(
                m.derivative(t)[-1],
                5.615 * t[-1] / (24 * 35000 * 2500 * 100 * 0.2 * 1e-5),
                rtol=0.0001,
            )


def test_crossover_and_interference_reciprocity():
    links = models()
    a, b = links[0][1], links[1][0]
    assert a.derivative(7000) / links[1][1].derivative(7000) == pytest.approx(1.0362, abs=0.0001)
    t = np.geomspace(0.01, 13000, 17).reshape(-1, 1)
    np.testing.assert_array_equal(a.step(t), b.step(t))
    np.testing.assert_array_equal(a.derivative(t), b.derivative(t))
    h = 1e-5
    np.testing.assert_allclose(
        (a.step(t * np.exp(h)) - a.step(t * np.exp(-h))) / (2 * h),
        a.derivative(t),
        atol=1e-10,
        rtol=1e-7,
    )


def test_rectangle_near_well_and_departure_from_infinite_plane():
    own = ClosedRectangle((300, 200), (50, 100), (50, 100), storage=1, skin=2)
    other = ClosedRectangle((300, 200), (50, 100), (53, 100))
    t = np.array([-1, 0, 0.1, 1.0, 10.0])
    np.testing.assert_allclose(own.step(t), RadialWell(1, 2).step(t))
    np.testing.assert_allclose(other.step(t), LineSource(3).step(t))
    assert other.derivative(1e5) > 10.0
    with pytest.raises(ValueError):
        ClosedRectangle((300, 200), (50, 100), (53, 100), storage=2)
    with pytest.raises(ValueError):
        ClosedRectangle((300, 200), (50, 100), (300, 100))


def test_three_wells_schedule_and_first_step():
    s, q = schedule()
    assert q.shape == (16, 3)
    np.testing.assert_array_equal(q[s == 3000], [[0, 0, 1000]])
    np.testing.assert_array_equal(q[-1], [0, 0, 0])
    links = models()
    t = np.array([0.0, 5.0, 50.0])
    p = simulate(t, s, q, links, p0=5000.0)
    for i in range(3):
        np.testing.assert_allclose(
            p[:, i], 5000.0 - 500 * links[i][0].step(t) - 1500 * links[i][2].step(t)
        )
