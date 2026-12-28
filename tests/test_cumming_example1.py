"""Checks on the synthetic case inspired by Cumming et al. Example 1."""

import numpy as np

from examples.cumming_example1 import experiment, models


def test_well_order_rates_counts_and_pressures():
    t, p, s, q = experiment()
    np.testing.assert_array_equal(s, [0, 500, 750, 1000, 1250, 1500])
    np.testing.assert_array_equal(
        q / 1000, [[1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]]
    )
    assert np.all(np.diff(t) > 0) and t[-1] == 2000
    np.testing.assert_array_equal(np.isfinite(p).sum(axis=0), [276, 314, 314])
    np.testing.assert_array_equal(t[np.isfinite(p).all(axis=1)][-200:], np.arange(10, 2001, 10))
    # Regression values from this forward model, independent of the article chart readings.
    shut = np.searchsorted(t, [1000, 1500, 1250])
    np.testing.assert_allclose(
        p[shut, np.arange(3)], [4446.78, 4404.33, 4293.95], rtol=0, atol=0.01
    )
    assert np.all(p[-1] > p[shut, np.arange(3)])


def test_early_radial_plateau_and_closed_volume_balance():
    links = models()
    # At 1 h the central well is near the infinite-radial derivative plateau.
    np.testing.assert_allclose(links[1][1].derivative(1.0), 70.6 / (167 * 30), rtol=0.011)
    # Late depletion per STB/day follows the reservoir voidage balance.
    lag = 10000.0
    target = 5.615 * lag / (24 * 10000 * 20000 * 30 * 0.1 * 3e-6)
    for i, row in enumerate(links):
        for j, response in enumerate(row):
            np.testing.assert_allclose(response.derivative(lag), target, rtol=1e-4)
            np.testing.assert_allclose(response.step(500.0), links[j][i].step(500.0))
