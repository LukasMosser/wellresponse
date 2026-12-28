"""Joint fits, shared rate adjustments, zero links and experimental design."""

import numpy as np
import pytest

from wellresponse import averaged_step, fit, fit_multiwell


def experiment():
    starts = np.array([0.0, 2.0, 4.0, 6.0, 7.0, 9.0, 13.0, 16.0])
    rates = np.array(
        [
            [5.0, 0.0],
            [5.0, -3.0],
            [0.0, -2.0],
            [2.0, 0.0],
            [3.0, -2.0],
            [0.0, 0.0],
            [2.0, -4.0],
            [2.0, -3.0],
        ]
    )
    t = np.linspace(0.02, 20, 137)
    lag = t[:, None] - starts
    g = np.geomspace(0.08, 20.0, 8)
    d = np.array([g / (0.33 + g), 0.65 * g / (1.0 + g), 0.2 * g * g / (0.4 + g * g)])
    p = np.broadcast_to([80.0, 90.0], (len(t), 2)).copy()
    for i, j in np.ndindex(2, 2):
        v = averaged_step(lag, g, np.log(d[i if i == j else 2]), 0.35, power=1 if i == j else 2)
        p[:, i] -= v @ np.diff(rates[:, j], prepend=0.0)
    return t, p, starts, rates, g


def test_reciprocity_mixed_datums_missing_observations_and_signs():
    t, p, s, q, g = experiment()
    p[3::7, 1] = np.nan
    mask = np.isfinite(p)
    f = fit_multiwell(
        t, p, s, q, g, p0=[np.nan, 90.0], reciprocal=True, smoothness=1.0e-6, duration=0.35
    )
    assert f.parameter_count == 3 * len(g) + 1
    np.testing.assert_array_equal(f.derivative[0, 1], f.derivative[1, 0])
    np.testing.assert_array_equal(f.rates, q)
    np.testing.assert_allclose(f.predict(t)[mask], p[mask], atol=0.00015)
    np.testing.assert_allclose(f.predict(t), f.predicted, atol=1e-10)
    np.testing.assert_allclose(f.p0, [80.0, 90.0], atol=1e-4)
    assert f.unit_pressure[0, 1, 0] == pytest.approx(f.derivative[0, 1, 0] / 2)
    assert np.all(np.isnan(f.residuals[~mask]))


def test_permutation_and_shared_rate_adjustments():
    t, p, s, q, g = experiment()
    measured = q.copy()
    measured[2, 1] -= 0.15
    measured[4, 0] += 0.2
    rw = np.where(q == measured, np.inf, 0.02)
    opts = {"p0": [80.0, 90.0], "smoothness": 0.001, "duration": 0.35, "reciprocal": True}
    a = fit_multiwell(t, p, s, measured, g, rate_weight=rw, **opts)
    b = fit_multiwell(
        t, p, s, measured[:, ::-1], g, rate_weight=rw[:, ::-1], receiver_sources=[1, 0], **opts
    )
    assert a.parameter_count == 3 * len(g) + 2
    np.testing.assert_allclose(a.rates, b.rates[:, ::-1], atol=1.0e-5)
    np.testing.assert_allclose(a.derivative, b.derivative[:, ::-1], rtol=1.0e-4)
    np.testing.assert_allclose(a.predict(t), a.predicted, atol=1.0e-11)
    # A finite meter penalty pulls the fit toward noisy q, even on exact p.
    assert np.linalg.norm(a.rates - q) < 0.05 * np.linalg.norm(measured - q)
    nearly_exact = fit_multiwell(
        t, p, s, measured, g, rate_weight=rw * 1.0e-4, **(opts | {"smoothness": 1.0e-7})
    )
    np.testing.assert_allclose(nearly_exact.rates, q, atol=3.0e-6)
    assert a.terms["rates"] == pytest.approx(0.02 * np.sum((a.rates - measured) ** 2))


def test_disconnected_source_is_exactly_zero_and_fixed_rate_reduces_to_single_well():
    t, p, s, q, g = experiment()
    a = fit_multiwell(t, p, s, q, g, connected=np.eye(2, dtype=bool), duration=0.35)
    b = fit(t, p[:, 0], s, q[:, 0], g, duration=0.35)
    np.testing.assert_allclose(a.predicted[:, 0], b.predicted, atol=5e-5)
    assert not a.derivative[0, 1].any() and not a.unit_pressure[1, 0].any()
    other = q.copy()
    other[:, 1] *= 5
    np.testing.assert_allclose(a.predict(t, s, other)[:, 0], a.predicted[:, 0], atol=1e-8)
    with pytest.raises(ValueError, match="reciprocity"):
        fit_multiwell(t, p, s, q, g, connected=np.tri(2, dtype=bool), reciprocal=True)


def test_collinear_sources_are_flagged_and_upper_limits_are_observable():
    t, p, s, q, g = experiment()
    q[:, 1] = 2 * q[:, 0]
    a = fit_multiwell(t, p[:, :1], s, q, g, derivative_bounds=(0.00001, 0.016))
    assert any("dependent source" in w for w in a.warnings)
    assert any("bound" in w for w in a.warnings)
    assert a.derivative.max() <= 0.016 + 1.0e-12
    with pytest.raises(ValueError, match="both"):
        a.predict(t, s)
    with pytest.raises(ValueError, match="grid"):
        a.predict(t + 1)
    with pytest.raises(ValueError, match="sources"):
        a.predict(t, s, q[:, :1])


def test_observation_only_gauge_and_no_future_leak():
    t, p, s, q, g = experiment()
    train = t < 13.0
    a = fit_multiwell(
        t[train],
        p[train, :1],
        s[:6],
        q[:6],
        g,
        receiver_sources=[-1],
        interference_power=1.5,
        duration=0.35,
    )
    np.testing.assert_allclose(a.predict(t, s, q)[train], a.predicted, atol=1e-10)
    np.testing.assert_array_equal(a.power, np.full((1, 2), 1.5))
    assert any("Late" in w for w in a.warnings)


def test_two_wells_new_schedule():
    # Independently generated log1p and exponential-integral solutions.
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    f = Path(__file__).resolve().parents[1] / "examples" / "two_wells.py"
    spec = spec_from_file_location("two_wells", f)
    ex = module_from_spec(spec)
    spec.loader.exec_module(ex)
    model, _, _, qm, pred, truth = ex.experiment()
    assert np.sqrt(np.mean((pred - truth) ** 2)) < 0.06
    assert np.linalg.norm(model.rates - ex.RATES) < 0.1 * np.linalg.norm(qm - ex.RATES)
    np.testing.assert_array_equal(model.unit_pressure[0, 1], model.unit_pressure[1, 0])
