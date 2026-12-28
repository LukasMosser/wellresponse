"""Check the local GCV calculation independently of the benchmark scores."""

import numpy as np
import pytest
from scipy.linalg import block_diag

from wellresponse import MultiwellConstraints, design, fit, fit_multiwell, penalty, step_jacobian
from wellresponse.smoothing import _effective_df, choose_smoothing


def example():
    t = np.geomspace(0.05, 60, 85)
    starts, rates = np.array([0, 7, 15]), np.array([1.0, 0.0, 1.4])
    grid = np.geomspace(0.05, 60, 10)
    z = np.log(grid / (1 + grid))
    p = 105 - design(t, starts, grid, z) @ rates
    p += np.random.default_rng(5153).normal(0, 0.01, len(p))
    return t, p, starts, rates, grid


@pytest.mark.parametrize("kind", ["curvature", "slope"])
def test_gcv_against_explicit_joint_hat_matrix(kind):
    # Use independently assembled direct derivatives of the fitted pressure,
    # including one uncertain rate and a pressure datum with a finite prior.
    t, p, starts, q, grid = example()
    p[2:8] = np.nan
    w = np.linspace(2, 4, len(t))
    options = {
        "p0": 104.95,
        "p0_weight": 8.0,
        "rate_weight": [np.inf, 1.0, 24.0],
        "pressure_weight": w,
        "penalty": kind,
    }
    m = fit(t, p, starts, q, grid, smoothness="auto", **options)
    best = min((r for r in m.smoothing_path if r.score is not None), key=lambda r: r.score)
    assert best.smoothness == m.smoothness
    assert len(m.smoothing_path) in (10, 11)
    direct = fit(t, p, starts, q, grid, smoothness=m.smoothness, **options)
    assert not direct.smoothing_path
    np.testing.assert_allclose(m.predicted, direct.predicted, atol=1e-11)
    mask = np.isfinite(p)
    n = int(mask.sum())
    dz = step_jacobian(t[mask, None] - starts, grid, m.log_derivative)
    shape = -np.einsum("ijk,j->ik", dz, np.diff(m.rates, prepend=0))
    dq = -design(t[mask], starts, grid, m.log_derivative)[:, -1]
    j = np.column_stack([shape, np.ones(n), dq]) * np.sqrt(w[mask, None])
    d, _ = penalty(grid, kind)
    extra = block_diag(np.sqrt(m.smoothness) * d, np.sqrt(8), np.sqrt(24))
    # Small reference only. The production implementation uses a thin SVD.
    hat = j @ np.linalg.solve(j.T @ j + extra.T @ extra, j.T)
    df = np.trace(hat)
    rss = np.sum(w[mask] * (p[mask] - m.predicted[mask]) ** 2)
    assert best.pressure_cost == pytest.approx(rss)
    assert best.effective_df == pytest.approx(df, abs=1e-7)
    assert best.score == pytest.approx((rss / n) / (1 - df / n) ** 2)
    assert m.terms["pressure"] == pytest.approx(rss)


def test_rank_deficient_df_and_unpenalized_intercept():
    # Two collinear pressure columns and one penalized orthogonal column.
    raw = np.array([[1.0, 2.0, 1.0], [1.0, 2.0, -1.0], [0.0, 0.0, 2.0]])
    assert _effective_df(raw, 2) == pytest.approx(1 + 2 / 6)
    assert _effective_df(raw[:, :0], 2) == 0


def test_unit_conversion_and_unknown_datum():
    t, p, starts, q, grid = example()
    base = fit(t, p, starts, q, grid, smoothness="auto")
    converted = fit(t, 10 * p + 30, starts, 3 * q, grid, smoothness="auto", pressure_weight=4)
    assert converted.smoothness == pytest.approx(400 * base.smoothness)
    np.testing.assert_allclose(converted.predicted, 10 * base.predicted + 30, atol=1e-6)
    assert converted.p0 == pytest.approx(10 * base.p0 + 30)
    assert all(
        a.smoothness < b.smoothness for a, b in zip(base.smoothing_path, base.smoothing_path[1:])
    )


def test_joint_weight_and_iteration_callback_only_for_selected_fit():
    t, p, starts, q, grid = example()
    args = t, np.column_stack((p, 2 * p)), starts, np.column_stack((q, 2 * q)), grid
    options = {"connected": np.eye(2, dtype=bool), "p0": [105.0, 210.0]}
    history = []
    m = fit_multiwell(
        *args, **options, smoothness="auto", on_iteration=lambda z, c: history.append(c)
    )
    replay = []
    fit_multiwell(
        *args, **options, smoothness=m.smoothness, on_iteration=lambda z, c: replay.append(c)
    )
    assert history == replay
    assert history[-1] == pytest.approx(m.terms)
    assert m.smoothness > 0 and not np.any(m.derivative[0, 1])
    with pytest.raises(ValueError, match="MultiwellConstraints"):
        fit_multiwell(*args, smoothness="auto", constraints=MultiwellConstraints(grid))


def test_failure_and_saturation_are_not_silently_scored():
    p = np.arange(5.0)[:, None]
    w = np.ones_like(p)

    def evaluate(value):
        if value < 1e-5:
            raise RuntimeError("did not converge")
        if value > 1:
            return 0.0, np.eye(len(p))
        return 1.0, np.ones_like(p)

    selected, path = choose_smoothing(p, w, w, evaluate)
    assert path[0].error == "did not converge" and path[0].score is None
    assert "residual degree" in path[-1].error and path[-1].score is None
    assert selected == max(row.smoothness for row in path if row.score is not None)
    with pytest.raises(RuntimeError, match="two successful"):
        choose_smoothing(p, w, w, lambda value: (0, np.eye(len(p))))


def test_insufficient_signal_and_invalid_options():
    t, p, s, q, g = example()
    with pytest.raises(ValueError, match="varying pressure"):
        fit(t, 0 * p, s, q, g, smoothness="auto")
    with pytest.raises(ValueError, match="smoothness"):
        fit(t, p, s, q, g, smoothness="automatic")
    with pytest.raises(RuntimeError, match="two successful"):
        fit(t, p, s, q, g, smoothness="auto", max_nfev=1)
