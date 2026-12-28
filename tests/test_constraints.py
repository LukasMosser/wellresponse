"""Analytic checks for the soft constraints and the complete projected Jacobian."""

import numpy as np
import pytest

from wellresponse import MultiwellConstraints, fit_multiwell
from wellresponse.constraints import ShapePenalty
from wellresponse.solver import _Profile

MAIN = np.array([0.01, 0.2, 2.0, 10.0, 50.0])
CROSS = np.array([0.1, 0.4, 1.0, 8.0, 50.0])
IDS = np.array([[0, 1], [1, 2]])
POWERS = np.array([1.0, 20.0, 1.0])


def penalty(**kwargs):
    return ShapePenalty(MAIN, IDS, POWERS, 0.3, MultiwellConstraints(CROSS, **kwargs))


def test_shared_unit_line_has_zero_shape_error_at_every_scale():
    shape = penalty(late_start=3.0, weight=1.0)
    z = np.log(shape.grids).ravel()
    for offset in (0.0, -8.0, 5.0):
        parts = shape.evaluate(z + offset)
        for key in ("slopes", "crossing", "late"):
            np.testing.assert_allclose(parts[key], 0.0, atol=1.0e-13)
    # Distinct parallel lines satisfy the slope condition but fail convergence.
    z[5:10] -= 1
    assert np.linalg.norm(shape.evaluate(z)["late"]) > 0.1


def test_crossing_at_a_self_knot_between_interference_knots():
    shape = penalty(weight=1.0)
    z = np.zeros(shape.grids.shape)
    z[0, 1] = -1.0  # a dip exactly at lag 0.2
    z[1] = -0.8
    # Both adjacent interference knots are below the self curve.
    at_cross = np.interp(np.log(CROSS), np.log(MAIN), z[0])
    assert np.all(z[1] < at_cross)
    excess = shape.evaluate(z.ravel())["crossing"]
    assert np.count_nonzero(excess) == 1
    assert max(excess) == pytest.approx(0.2)


def test_hinge_penalty_is_zero_on_the_feasible_side():
    shape = penalty(weight=2.0, crossing=False)
    z = np.log(shape.grids) * np.array([[-1.5], [-2.0], [0.4]])
    r = shape.evaluate(z.ravel())
    assert set(r) == {"curvature", "slopes"}
    # Four self slopes exceed the lower limit by 0.5 and four cross
    # slopes violate the zero lower bound by 2.
    assert r["slopes"] @ r["slopes"] == pytest.approx(2 * 4 * (0.5**2 + 2**2))


@pytest.mark.parametrize("duration", [0.0, 0.3])
@pytest.mark.parametrize("curvature", ["angle", "normalized_slope", "slope_change"])
def test_projected_jacobian_with_active_constraints_gaps_and_priors(duration, curvature):
    rng = np.random.default_rng(302)
    t = np.linspace(0.0, 35.0, 46)
    p = rng.normal(50, 1, (len(t), 2))
    p[::5, 1] = np.nan
    q = np.array([[3.0, -2.0], [0.0, -2.0], [1.0, 0.0]])
    settings = MultiwellConstraints(
        CROSS, late_start=4.0, weight=0.2, interference_smoothness=0.7, curvature=curvature
    )
    problem = _Profile(
        t,
        p,
        np.array([0.0, 12.0, 21.0]),
        q,
        MAIN,
        np.array([51.0, np.nan]),
        np.array([[np.inf, 0.8], [0.6, 0.3], [1.0, 0.9]]),
        np.ones_like(p),
        "curvature",
        0.4,
        IDS,
        POWERS,
        duration,
        constraints=settings,
        p0_weight=np.array([1.5, np.inf]),
    )
    z = rng.normal(0.0, 1.8, problem.n)
    blocks = problem.regularization(z)
    assert all(np.any(r) for r in blocks.values())
    jac = problem.evaluate(z, jacobian=True)
    for _ in range(4):
        v = rng.normal(size=len(z))
        # Interval averaging already subtracts similar integrals. A wider
        # five-point stencil reduces cancellation while keeping O(h^4) error.
        h = 5.0e-4
        delta = h * v
        inner = problem.evaluate(z + delta) - problem.evaluate(z - delta)
        outer = problem.evaluate(z + 2 * delta) - problem.evaluate(z - 2 * delta)
        fd = (8 * inner - outer) / (12 * h)
        np.testing.assert_allclose(jac @ v, fd, atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize(
    "options",
    [
        {"late_start": 50.0},
        {"late_start": 0.001},
        {"late_slope": -1.0},
        {"weight": -1.0},
        {"interference_smoothness": np.nan},
        {"curvature": "unknown"},
        {"history_nodes": 1},
        {"history_nodes": 5},
        {"history_nodes": 3.5},
    ],
)
def test_invalid_constraints(options):
    with pytest.raises(ValueError):
        MultiwellConstraints(CROSS, **options)


@pytest.mark.parametrize(
    "bad",
    [
        {"reciprocal": False},
        {"connected": np.eye(2, dtype=bool)},
        {"receiver_sources": [1, 0]},
        {"penalty": "slope"},
        {"p0_weight": 1.0},
        {"p0_weight": -1.0},
        {"constraints": MultiwellConstraints(CROSS[1:])},
        {"constraints": MultiwellConstraints(CROSS * 2)},
    ],
)
def test_invalid_group_grids_and_datum_priors(bad):
    opts = {"reciprocal": True, "constraints": MultiwellConstraints(CROSS)} | bad
    with pytest.raises(ValueError):
        fit_multiwell([0.1, 2.0, 3.0], np.ones((3, 2)), [0.0, 1.0], np.eye(2), MAIN, **opts)
