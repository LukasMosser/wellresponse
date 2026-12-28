"""SPE 195271-MS shape calibration and separate late-time comparisons."""

import numpy as np
import pytest

from wellresponse import MultiwellConstraints
from wellresponse.constraints import ShapePenalty

MAIN = np.array([1.0, 2.0, 4.0, 8.0])
CROSS = np.array([1.5, 3.0, 4.0, 8.0])
IDS = np.array([[0, 1], [1, 2]])
POWERS = np.array([1.0, 20.0, 1.0])


def build(**options):
    settings = MultiwellConstraints(CROSS, **options)
    return ShapePenalty(MAIN, IDS, POWERS, 0.3, settings)


@pytest.mark.parametrize(
    "mode, late_slopes, late_values", [("terminal", 12, 4), ("reference", 10, 4), ("line", 0, 20)]
)
def test_one_weight_from_all_inequalities_including_inactive(mode, late_slopes, late_values):
    shape = build(constraint_scaling="cumming", weight=0.003, late_start=2, late_mode=mode)
    # Three segments per response. Each self has two bounds, the cross one.
    # Each crossing comparison uses lags 1.5, 2, 3, 4, 8. Six segments start
    # at or after 2, with one less comparison when the last self slope is the target.
    ns, nv = 15 + late_slopes, 10 + late_values
    assert (shape.slope_rows, shape.value_rows) == (ns, nv)
    expected = 0.003 / np.mean([0.01**2] * ns + [0.1**2] * nv)
    assert shape.effective_weight == pytest.approx(expected)
    z = np.zeros_like(shape.grids)
    z[1] += 1
    # Only the ten crossing rows are violated in this block.
    np.testing.assert_allclose(
        shape.evaluate(z.ravel())["crossing"], np.full(10, np.sqrt(expected))
    )


@pytest.mark.parametrize(
    "mode, errors",
    [
        ("terminal", [-0.5, -0.25, -1.5, -1.5, 0.5, 0.5, 0.8, -0.8]),
        ("reference", [-0.25, -1.25, -1.25, 0.75, 0.75, 0.8, -0.8]),
    ],
)
def test_paired_hinges_with_deadband_and_distinct_knot_times(mode, errors):
    shape = build(
        slopes=False,
        crossing=False,
        late_start=2,
        late_mode=mode,
        late_slope=0.75,
        late_epsilon=0.2,
        weight=4,
    )
    # The first segment on every response starts before the chosen cutoff.
    slopes = np.array([[8, 0.25, 0.5], [7, -0.75, -0.75], [6, 1.25, 1.25]])
    z = np.column_stack([np.zeros(3), np.cumsum(slopes * np.diff(np.log(shape.grids)), axis=1)])
    z += (np.array([0, 0.8, -0.8]) - z[:, -1])[:, None]
    residual = shape.evaluate(z.ravel())["late"]
    error = np.array(errors)
    np.testing.assert_allclose(residual, 2 * np.maximum(np.r_[error, -error] - 0.2, 0), atol=1e-13)


def test_reference_uses_first_well_even_if_its_curve_is_stored_last():
    settings = MultiwellConstraints(
        CROSS, slopes=False, crossing=False, late_start=3, late_mode="reference", weight=1
    )
    shape = ShapePenalty(MAIN, np.array([[2, 1], [1, 0]]), POWERS, 0.1, settings)
    # At lag 3 only the cross has two eligible segments. Both self curves
    # have one, but the terminal slope of the first well is the reference.
    z = np.log(shape.grids / 8) * np.array([[1.5], [0.5], [0.25]])
    expected = (1.5 - 0.25) ** 2 + 2 * (0.5 - 0.25) ** 2
    assert np.sum(shape.evaluate(z.ravel())["late"] ** 2) == pytest.approx(expected)
    assert (shape.slope_rows, shape.value_rows) == (6, 4)


def test_only_endpoint_constraints_survive_a_cutoff_in_the_last_segment():
    shape = build(
        slopes=False,
        crossing=False,
        late_mode="terminal",
        late_start=6,
        constraint_scaling="cumming",
        weight=0.1,
    )
    assert (shape.slope_rows, shape.value_rows) == (0, 4)
    assert shape.effective_weight == pytest.approx(10)
    residual = shape.evaluate(np.repeat([0.0, 2.0, -1.0], 4))["late"]
    assert residual @ residual == pytest.approx(50)


@pytest.mark.parametrize("mode", ["line", "terminal", "reference"])
def test_analytic_shape_jacobian_against_independent_finite_differences(mode):
    shape = build(
        late_mode=mode,
        late_start=2,
        constraint_scaling="cumming",
        late_epsilon=0 if mode == "line" else 0.03,
    )
    z = np.random.default_rng(731).normal(size=shape.n)
    analytic = np.vstack(list(shape.evaluate(z, jacobian=True).values()))

    def residual(x):
        return np.concatenate(list(shape.evaluate(x).values()))

    step = 1e-6
    fd = np.column_stack(
        [(residual(z + v) - residual(z - v)) / (2 * step) for v in step * np.eye(shape.n)]
    )
    np.testing.assert_allclose(analytic, fd, rtol=1e-7, atol=2e-9)


def test_legacy_line_keeps_signed_centered_residuals_and_direct_weight():
    shape = build(weight=0.25, late_start=2, late_slope=0.5)
    assert shape.effective_weight == 0.25
    z = np.log(shape.grids / 2) * 0.5 + np.array([[0.0], [1.0], [3.0]])
    values = np.repeat([0.0, 1.0, 3.0], [3, 4, 3])
    np.testing.assert_allclose(shape.evaluate(z.ravel())["late"], 0.5 * (values - values.mean()))
    disabled = build(weight=0, constraint_scaling="cumming", late_mode="terminal", late_start=2)
    assert disabled.effective_weight == 0 and not disabled.blocks
    no_rows = build(constraint_scaling="cumming", slopes=False, crossing=False)
    assert no_rows.effective_weight == 0 and not no_rows.blocks


@pytest.mark.parametrize(
    "bad",
    [
        {"constraint_scaling": "rowwise"},
        {"late_mode": "constant"},
        {"late_epsilon": -1},
        {"late_epsilon": np.nan},
        {"late_epsilon": np.inf},
        {"late_epsilon": True},
        {"late_epsilon": [0.1]},
        {"late_mode": "line", "late_epsilon": 0.1},
    ],
)
def test_invalid_options(bad):
    with pytest.raises(ValueError, match=next(reversed(bad))):
        build(**bad)
