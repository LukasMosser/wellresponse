"""Check the diagnostic step formulas independently of the well-test model."""

import numpy as np
import pytest

from wellresponse.gauss_newton import damping_rows, direction, iterate


def quadratic(x):
    return x**2 - 1


def gradient(x):
    return np.diag(2 * x)


def test_changing_residual_length_is_rejected():
    def buggy(x):
        return quadratic(x) if x[0] == 2 else []

    with pytest.raises(ValueError, match="trial residual shape"):
        list(iterate(buggy, gradient, [2.0]))


def test_linear_ridge_step_penalizes_increment_only():
    j = np.array([[2.0, 1.0], [-1.0, 3.0], [1.0, -1.0]])
    y = np.array([1.0, 2.0, 3.0])
    initial = np.array([2.0, -1.0])
    mu = 2.5
    expected = np.linalg.solve(j.T @ j + mu * np.eye(2), j.T @ (y - j @ initial))
    start, state = iterate(
        lambda x: j @ x - y, lambda x: j, initial, method="lm", damping=mu, max_steps=1
    )
    np.testing.assert_array_equal(start.x, initial)
    assert (start.alpha, start.damping, start.trials, start.step_norm) == (0, 0, 0, 0)
    np.testing.assert_allclose(state.x, initial + expected)
    assert state.objective == pytest.approx(np.linalg.norm(j @ state.x - y) ** 2)
    assert state.step_norm == pytest.approx(np.linalg.norm(expected))
    assert state.gain == pytest.approx(1.0)
    assert (state.alpha, state.damping, state.trials) == (1, mu, 1)


def test_rank_deficient_minimum_norm_direction():
    # x + 2y = 3 is underdetermined, with a nonzero irreducible residual.
    j = np.array([[1.0, 2.0], [0.0, 0.0]])
    step = direction(j, np.array([-3.0, 4.0]))
    np.testing.assert_allclose(step, [0.6, 1.2])
    assert step @ [-2, 1] == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize(("method", "next_alpha"), [("halve", 1.0), ("reuse", 0.25)])
def test_backtrack_gain_and_next_trial(method, next_alpha):
    x0 = 0.05
    start, first, second = iterate(quadratic, gradient, [x0], method=method, max_steps=2)
    assert first.trials == 4
    assert first.alpha == 1 / 8
    delta = first.alpha * (1 - x0**2) / (2 * x0)
    assert first.x[0] == pytest.approx(x0 + delta)
    assert first.step_norm == pytest.approx(delta)
    predicted = (x0**2 - 1 + 2 * x0 * delta) ** 2
    assert first.gain == pytest.approx(
        (start.objective - first.objective) / (start.objective - predicted)
    )
    assert second.alpha == next_alpha
    assert second.trials == 1
    assert start.objective > first.objective > second.objective


def test_bounded_line_search_resolves_interior_and_checks_endpoint():
    x0 = 0.05
    _, state = iterate(quadratic, gradient, [x0], method="line", max_steps=1)
    assert state.alpha == pytest.approx(2 * x0 / (1 + x0), abs=1e-6)
    assert state.objective < 1e-9
    _, endpoint = iterate(lambda x: x - 1, lambda x: np.eye(1), [0.0], method="line")
    assert endpoint.alpha == 1
    assert endpoint.objective == 0


def test_lm_rejects_steps_by_resolving_then_reduces_damping():
    _, first, second = iterate(
        quadratic, gradient, [0.1], method="lm", damping=0.01, increase=10, decrease=2, max_steps=2
    )
    # With J=.2 and r=-.99, damping .01 and .1 both overshoot the positive root.
    assert (first.damping, first.trials, first.alpha) == (1, 3, 1)
    assert first.x[0] == pytest.approx(0.1 + 0.198 / 1.04)
    assert (second.damping, second.trials) == (0.5, 1)


@pytest.mark.parametrize("invalid", [np.inf, np.nan, FloatingPointError])
def test_nonfinite_trials_are_rejected(invalid):
    def residual(x):
        if x[0] > 1:
            if invalid is FloatingPointError:
                raise FloatingPointError("outside domain")
            return [invalid]
        return x - 2

    _, step = iterate(residual, lambda x: np.eye(1), [0.0], max_steps=1)
    assert (step.trials, step.alpha, step.objective) == (2, 0.5, 1.0)


def test_line_search_floor_and_no_strict_descent():
    def residual(x):
        return x - 1 if x[0] <= 1 / 1024 else np.array([np.inf])

    # The last permitted step succeeds once. Every subsequent trial is out of range.
    _, last = iterate(residual, lambda x: np.eye(1), [0.0])
    assert (last.alpha, last.trials) == (1 / 1024, 11)
    assert len(list(iterate(quadratic, gradient, [0.0]))) == 1


@pytest.mark.parametrize("metric", ["structured", "diagonal"])
def test_pressure_block_and_coupled_penalty(metric):
    pressure = np.array([[1.0, 2.0], [0.0, 3.0]])
    penalty = np.array([[1.0, -1.0], [1.0, -2.0]])
    j = np.vstack([pressure, penalty])
    r = np.array([1.0, -2.0, 0.3, 0.4])
    gram = np.diag(np.diag(pressure.T @ pressure)) + penalty.T @ penalty
    if metric == "diagonal":
        gram = np.diag(np.diag(gram))
    rows = damping_rows(j, metric, 2)
    np.testing.assert_allclose(rows.T @ rows, gram)
    expected = np.linalg.solve(j.T @ j + 0.75 * gram, -j.T @ r)
    _, state = iterate(
        lambda x: j @ x + r,
        lambda x: j,
        [0, 0],
        method="lm",
        metric=metric,
        n_pressure=2,
        damping=0.75,
        max_steps=1,
    )
    np.testing.assert_allclose(state.x, expected)


@pytest.mark.parametrize("frozen", [True, False])
def test_diagonal_damping_can_be_frozen(frozen):
    _, first, second = iterate(
        quadratic, gradient, [2.0], method="lm", metric="diagonal", max_steps=2, frozen=frozen
    )
    x = first.x[0]
    scale = 4 if frozen else 2 * x
    delta = -2 * x * (x**2 - 1) / ((2 * x) ** 2 + second.damping * scale**2)
    assert second.x[0] == pytest.approx(x + delta)


@pytest.mark.parametrize("mu", [-1, np.inf, np.nan])
def test_invalid_direction_damping(mu):
    with pytest.raises(ValueError):
        direction(np.eye(1), np.ones(1), mu)


@pytest.mark.parametrize("count", [None, True, 0, -1, 2, 3, 1.0])
def test_structured_requires_nonempty_pressure_and_penalty_blocks(count):
    with pytest.raises(ValueError, match="pressure"):
        damping_rows(np.eye(2), "structured", count)


@pytest.mark.parametrize(
    "options",
    [
        {"method": "unknown"},
        {"max_steps": -1},
        {"max_steps": True},
        {"max_steps": 2.5},
        {"method": "lm", "metric": "bad"},
        {"method": "lm", "damping": 0},
        {"method": "lm", "decrease": 0.9},
        {"method": "lm", "increase": 1},
        {"method": "lm", "increase": np.inf},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        list(iterate(quadratic, gradient, [2.0], **options))


@pytest.mark.parametrize(
    ("initial", "fun", "jac"),
    [
        ([np.nan], quadratic, gradient),
        ([[2.0]], quadratic, gradient),
        ([2.0], lambda x: [np.inf], gradient),
        ([2.0], lambda x: 1.0, gradient),
        ([2.0], quadratic, lambda x: [1.0]),
        ([2.0], quadratic, lambda x: [[np.nan]]),
    ],
)
def test_invalid_model(initial, fun, jac):
    with pytest.raises(ValueError):
        list(iterate(fun, jac, initial))


def test_custom_rectangular_metric_acts_on_the_step():
    def rows(j):
        np.testing.assert_allclose(j, np.diag([4.0, 6.0]))
        return [[1.0, -1.0]]

    _, step = iterate(quadratic, gradient, [2, 3], method="lm", metric=rows, max_steps=1)
    # The penalty couples the two coordinates through (d1 - d2)^2.
    expected = np.linalg.solve([[17.0, -1.0], [-1.0, 37.0]], [-12.0, -48.0])
    np.testing.assert_allclose(step.x, np.array([2, 3]) + expected)


@pytest.mark.parametrize("rows", [[1.0], [[1.0, 2.0]], [[np.inf]], [[np.nan]]])
def test_invalid_custom_damping_rows(rows):
    with pytest.raises(ValueError, match="damping rows"):
        list(iterate(quadratic, gradient, [2.0], method="lm", metric=lambda j: rows))


@pytest.mark.parametrize(("initial", "limit"), [(1.0, 50), (2.0, 0)])
def test_stationary_start_or_zero_budget_skips_jacobian(initial, limit):
    def unexpected_jacobian(x):
        pytest.fail("no step should be attempted")

    (start,) = iterate(quadratic, unexpected_jacobian, [initial], max_steps=limit)
    assert start.objective == (initial**2 - 1) ** 2
