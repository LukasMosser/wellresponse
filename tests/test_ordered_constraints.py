"""Count reciprocal shape violations independently of the three fitted curves."""

import json

import numpy as np
import pytest

from wellresponse import MultiwellConstraints
from wellresponse.cli import main
from wellresponse.constraints import ShapePenalty

GRID = np.exp([0.0, 1.0, 2.0])
# Curves 11, 12=21, 22. The log-lag spacing is one, so differences are slopes.
Z = np.array([[0.0, 2.0, 2.25], [1.0, -1.0, 3.0], [0.5, 0.0, -1.5]]).ravel()


def build(mode, **kwargs):
    settings = MultiwellConstraints(
        GRID,
        weight=0.003,
        constraint_scaling="cumming",
        curvature="slope_change",
        interference_smoothness=0.1,
        late_start=GRID[1],
        late_mode=mode,
        **kwargs,
    )
    return ShapePenalty(GRID, np.array([[0, 1], [1, 2]]), np.array([1, 20, 1]), 0.3, settings)


@pytest.mark.parametrize("mode", ["line", "terminal", "reference"])
@pytest.mark.parametrize("copies", [1, 2])
def test_hand_costs_and_tolerance_counts_including_inactive_rows(mode, copies):
    shape = build(mode) if copies == 1 else build(mode, ordered_constraints=True)
    # Two bounds per self slope, one per interference slope. Compare each
    # interference curve to both main curves at all three knots.
    ns, nv = 8 + 2 * copies, 6 * copies
    slopes = 1**2 + 0.5**2 + copies * 2**2
    crossing = copies * (1**2 + 0.75**2 + 0.5**2 + 4.5**2)
    if mode == "line":
        # Duplicate the cross before eliminating the common intercept.
        values = np.array([2, 1.25, 0, -2.5] + [-1, 2] * copies)
        late = np.sum((values - values.mean()) ** 2)
        nv += 2 * len(values)
    else:
        # Two inequalities per equality. The reference slope is never
        # compared to itself. Endpoints always use well 1 as reference.
        nv += 2 * (1 + copies)
        late = 3.75**2 + copies * 0.75**2
        if mode == "terminal":
            ns += 2 * (2 + copies)
            late += 0.75**2 + 2.5**2 + copies * 3**2
        else:
            ns += 2 * (1 + copies)
            late += 1.75**2 + copies * 3.75**2
    assert (shape.slope_rows, shape.value_rows) == (ns, nv)
    weight = 0.003 * (ns + nv) / (ns * 0.01**2 + nv * 0.1**2)
    assert shape.effective_weight == pytest.approx(weight)
    parts = shape.evaluate(Z)
    for key, cost in (("slopes", slopes), ("crossing", crossing), ("late", late)):
        assert parts[key] @ parts[key] == pytest.approx(weight * cost)
    # Curvature already includes both cross directions in both conventions.
    bends = 0.3 * (1 + 1.75**2 + 1.5**2 + 1) + 2 * 0.1 * (22**2 + 6**2)
    assert parts["curvature"] @ parts["curvature"] == pytest.approx(bends)
    assert shape.n == 9
    if copies == 1:
        explicit = build(mode, ordered_constraints=False).evaluate(Z)
        for key in parts:
            np.testing.assert_array_equal(parts[key], explicit[key])


@pytest.mark.parametrize("mode", ["line", "terminal", "reference"])
def test_ordered_jacobian_away_from_hinges(mode):
    shape = build(mode, ordered_constraints=True, late_epsilon=0 if mode == "line" else 0.1)
    analytic = shape.evaluate(Z, jacobian=True)
    h = 1e-6
    for i, delta in enumerate(h * np.eye(Z.size)):
        plus, minus = shape.evaluate(Z + delta), shape.evaluate(Z - delta)
        for key, matrix in analytic.items():
            fd = (plus[key] - minus[key]) / (2 * h)
            np.testing.assert_allclose(matrix[:, i], fd, atol=2e-9, rtol=1e-7)


def test_case_runner_passes_ordered_flag_and_keeps_reciprocal_parameter_count(tmp_path):
    # Identical unit-slope responses give zero violations. All rows still count.
    (tmp_path / "p.csv").write_text(
        "time,p1,p2\n" + "".join(f"{i},{20 - i},{20 - i}\n" for i in range(1, 9))
    )
    (tmp_path / "q.csv").write_text("start,q1,q2\n0,1,0\n4,0,1\n")
    grid = [1, 4, 8]
    case = {
        "pressure": "p.csv",
        "rates": "q.csv",
        "defaults": {"grid": grid, "initial": grid, "p0": 20, "interference_power": 1},
        "runs": [
            {
                "name": name,
                "method": "constrained",
                "constraints": {"interference_grid": grid, **options},
            }
            for name, options in [("default", {}), ("ordered", {"ordered_constraints": True})]
        ],
    }
    config = tmp_path / "case.json"
    config.write_text(json.dumps(case))
    out = tmp_path / "out"
    assert main(["run", str(config), "-o", str(out)]) == 0
    for name, counts in [("default", [10, 6]), ("ordered", [12, 12])]:
        info = json.loads((out / name / "diagnostics.json").read_text())
        assert info["constraint_rows_slope_value"] == counts
        assert info["parameter_count"] == 9
        assert info["objective"] < 1e-20


@pytest.mark.parametrize("bad", [1, "true", None])
def test_ordered_constraints_requires_a_boolean(bad):
    with pytest.raises(TypeError):
        MultiwellConstraints(GRID, ordered_constraints=bad)
