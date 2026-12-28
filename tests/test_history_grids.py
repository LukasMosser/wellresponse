"""Check initialization, per-link grids, log slope residuals and case replay."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from wellresponse import MultiwellConstraints, fit, fit_multiwell
from wellresponse.cli import main


def inputs():
    # Gauge 1 stops recording earlier. Source 2 begins producing later.
    t = np.arange(0, 31, 0.25)
    s = np.array([0.0, 2.0, 7.0, 10.0, 15.0])
    q = np.array([[1, 0], [1, 2], [0, 1], [2, 0], [1, 1]], float)
    age = np.maximum(t[:, None] - s, 0.0)
    drop = np.log1p(age) @ np.diff(q, axis=0, prepend=0.0)
    p = 50.0 - drop @ np.array([[0.7, 0.2], [0.2, 0.3]])
    p[t > 24.0, 0] = np.nan
    return t, p, s, q


def solve(*, on_iteration=None, **opts):
    g = np.r_[np.geomspace(0.1, 32, 6), 40.0, 60.0]
    h = np.r_[np.geomspace(1, 32, 6), 40.0, 60.0]
    config = {
        "interference_grid": h,
        "late_start": 40.0,
        "history_nodes": 6,
        "curvature": "slope_change",
        "interference_smoothness": 0.025,
    }
    return fit_multiwell(
        *inputs(),
        g,
        p0=50.0,
        reciprocal=True,
        initial="plateau",
        smoothness=0.04,
        constraints=MultiwellConstraints(**(config | opts)),
        on_iteration=on_iteration,
    )


@pytest.fixture(scope="module")
def m():
    return solve()


def test_spe_plateau_and_explicit_cross_assumption(m):
    t, p, s, q = inputs()
    # Assemble the flat log-response rectangles directly, neglecting storage only here.
    first = 0.1
    integral = np.log(np.maximum(t[:, None] - s, first) / first)
    cells = integral - np.column_stack([integral[:, 1:], np.zeros(len(t))])
    levels = []
    for i in (0, 1):
        use = np.isfinite(p[:, i])
        x = cells[use] @ q[:, i]
        c = np.linalg.lstsq(x[:, None], 50.0 - p[use, i], rcond=None)[0][0]
        levels.append(c)
        np.testing.assert_allclose(m.initial_derivative[i, i], c)
    np.testing.assert_allclose(m.initial_derivative[0, 1], 0.5 * np.sqrt(np.prod(levels)))
    np.testing.assert_array_equal(m.initial_derivative[0, 1], m.initial_derivative[1, 0])


def test_iteration_snapshots_do_not_change_solution(m):
    history = []
    traced = solve(on_iteration=lambda z, terms: history.append((z, terms)))
    np.testing.assert_array_equal(traced.log_derivative, m.log_derivative)
    assert traced.nfev == m.nfev
    assert 1 < len(history) <= m.nfev
    np.testing.assert_allclose(np.exp(history[0][0]), m.initial_derivative)
    np.testing.assert_array_equal(history[-1][0], m.log_derivative)
    assert history[-1][1] == pytest.approx(m.terms)
    assert np.all(np.diff([sum(terms.values()) for _, terms in history]) <= 0)
    history[-1][0][:] = 0
    np.testing.assert_array_equal(traced.log_derivative, m.log_derivative)
    with pytest.raises(TypeError, match="on_iteration"):
        solve(on_iteration=True)


def test_history_grids_and_slope_cost(m):
    t, _, _, _ = inputs()
    end = t.max()
    total = 0.0
    for i, j, a, last, w, power in [
        (0, 0, 0.1, 24.0, 0.04, 1.0),
        (0, 1, 1.0, end, 0.05, 20.0),
        (1, 1, 0.1, end - 2.0, 0.04, 1.0),
    ]:
        grid = np.r_[np.geomspace(a, last, 6), 40.0, 60.0]
        np.testing.assert_allclose(m.grid_for(i, j), grid)
        np.testing.assert_allclose(m.grid_for(j, i), grid)
        np.testing.assert_allclose(m.derivative_at(grid, i, j), m.derivative[i, j])
        slopes = np.diff(np.log(m.derivative[i, j])) / np.diff(np.log(grid))
        total += w * np.sum(np.diff(slopes, prepend=power) ** 2)
    assert m.terms["curvature"] == pytest.approx(total)
    np.testing.assert_allclose(m.predict(t), m.predicted, atol=1e-10)
    np.testing.assert_allclose(
        m.predict(m.grid_for(1, 1), [0.0], [[0.0, 1.0]])[:, 1], 50.0 - m.unit_pressure[1, 1]
    )


def test_single_plateau_is_optional_and_visible():
    t = np.arange(1.0, 21.0)
    m = fit(t, 100.0 - 0.5 * np.log(t), [0.0], [1.0], [1.0, 4.0, 20.0], initial="plateau")
    np.testing.assert_allclose(m.initial_derivative, 0.5)
    with pytest.raises(ValueError, match="positive self plateau"):
        fit(t, 100.0 + t, [0.0], [1.0], [1.0, 4.0, 20.0], p0=100.0, initial="plateau")
    with pytest.raises(ValueError, match="point readings"):
        fit(t, 100.0 - t, [0.0], [1.0], [1.0, 4.0, 20.0], initial="plateau", duration=1.0)


def test_grid_configuration_errors():
    with pytest.raises(ValueError, match="matching tail"):
        solve(interference_grid=np.r_[np.geomspace(1, 32, 6), 39.0, 60.0])
    with pytest.raises(ValueError, match="horizon"):
        solve(history_nodes=3)
    t, p, s, q = inputs()
    q[:, 0] = 0.0
    with pytest.raises(ValueError, match="every source"):
        fit_multiwell(
            t,
            p,
            s,
            q,
            [0.5, 20.0, 60.0],
            p0=50.0,
            reciprocal=True,
            constraints=MultiwellConstraints([1.0, 20.0, 60.0], history_nodes=2),
        )


def test_synthetic_case_and_exported_knots(tmp_path):
    case = Path(__file__).resolve().parents[1] / "examples/cases/cumming.json"
    assert main(["run", str(case), "-o", str(tmp_path / "test"), "--only", "buildups"]) == 0
    folder = tmp_path / "test/buildups"
    with (folder / "response.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 9 * 32
    assert sum(int(r["beyond_history"]) for r in rows) == 18
    assert all(float(r["initial_derivative"]) > 0 for r in rows)
    with (folder / "prediction.csv").open() as file:
        predictions = [r for r in csv.DictReader(file) if r["receiver"] == "p3_psia"]
    # A regression envelope for a sampled threshold, independent of PDF libraries.
    first = next(float(r["time"]) for r in predictions if float(r["predicted"]) <= 4999.0)
    assert 2500.0 < first < 3200.0
    info = json.loads((folder / "diagnostics.json").read_text())
    assert sum(info["readings_used"]) == 313
    assert info["pressure_rms"] < 0.1
