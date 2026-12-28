"""Independent checks of SPE 166458 Eq. 14 and of the new initialization."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from wellresponse import MultiwellConstraints, fit, fit_multiwell
from wellresponse.cli import main

ROOT = Path(__file__).resolve().parents[1]


def line_case(**kwargs):
    t = np.arange(1.0, 31.0)
    s = np.array([0.0, 4.0, 18.0])
    q = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    lag = np.maximum(t[:, None] - s, 0.0)
    draw = np.log1p(lag) @ np.diff(q, axis=0, prepend=0.0)
    p = 20 - draw @ np.array([[1.0, 0.05], [0.05, 0.6]])
    p[:4, 1] = np.nan
    controls = {
        "initial": "line_source",
        "p0": 20.0,
        "pressure_weight": 1000,
        "pressure_target": 1.0,
        "constraints": MultiwellConstraints(
            [1.0, 2.0, 5.0, 10.0, 40.0, 100.0],
            late_start=40.0,
            late_mode="terminal",
            constraint_scaling="cumming",
            curvature="slope_change",
        ),
    }
    return fit_multiwell(
        t, p, s, q, [0.1, 0.2, 1.0, 5.0, 40.0, 100.0], reciprocal=True, **(controls | kwargs)
    )


def test_line_source_nodes_and_starting_pressure():
    history = []
    m = line_case(
        line_source_time=[[0, 5], [5, 0]],
        line_source_level=0.13,
        on_iteration=lambda z, parts: history.append(parts),
    )
    expected = 0.13 * np.exp(-5.0 / m.grid_for(1, 0))
    for i in (0, 1):
        np.testing.assert_allclose(m.initial_derivative[i, 1 - i], expected)
        assert np.ptp(m.initial_derivative[i, i]) == 0
    assert m.constraint_weight == pytest.approx(
        0.001 * sum(m.constraint_rows) / np.dot(m.constraint_rows, [0.01**2, 0.1**2])
    )
    assert m.terms["pressure"] == pytest.approx(
        1000 * np.nansum(m.residuals**2) / m.pressure_divisor
    )
    assert history[0]["pressure"] > 0


def test_tangent_default_and_floor():
    m = line_case()
    amp = 0.5 * np.sqrt(m.initial_derivative[0, 0, 0] * m.initial_derivative[1, 1, 0])
    np.testing.assert_allclose(
        m.initial_derivative[1, 0], amp * np.exp(-20.0 / m.grid_for(1, 0)), atol=0
    )
    clipped = line_case(line_source_time=100.0)
    assert any("clipped" in w for w in clipped.warnings)
    assert np.log(clipped.initial_derivative[1, 0, 0]) == pytest.approx(-70.0)


@pytest.mark.parametrize("p0", [None, 10.0])
def test_initial_gap_is_unprofiled_and_frozen(p0):
    # On a flat unit derivative, the storage interval contributes exactly
    # one unit at t=1. The observed rate rises from 2 to 3 at hour 5.
    t = np.arange(1.0, 10.0)
    p = np.array([9.0, 8.0, np.nan, 7.0, 6.0, 6.0, 6.0, 5.0, 5.0])
    target = np.linspace(1.0, 2.0, len(p))
    datum = np.nanmax(p) if p0 is None else p0
    delta = p - datum + 2 * (1 + np.log(t)) - target
    delta[t > 5] += 1 + np.log(t[t > 5] - 5)
    divisor = np.nansum(delta**2)
    m = fit(
        t,
        p,
        [0, 5],
        [2, 3],
        [1, 2, 5, 10],
        p0=p0,
        rate_weight=0.4,
        initial=1.0,
        pressure_target=target,
        pressure_weight=1000.0,
    )
    assert abs(m.rates[0] - 2) > 0.001
    assert m.pressure_divisor == pytest.approx(divisor)
    assert m.terms["pressure"] == pytest.approx(1000 * np.nansum(m.residuals**2) / divisor)


def test_zero_gap_is_an_error():
    with pytest.raises(ValueError, match="nonzero gap"):
        fit([1, 1], [9, 9], [0], [1], [1, 2], initial=1.0, p0=10.0, pressure_target=0.0)


@pytest.mark.parametrize(
    "args",
    [
        {"line_source_level": -1.0},
        {"line_source_time": [[0.0, 3.0], [2.0, 0.0]]},
        {"line_source_time": np.inf},
        {"initial": "plateau", "line_source_time": 5.0},
        {"pressure_target": np.nan},
    ],
)
def test_bad_controls(args):
    with pytest.raises(ValueError):
        line_case(**args)


def test_2019_cli_outputs_record_effective_weights(tmp_path):
    case = ROOT / "examples/cases/cumming-papers.json"
    out = tmp_path / "check"
    assert main(["run", str(case), "-o", str(out), "--only", "buildups"]) == 0
    folder = out / "buildups"
    d = json.loads((folder / "diagnostics.json").read_text())
    assert d["effective_constraint_weight"] > 0.1
    with (folder / "pressure.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["used"] == "1"]
    assert len(rows) == 313
    w = 1000 / d["pressure_gap_squared"]
    assert all(float(r["weight"]) == pytest.approx(w, abs=1.0e-15) for r in rows)
    assert d["terms"]["pressure"] == pytest.approx(w * sum(float(r["residual"]) ** 2 for r in rows))
    assert sum(d["pressure_cost_by_receiver"]) == pytest.approx(d["terms"]["pressure"])


def records(suffix):
    with (ROOT / "results" / f"paper_{suffix}.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_isolated_crossing_from_exported_knots_and_trace():
    rows = [
        r
        for r in records("knots")
        if r["pair"] == "13" and r["data"] == "thesis" and r["case"] == "scaled"
    ]
    x, z = np.log([[float(r[k]) for r in rows] for k in ("hour", "derivative")])

    def drawdown(t):
        end = np.log(t)
        integral = quad(
            lambda u: np.exp(np.interp(u, x, z)),
            x[0],
            end,
            points=x[(x > x[0]) & (x < end)],
            epsabs=1e-13,
        )[0]
        return 1000 * (integral + np.exp(z[0]) / 20)

    fits = records("fits")
    row = next(r for r in fits if r["case"] == "scaled" and r["data"] == "thesis")
    assert len(x) == 32
    for key, level in [("hour_0p1psi", 0.1), ("hour_1psi", 1.0), ("hour_10psi", 10.0)]:
        root = brentq(lambda t, v=level: drawdown(t) - v, 10.0, 13200.0)
        assert root == pytest.approx(float(row[key]), abs=1.0e-6)
    trace = [r for r in records("trace") if r["case"] == "scaled"]
    assert len(trace) == int(row["updates"]) + 1
    assert trace[-1]["hour_1psi"] == row["hour_1psi"]
    assert trace[0]["pressure"] == row["initial_pressure"]
    assert all(r["status"] == "ok" for r in fits)
