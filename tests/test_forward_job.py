"""Exercise named forward models and the CSV contract for simulation jobs."""

import csv
import json

import numpy as np
import pytest
from scipy.special import exp1

from wellresponse import forward as fw
from wellresponse.forward_job import run_forward


def records(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def one_link(out, spec, **options):
    lag = np.array([0.2, 1.0, 20.0])
    job = {"name": "one-link", "method": "forward", "responses": [[spec]], **options}
    return run_forward(job, lag, [0], [[1]], lag, ["p"], ["q"], out)


def test_signed_multirate_pressure_and_disconnected_links(tmp_path):
    direct = {"model": "line_source"}
    remote = {"model": "line_source", "radius": 2.0, "scale": 0.75}
    job = {
        "name": "pairs",
        "method": "forward",
        "p0": [85.0, 90.0, 100.0],
        "responses": [[direct, remote], [None, direct], [None, None]],
    }
    times = np.array([-1, 0, 0.5, 1, 2, 4.0])
    starts = np.array([0.0, 1.0])
    rates = np.array([[3.0, 0.0], [0.0, -2.0]])
    lag = np.array([0.0, 0.5, 2.0])
    receivers = ["A", "B, upper", "C"]
    sources = ["q1", "q2"]
    summary = run_forward(job, times, starts, rates, lag, receivers, sources, tmp_path)
    assert json.loads((tmp_path / "diagnostics.json").read_text()) == summary
    assert summary["active_links"] == 3 and summary["responses"] == job["responses"]
    assert summary["samples"] == 6 and summary["periods"] == 2 and summary["lags"] == 3
    rows = records(tmp_path / "pressure.csv")
    assert list(rows[0]) == ["time", *receivers]
    saved = np.array([list(row.values()) for row in rows], float)

    def drawdown(t, radius=1):
        result = np.zeros_like(t)
        result[t > 0] = 0.5 * exp1(radius**2 / (4 * t[t > 0]))
        return result

    p_a = 85 - 3 * (drawdown(times) - drawdown(times - 1)) + 1.5 * drawdown(times - 1, 2)
    p_b = 90 + 2 * drawdown(times - 1)
    expected = np.column_stack([times, p_a, p_b, np.full_like(times, 100)])
    np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(summary["pressure_min"], expected[:, 1:].min(axis=0))
    np.testing.assert_allclose(summary["pressure_max"], expected[:, 1:].max(axis=0))
    schedule = records(tmp_path / "rates.csv")
    assert list(schedule[0]) == ["start", *sources]
    np.testing.assert_array_equal(
        np.array([list(row.values()) for row in schedule], float), np.column_stack([starts, rates])
    )
    curves = records(tmp_path / "response.csv")
    assert len(curves) == len(receivers) * len(sources) * len(lag)
    disconnected = [r for r in curves if not r["model"]]
    assert len(disconnected) == 3 * len(lag)
    assert all(float(r["derivative"]) == float(r["unit_pressure"]) == 0 for r in disconnected)


@pytest.mark.parametrize(
    ("name", "constructor", "settings"),
    [
        ("line_source", fw.LineSource, {"radius": 0.25}),
        ("plane_boundary", fw.PlaneBoundary, {"distance": 5, "boundary": "constant_pressure"}),
        ("parallel_faults", fw.ParallelFaults, {"left": 2, "right": 4}),
        ("uniform_flux_fracture", fw.UniformFluxFracture, {"half_length": 2}),
        ("radial_well", fw.RadialWell, {"storage": 1.5, "omega": 0.2, "exchange": 0.03}),
        ("gringarten_approximation", fw.GringartenApproximation, {"cd_exp_2skin": 1200}),
        ("bilinear_fracture", fw.BilinearFracture, {"method": "stehfest", "order": 10}),
        ("radial_fv", fw.RadialFV, {"cells": 24, "storage": 5, "skin": 2}),
        (
            "closed_rectangle",
            fw.ClosedRectangle,
            {
                "size": [50, 30],
                "source": [9, 8],
                "receiver": [15, 6],
                "diffusivity": 3,
            },
        ),
    ],
)
def test_response_matches_public_model(tmp_path, name, constructor, settings):
    summary = one_link(tmp_path, {"model": name, **settings}, p0=5000)
    assert summary["p0"] == [5000]
    rows = records(tmp_path / "response.csv")
    assert all((r["receiver"], r["source"], r["model"]) == ("p", "q", name) for r in rows)
    direct = constructor(**settings)
    lag = np.array([float(r["lag"]) for r in rows])
    for key, expected in [
        ("unit_pressure", direct.step(lag)),
        ("derivative", direct.derivative(lag)),
    ]:
        np.testing.assert_allclose([float(r[key]) for r in rows], expected, atol=1e-12)
    predicted = [float(r["p"]) for r in records(tmp_path / "pressure.csv")]
    np.testing.assert_allclose(predicted, 5000 - direct.step(lag), rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "spec",
    [
        "line_source",
        {"model": "some.module.CustomClass"},
        {"model": "line_source", "raduis": 1},
        {"model": "line_source", "radius": "2"},
        {"model": "line_source", "radius": True},
        {"model": "line_source", "scale": np.inf},
        {"model": "parallel_faults", "left": 5},
        {"model": "radial_well", "method": "custom"},
        {"model": "radial_well", "omega": 0.1},
        {"model": "radial_fv", "cells": 5.5},
        {"model": "closed_rectangle", "size": [50, 20], "source": [1], "receiver": [3, 4]},
    ],
)
def test_reject_invalid_model_before_writing(tmp_path, spec):
    with pytest.raises(ValueError, match=r"responses\[0\]\[0\]"):
        one_link(tmp_path, spec)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options",
    [{"p0": False}, {"p0": [10, 20]}, {"responses": [None]}, {"responses": [[]]}, {"typo": 1}],
)
def test_reject_bad_job(tmp_path, options):
    with pytest.raises(ValueError):
        one_link(tmp_path, None, **options)
    assert not list(tmp_path.iterdir())


def test_refuse_existing_file_before_any_output(tmp_path):
    sentinel = tmp_path / "diagnostics.json"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        one_link(tmp_path, None)
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_text() == "original"
