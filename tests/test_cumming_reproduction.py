"""Check the saved reconstruction without a PDF reader or the inverse solver."""

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(name):
    with (ROOT / f"cumming_{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_published_comparison_reintegrates_from_fit_knots():
    fitted = next(r for r in rows("fits") if r["case"] == "transfer" and r["data"] == "thesis")
    pair = [r for r in rows("knots") if r["data"] == "thesis" and r["pair"] == "13"]
    assert len(pair) == 32
    x = np.log([float(r["hour"]) for r in pair])
    z = np.log([float(r["derivative"]) for r in pair])

    def drawdown(hr):
        # Direct quadrature in log time. There is an analytic t^20 startup.
        log_end = np.log(hr)
        interior = x[(x > x[0]) & (x < log_end)]
        area, _ = quad(
            lambda u: np.exp(np.interp(u, x, z)), x[0], log_end, points=interior, epsabs=1e-13
        )
        return 1000 * (np.exp(z[0]) / 20.0 + area)

    for psi, key in [(0.1, "hour_0p1psi"), (1.0, "hour_1psi"), (10.0, "hour_10psi")]:
        hour = brentq(lambda h, target=psi: drawdown(h) - target, 10, 13200)
        assert hour == pytest.approx(float(fitted[key]), abs=1e-6)
    for point in rows("landmarks"):
        assert drawdown(float(point["hour"])) == pytest.approx(
            float(point["thesis_psi"]), abs=1e-10
        )


def test_reported_scales_and_costs_reconcile():
    for r in rows("calibration"):
        assert 0.10 < float(r["slope_multiplier"]) < 0.12
        assert float(r["slope_multiplier"]) * 0.001 * float(r["slope_sq"]) == pytest.approx(
            float(r["blue"]), rel=2e-6
        )
    for r in rows("fits"):
        assert r["status"] == "ok"
        pressure = float(r["pressure"])
        smoothing = float(r["self_cost"]) + float(r["cross_cost"])
        shape = sum(float(r[name]) for name in ["slopes", "late", "crossing"])
        assert smoothing == pytest.approx(float(r["curvature"]))
        assert pressure + smoothing + shape == pytest.approx(float(r["objective"]))
        assert pressure / float(r["objective"]) == pytest.approx(float(r["pressure_fraction"]))


def test_initial_and_final_penalties_from_exported_curves():
    # Rebuild the slope differences and the fitted late-line intercept directly.
    data = [r for r in rows("knots") if r["data"] == "thesis"]
    fit = next(r for r in rows("fits") if r["data"] == "thesis" and r["case"] == "transfer")
    for field in ("initial", "derivative"):
        curvature = 0.0
        late = []
        for pair in ("11", "12", "13", "22", "23", "33"):
            group = [r for r in data if r["pair"] == pair]
            x, z = np.log([[float(r[key]) for r in group] for key in ("hour", field)])
            power, weight = (1, 0.00011) if pair[0] == pair[1] else (20, 0.000012)
            slope = np.diff(z) / np.diff(x)
            curvature += weight * np.sum(np.diff(slope, prepend=power) ** 2)
            late.extend((z - x)[-2:])
        line_cost = 0.001 * len(late) * np.var(late)
        if field == "initial":
            assert curvature == pytest.approx(0.01473)
            assert line_cost == pytest.approx(0.05874693)
        else:
            assert curvature == pytest.approx(float(fit["curvature"]))
            assert line_cost == pytest.approx(float(fit["late"]))
