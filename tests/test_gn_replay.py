"""Independent checks for the Fig. 3.36 damping and initialization study."""

from itertools import groupby

import numpy as np
import pytest

from examples.fig336_compare import OUT, matrix, read
from examples.fig336_gn import components, problem, run, slope_metric, variants
from examples.gn_bounds import displacement, pressure_floor
from examples.gn_compare import score
from examples.gn_initialization import curvature_roots, delays
from examples.gn_profiles import family
from wellresponse.gauss_newton import direction


@pytest.fixture
def data():
    t = np.linspace(1, 13371, 40)
    p = np.tile([4650.0, 4830.0, 4770.0], (len(t), 1))
    p[-1, 2] = np.nan
    return t, p, np.array([0.0, 2900.0]), np.array([[50.0, 60, 70], [100.0, 5, 50]])


def test_delay_inversion_and_convex_constraint_bound(data):
    f = problem(data, delay=5)
    k = components(f, f.initial)["curvature"]
    first, second = delays(problem(data, delay=0), k)
    assert first == pytest.approx(5)
    assert second > 30
    other = problem(data, delay=second, amplitude=0.8)
    assert components(other, other.initial)["curvature"] == pytest.approx(k)
    rng = np.random.default_rng(336)
    d = rng.normal(size=f.n)
    left, right = curvature_roots(f, f.initial, d, 100 * k)
    curves = [components(f, f.initial + a * d) for a in np.linspace(left, right, 21)]
    for i in (0, -1):
        assert curves[i]["curvature"] == pytest.approx(100 * k)
    cap = max(curves[0]["constraint"], curves[-1]["constraint"])
    assert all(r["constraint"] <= cap + 1e-12 for r in curves)
    assert curvature_roots(f, f.initial, d, 0) is None


def test_increments_replay_frozen_metric_and_svd(data):
    f = problem(data)
    _, options = variants(100)["increments"]
    states = list(run(f, "increments", options, max_steps=2))
    z = f.initial
    rows = slope_metric(f)(f.evaluate(z, True))
    for state in states[1:]:
        r, j = f.evaluate(z), f.evaluate(z, True)
        mu = state["damping"]
        delta = family(j, r, rows)(mu)
        np.testing.assert_allclose(delta, direction(j, r, mu, rows), rtol=1e-6, atol=1e-7)
        z = z + delta
        assert state["objective"] == pytest.approx(np.linalg.norm(f.evaluate(z)) ** 2)
    assert len(states) == 3


def compare(row, expected):
    assert row.keys() == expected.keys()
    for key, value in row.items():
        if value is None:
            assert expected[key] == ""
        elif isinstance(value, str):
            assert value == expected[key]
        else:
            assert value == pytest.approx(float(expected[key]), rel=1e-10, abs=1e-14)


def test_cost_decomposition_and_all_accepted_states():
    traces = read(OUT / "gn_trace.csv")
    results = {row["case"]: row for row in read(OUT / "gn_scores.csv")}
    recorded = iter(read(OUT / "gn_comparison.csv"))
    fig336 = read(OUT / "fig336_measured.csv")
    fig335 = read(OUT / "gn_fig335.csv")
    assert len(traces) == 1085 and len(fig336) == 42 and len(fig335) == 2
    assert results.keys() == variants(100).keys()
    for name, group in groupby(traces, key=lambda r: r["case"]):
        rows = list(group)
        for cost, terms in [
            ("objective", ("pressure", "curvature", "constraint")),
            ("pressure", ("p1", "p2", "p3")),
            ("curvature", ("k11", "k12", "k13", "k22", "k23", "k33")),
            ("constraint", ("crossing", "late_slope", "endpoint")),
        ]:
            np.testing.assert_allclose(matrix(rows, [cost])[:, 0], matrix(rows, terms).sum(1))
        # Objective is resummed by block for export, with roundoff at convergence.
        assert np.all(np.diff(matrix(rows, ["objective"])[:, 0]) < 1e-15)
        summary, details = score(fig335 if name.endswith("335") else fig336, rows)
        compare(summary, results.pop(name))
        for detail in details:
            compare(detail, next(recorded))
        if len(rows) < len(details):
            assert details[len(rows)]["pressure"] is None
    assert not results and next(recorded, None) is None


def test_calibrated_drop_is_ambiguous_and_does_not_transfer():
    sweep = read(OUT / "gn_damping.csv")
    roots = [r for r in sweep if r["ratio_root"] == "1"]
    k0, k1 = matrix(read(OUT / "fig336_measured.csv")[:2])[:, 1]
    k_start = float(read(OUT / "gn_trace.csv")[0]["curvature"])
    assert len(roots) == 2
    for row in roots:
        assert float(row["curvature"]) / k_start == pytest.approx(k1 / k0)
    assert float(roots[0]["max_px"]) < 0.5
    assert float(roots[1]["max_px"]) > 1
    third = [r for r in sweep if r["update"] == "3"]
    assert len(third) == 183
    assert min(float(r["pressure"]) for r in third) == pytest.approx(196.18, abs=0.02)
    scores = {r["case"]: r for r in read(OUT / "gn_scores.csv")}
    assert int(scores["increments"]["prefix_1px"]) == 3
    assert float(scores["ratio"]["first_curvature_change_pct"]) == pytest.approx(-47.22481)
    assert int(scores["ratio"]["prefix_1px"]) == 2
    assert max(int(r["segment_2px"]) for r in scores.values() if r["figure"] == "3.36") == 7
    for name in ("transfer335", "increments335"):
        assert float(scores[name]["target_change_pct"]) == pytest.approx(65.64, abs=0.01)
        assert float(scores[name]["first_max_px"]) > 4


def test_scalar_search_cannot_fix_both_costs():
    starts = read(OUT / "gn_starts.csv")
    for row in starts:
        if row["case"] in ("baseline", "line35", "early_root", "late_root"):
            assert float(row["max_constraint_unit_interval"]) < float(row["constraint_floor"])
            if row["tolerance_px"] == "1":
                assert float(row["max_constraint"]) < float(row["constraint_floor"])


def test_signed_pressure_enclosure_on_synthetic_data(data):
    # Include both production increases and decreases, and a shut-in.
    data[3][1] = [0, 225, 40]
    f = problem(data)
    z = f.initial
    modes, s2 = displacement(f, z, slope_metric(f)(f.evaluate(z, True)))
    a, b = 1 / (s2 + 10), 1 / (s2 + 12)
    mid, radius = z + modes @ ((a + b) / 2), abs(modes) @ ((a - b) / 2)
    lower = pressure_floor(f, mid, radius)
    assert lower > 0
    for mu in np.linspace(10, 12, 9):
        x = z + modes @ (1 / (s2 + mu))
        p = components(f, x)["pressure"]
        assert np.all(abs(x - mid) <= radius + 1e-12)
        assert p >= lower
        assert pressure_floor(f, x, np.zeros_like(x)) == pytest.approx(p)


def test_damping_intervals_cover_the_nonnegative_axis_and_exclude_targets():
    table = read(OUT / "gn_bounds.csv")
    observed = matrix(read(OUT / "fig336_measured.csv"))
    runs = {"identity": 1, "diagonal": 1, "structured": 2, "ratio": 2, "increments": 3}
    scale = 10 ** (2 / float(read(OUT / "fig336_measured.csv")[0]["pixels_per_decade"]))
    for name, rows in groupby(table, key=lambda row: row["case"]):
        k = runs.pop(name)
        upper = 0.0
        for r in rows:
            assert int(r["update"]) == k
            assert upper == float(r["mu_low"]) < float(r["mu_high"])
            upper = float(r["mu_high"])
            if r["excluded_by"] == "pressure":
                assert float(r["pressure_min"]) > observed[k, 0] * scale
                if name == "increments":
                    assert float(r["pressure_min"]) > 190
            else:
                assert (
                    float(r["curvature_min"]) > observed[k, 1] * scale
                    or float(r["curvature_max"]) < observed[k, 1] / scale
                )
        assert upper == np.inf
    assert not runs
