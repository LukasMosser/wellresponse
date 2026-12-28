"""Independent checks on the figure reader and fixed-rate diagnostic refits."""

from itertools import groupby

import numpy as np
import pytest

from examples.fig336_bars import PALETTE, ROWS, _weights, read_bars
from examples.fig336_compare import (
    OUT,
    coefficients,
    constraint_checks,
    distance,
    matrix,
    read,
    score,
    touches,
)
from examples.fig336_continued import Continued
from examples.fig336_measure import fit_lines


def test_known_raster_with_missing_and_single_row_layers():
    bar = np.array([3, 1, 6, 0, 4, 0, 1, 32, 72, 50])
    assert sum(bar) == ROWS
    pixels = _weights() @ (np.repeat(PALETTE, bar, axis=0) - 255) + 255
    image = np.full((776, 923, 3), 255, dtype=np.uint8)
    image[584:734] = np.clip(np.round(pixels), 0, 255)[:, None]
    np.testing.assert_array_equal(read_bars(image), np.tile(bar, (42, 1)))
    with pytest.raises(ValueError):
        read_bars(image[1:])


def test_line_recovery_is_independent_of_the_bar_or_cost_sum():
    x = np.arange(535, 898)
    knots = 535.7 + 8.8 * np.arange(42)
    truth = np.random.default_rng(42).uniform(430, 510, (42, 3))
    ys = np.array([np.interp(x, knots, col) for col in truth.T])
    valid = np.ones(ys.shape, dtype=bool)
    valid[:, ::5] = False
    ys[~valid] = 0
    xx, recovered = fit_lines(x, ys, valid)
    np.testing.assert_allclose(xx, knots, atol=1e-6)
    np.testing.assert_allclose(recovered, truth, atol=1e-5)


def test_one_interpolation_fraction_for_all_three_terms():
    curve = np.array([[0.0, 1.0, 1.0], [1.0, 100.0, 5.0], [100.0, 1.0, 5.0]])
    goals = np.array([[10.0, 10.0, 5.0], [10.0, 100.0, 5.0], [10.0, 10.0, 6.0]])
    np.testing.assert_array_equal(touches(goals, curve, 0.01), [True, False, False])
    assert np.isinf(distance(goals, curve, 17)[:, 0]).all()


def test_chart_closure_and_missing_information():
    rows = read(OUT / "fig336_measured.csv")
    assert [int(r["state"]) for r in rows] == list(range(42))
    assert sum(int(r["black_within_pixel"]) for r in rows) >= 95
    assert sum(int(r["visible_black_columns"]) for r in rows) == 99
    for r in rows:
        assert sum(int(v) for k, v in r.items() if k.startswith("rows_")) == 169
        assert sum(
            float(r[k + "_share"]) for k in ("pressure", "constraint", "curvature")
        ) == pytest.approx(1)
        assert sum(float(r[k]) for k in ("pressure", "constraint", "curvature")) == pytest.approx(
            float(r["objective"])
        )
        assert float(r["max_share_gap_pp"]) < 1.25
    assert not rows[0]["nominal_I1"] and float(rows[0]["curvature"]) > 0
    assert float(rows[5]["constraint_share"]) == pytest.approx(132 / 168)
    assert int(rows[-1]["rows_M2"]) == 0 and not rows[-1]["nominal_M2"]
    assert coefficients(rows[-1], read(OUT / "thesis_curves_knots.csv")) == [
        {k: v if k in ("pair", "shade") else float(v) for k, v in r.items()}
        for r in read(OUT / "fig336_scales.csv")
    ]


def compare_row(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        if isinstance(value, str):
            assert value == expected[key]
        else:
            assert value == pytest.approx(float(expected[key]), rel=1e-10, abs=1e-14)


def test_visible_penalties_and_common_gamma():
    rows = read(OUT / "fig336_measured.csv")
    starts = {r["case"]: r for r in read(OUT / "fig336_replay.csv") if r["update"] == "0"}
    tails = read(OUT / "fig337_tail.csv")
    actual = list(constraint_checks(rows, starts, tails))
    for result, expected in zip(actual, read(OUT / "fig336_constraints.csv"), strict=True):
        compare_row(result, expected)
        assert result["terminal_lnD13_minus_lnD11"] > 0
        assert result["visible_shape"] == pytest.approx(
            result["visible_unit_slope"] + result["visible_terminal"] + result["visible_crossing"]
        )
    factor = 10 ** (1 / float(rows[0]["pixels_per_decade"]))
    ordered = next(r for r in actual if r["case"] == "continued_ordered")
    assert ordered["start_gamma_required"] / factor > ordered["end_gamma_upper"] * factor


def test_every_recorded_cost_and_score():
    observed = read(OUT / "fig336_measured.csv")
    scores = {r["case"]: r for r in read(OUT / "fig336_scores.csv")}
    comparison = read(OUT / "fig336_comparison.csv")
    recorded = read(OUT / "fig336_replay.csv")
    assert len(recorded) == 4151
    assert len(scores) == 22 and len(comparison) == 42 * len(scores)
    old = [r for r in read(OUT / "paper_trace.csv") if r["case"] == "scaled"]
    for name, group in groupby(recorded, lambda r: r["case"]):
        rows = list(group)
        assert list(range(len(rows))) == [int(r["update"]) for r in rows]
        for key, terms in [
            ("objective", ["pressure", "curvature", "constraint"]),
            ("pressure", ["p1", "p2", "p3"]),
            ("curvature", ["main", "interference"]),
            ("main", ["k11", "k22", "k33"]),
            ("interference", ["k12", "k13", "k23"]),
            ("constraint", ["slopes", "late_slope", "endpoint", "crossing"]),
        ]:
            np.testing.assert_allclose(
                matrix(rows, [key])[:, 0], matrix(rows, terms).sum(1), rtol=1e-8, atol=1e-13
            )
        if name == "scaled":
            np.testing.assert_allclose(matrix(rows, ["objective"]), matrix(old, ["objective"]))
        result, points = score(observed, rows)
        expected = scores.pop(name)
        assert result["segment_2px"] <= 1
        assert result["first_main_ratio"] > 1 and result["first_interference_ratio"] > 1
        compare_row(result, expected)
        for pt, ref in zip(points, (r for r in comparison if r["case"] == name), strict=True):
            compare_row(pt, ref)
    assert not scores


@pytest.mark.parametrize("ordered", [True, False])
def test_different_knot_counts_full_residual_jacobian(ordered):
    t = np.linspace(1, 13371, 40)
    p = np.broadcast_to([4650.0, 4830.0, 4770.0], (len(t), 3)).copy()
    p[-1, 2] = np.nan
    data = t, p, np.array([0.0, 2900.0]), np.array([[50.0, 60.0, 70.0], [100.0, 5.0, 50.0]])
    fit = Continued(data, ordered)
    assert len(fit.grid["11"]) != len(fit.grid["12"])
    rng = np.random.default_rng(336)
    # Move off all hinges and activate a subset of the crossing rows.
    z = fit.initial + rng.normal(size=fit.n)
    c = fit.pieces(z)["crossing"]
    assert 0 < np.count_nonzero(c) < len(c)
    for _ in range(4):
        v = rng.normal(size=fit.n)
        h = 1e-6
        fd = (fit.evaluate(z + h * v) - fit.evaluate(z - h * v)) / (2 * h)
        np.testing.assert_allclose(fit.evaluate(z, True) @ v, fd, rtol=1e-6, atol=3e-8)
