"""Check the shared comparison protocol without requiring third-party repositories."""

import csv
from collections import defaultdict
from itertools import product

import numpy as np
import pytest

from examples.compare_open import (
    FAMILIES,
    ROOT,
    SCENARIOS,
    Response,
    derivative_error,
    reconvolve,
    summary,
)


def test_rate_levels_and_shut_ins_use_signed_jumps():
    # Unit response U(t) = t makes drawdown equal cumulative production.
    model = Response("tank", 0, 100, lambda t: t, np.empty(0), "exact")
    actual = reconvolve(model, np.arange(7), [0, 2, 4], [3, 0, 1])
    np.testing.assert_array_equal(actual, [100, 97, 94, 94, 94, 93, 92])


def test_mean_derivative_ignores_constant_offset():
    edges = np.geomspace(0.01, 5000, 181)
    model = Response("log", 0, 100, lambda t: 10 + 1.1 * np.log(t), np.empty(0), "exact")
    assert derivative_error(model, edges, np.log(edges)) == pytest.approx(10)


def test_open_benchmark_matches_readme_and_has_paired_trials():
    with (ROOT / "results/open_comparison.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    cases = set(product(FAMILIES, range(31001, 31006), SCENARIOS))
    assert {(r["family"], int(r["seed"]), r["scenario"]) for r in rows} == cases
    assert len(rows) == 7 * len(cases)
    assert max(float(r["replay_max_abs"]) for r in rows) < 1e-8
    table = list(summary(rows))
    assert len(table) == 7
    assert "\n".join(table) in (ROOT / "README.md").read_text()
    with pytest.raises(ValueError, match="Unpaired"):
        list(summary(rows[:-1]))


def test_selected_weights_are_minima_of_training_only_scores():
    def key(row):
        return row["family"], row["seed"], row["scenario"]

    paths = defaultdict(list)
    with (ROOT / "results/open_comparison_gcv.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            paths[key(row)].append(row)
    with (ROOT / "results/open_comparison.csv").open(newline="") as file:
        fits = {key(r): r for r in csv.DictReader(file) if r["setting"] == "auto"}
    assert paths.keys() == fits.keys()
    for trial, path in paths.items():
        scores = {}
        for candidate in path:
            if candidate["error"]:
                assert not candidate["score"] and candidate["selected"] == "0"
                continue
            df = float(candidate["effective_df"])
            rss = float(candidate["pressure_cost"])
            gcv = 217 * rss / (217 - df) ** 2
            assert gcv == pytest.approx(float(candidate["score"]))
            scores[float(candidate["smoothness"])] = gcv
        (chosen,) = [c for c in path if c["selected"] == "1"]
        strength = float(fits[trial]["smoothing"])
        assert strength == float(chosen["smoothness"])
        assert scores[strength] == min(scores.values())
        assert 217 * float(fits[trial]["train_rms"]) ** 2 == pytest.approx(
            float(chosen["pressure_cost"]), rel=1e-7, abs=1e-14
        )
