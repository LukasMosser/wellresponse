"""Check the benchmark configuration without running the synthetic suite."""

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from examples import forward_benchmark as bench


def test_auto_changes_only_roughness(monkeypatch):
    monkeypatch.setattr(bench, "fit", lambda *args, **kwargs: (args, kwargs))
    data = ([1.0, 10.0], [99.0, 97.0], [0, 5], np.array([1.0, 2.0]))
    inputs, fixed = bench.invert(*data, 0.14, 0.07, False)
    auto_inputs, auto = bench.invert(*data, 0.14, 0.07, False, auto_smoothing=True)
    for a, b in zip(inputs, auto_inputs, strict=True):
        np.testing.assert_array_equal(a, b)
    assert fixed.pop("smoothness") == (0.14 / 0.35) ** 2
    assert auto.pop("smoothness") == "auto"
    for options in (fixed, auto):
        np.testing.assert_array_equal(options.pop("rate_weight"), [np.inf, 4.0])
        assert options == {"ftol": 1e-9, "max_nfev": 150}
    # Exact rates need no meter prior or simulator noise levels.
    _, clean = bench.invert(*data, None, None, True, auto_smoothing=True)
    assert clean["rate_weight"] is None and clean["smoothness"] == "auto"


def test_auto_diagnostics_keep_failed_candidates():
    path = (
        SimpleNamespace(smoothness=0.1, score=None),
        SimpleNamespace(smoothness=1.0, score=0.2, effective_df=3.5, pressure_cost=2.3),
        SimpleNamespace(smoothness=10.0, score=0.6),
    )
    model = SimpleNamespace(smoothness=1.0, smoothing_path=path)
    d = bench.smoothing_diagnostics(model)
    assert (d["smoothness"], d["smoothing_score"], d["effective_df"]) == (1.0, 0.2, 3.5)
    assert d["pressure_cost"] == 2.3
    assert (d["smoothing_candidates"], d["smoothing_failed"], d["smoothing_endpoint"]) == (3, 1, 0)


def test_cli_preserves_original_tables_and_pairing(monkeypatch, tmp_path):
    def fake_run(spec, auto_smoothing):
        family, scenario, seed = spec
        return {
            "family": family,
            "scenario": scenario,
            "seed": seed,
            "status": "failed",
            "pass_d": 0,
            "pass_test": 0,
            "auto": auto_smoothing,
        }

    monkeypatch.setattr(bench, "run", fake_run)
    monkeypatch.setattr(bench, "ProcessPoolExecutor", ThreadPoolExecutor)
    argv = ["forward_benchmark.py", "--seeds", "1", "--out", str(tmp_path)]
    for flags in ([], ["--auto-smoothing"]):
        monkeypatch.setattr(sys, "argv", argv + flags)
        bench.main()

    def keys(prefix, auto):
        assert (tmp_path / f"{prefix}_summary.csv").is_file()
        with (tmp_path / f"{prefix}_trials.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(bench.FAMILIES) * len(bench.SCENARIOS)
        assert all(row["auto"] == str(auto) for row in rows)
        return [(row["family"], row["scenario"], row["seed"]) for row in rows]

    assert keys("forward", False) == keys("forward_auto", True)


def test_readme_pass_counts_require_both_metrics_on_the_same_case():
    def records(prefix):
        with (bench.ROOT / f"results/{prefix}_trials.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        by_case = {(r["family"], r["scenario"], r["seed"]): r for r in rows}
        assert len(by_case) == len(rows) == 2000
        return by_case

    base, auto = records("forward"), records("forward_auto")
    assert base.keys() == auto.keys()
    names = {
        "clean": "Clean",
        "meter_noise": "Pressure and rate noise",
        "missing": "Noise and missing readings",
        "drift": "Noise and pressure drift",
        "clock": "Noise and switch-time errors",
    }
    readme = (bench.ROOT / "README.md").read_text()
    for scenario, label in names.items():
        cases = [k for k in base if k[1] == scenario]
        assert len(cases) == 400
        counts = [
            sum(suite[k]["pass_test"] == suite[k]["pass_d"] == "1" for k in cases)
            for suite in (base, auto)
        ]
        assert f"| {label} | {counts[0]} | {counts[1]} |" in readme
