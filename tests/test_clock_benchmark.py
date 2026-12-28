from types import SimpleNamespace

import numpy as np

from examples import clock_benchmark as timing


def test_exclusion_is_inclusive_and_preserves_startup_and_final_reading():
    times = np.array([0, 0.02, 10, 19.49, 19.5, 20, 30, 30.01, 40, 41])
    keep = timing.keep_pressure(times, np.array([0, 20, 40]))
    np.testing.assert_array_equal(times[keep], [0, 0.02, 10, 19.49, 30.01, 41])


def test_exclusion_uses_only_reported_history_and_preserves_rates(monkeypatch):
    case = SimpleNamespace(
        t=np.array([0, 1, 20, 29, 30, 45]),
        pressure=np.arange(6),
        starts=np.array([0, 19.8]),
        rates=np.array([1, 0]),
        sigma_p=0.07,
        sigma_q=0.02,
        family="line_source",
        seed=32001,
    )

    def invert(t, p, starts, rates, sigma_p, sigma_q, clean):
        np.testing.assert_array_equal(t, [0, 1, 30, 45])
        np.testing.assert_array_equal(p, [0, 1, 4, 5])
        np.testing.assert_array_equal(starts, case.starts)
        np.testing.assert_array_equal(rates, case.rates)
        assert (sigma_p, sigma_q, clean) == (case.sigma_p, case.sigma_q, False)
        return "fit"

    monkeypatch.setattr(timing, "invert", invert)
    monkeypatch.setattr(timing, "score", lambda _, model: {"model": model})
    row = timing.evaluate(case, "clock_excluded")
    assert row["model"] == "fit" and row["omitted"] == 2


def test_paired_case_and_failed_comparator():
    runs = timing.paired(("line_source", 32001))
    assert tuple(row["arm"] for row in runs) == timing.ARMS
    meter, clock, excluded = runs
    assert meter["observations"] == clock["observations"] > excluded["observations"]
    assert excluded["status"] == "ok"
    failed = dict(clock, status="failed", pass_d=0, pass_test=0)
    pairs = [[meter, failed, excluded]]
    summary = list(timing.summarize(pairs))
    assert summary[1]["failed"] == 1 and summary[1]["derivative_pass"] == 0
    assert summary[1]["derivative_inner_pct_p50"] == ""
    comparison = next(timing.compare(pairs))
    assert comparison["unscored"] == 1 and comparison["pairs_scored"] == 0
    assert comparison["wins"] == comparison["losses"] == comparison["ties"] == 0
    assert comparison["passes_gained"] == excluded["pass_d"]
