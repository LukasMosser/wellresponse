"""Scoring is independent of optimization, failed runs stay in denominators."""

from dataclasses import replace

import numpy as np

from examples import forward_benchmark as bench
from wellresponse.forward import make_case


def test_new_history_score_does_not_change_derivative():
    c = make_case("storage_skin", "meter_noise", 22001)
    fit = bench.invert(c.t, c.pressure, c.starts, c.rates, c.sigma_p, c.sigma_q, False)
    r = bench.score(c, fit)
    assert r["pass_test"] == r["pass_d"] == 1
    changed = bench.score(replace(c, validation_pressure=c.validation_pressure + 100), fit)
    assert changed["pass_test"] == 0
    assert r["derivative_inner_pct"] == changed["derivative_inner_pct"]
    changed = bench.score(replace(c, derivative=c.derivative * 2), fit)
    assert changed["pass_d"] == 0
    assert r["test_nrmse_pct"] == changed["test_nrmse_pct"]


def test_keep_failed_runs_in_pass_rates(monkeypatch):
    good = bench.run(("line_source", "clean", 22001))

    def fail(*args):
        raise RuntimeError("evaluation limit")

    monkeypatch.setattr(bench, "invert", fail)
    bad = bench.run(("line_source", "clean", 22002))
    assert bad["pass_d"] == bad["pass_test"] == 0
    for row in bench.summarize([good, bad]):
        assert row["trials"] == 2 and row["failed"] == 1
        assert row["prediction_pass"] == row["derivative_pass"] == 1
        assert np.isclose(row["test_nrmse_pct_p95"], good["test_nrmse_pct"])
