"""Verify the decision rule independently of Monte Carlo labels."""

import numpy as np
import pytest

from examples import interference_benchmark as bench


def test_decision_requires_distributed_gain_and_excitation():
    masked = np.ones((12, 2))
    full = masked * 0.5
    assert bench.classify(masked, full, 2)["decision"] == "detected"
    assert bench.classify(masked, full, 1)["decision"] == "unresolved"
    assert bench.classify(masked, masked * 0.95, 2)["decision"] == "not_detected"
    # A single anomalous period can dominate RMSE without a repeatable effect.
    masked[3] = 100
    score = bench.classify(masked, np.ones_like(full), 2)
    assert score["rmse_gain"] > 0.9
    assert score["period_wins"] == 1
    assert score["decision"] == "not_detected"


def test_counts_include_failures_and_abstentions():
    rows = []
    for linked, decision, failure in [
        (1, "detected", ""),
        (1, "not_detected", ""),
        (0, "not_detected", ""),
        (0, "unresolved", "solver failed"),
    ]:
        rows.append(
            {"linked": linked, "decision": decision, "failure": failure, "design": "independent"}
        )
    summary = bench.summarize(rows, "independent")
    assert summary["accuracy"] == pytest.approx(2 / 3)
    assert summary["accuracy_lo"] < summary["accuracy"] < summary["accuracy_hi"]
    assert summary["coverage"] == 0.75
    assert summary["detection_rate"] == 0.5
    assert summary["false_positive_rate"] == 0
    assert summary["false_positive_rate_hi"] > 0.75
    assert summary["disconnected_unresolved"] == summary["fit_failures"] == 1
    assert bench.wilson(0, 0) == (None, None)
    assert bench.wilson(0, 100)[1] == pytest.approx(0.03699, abs=1e-5)


def test_only_training_pressures_enter_fits(monkeypatch):
    calls = []
    train = np.ones((len(bench.TIMES), 2))
    validation = train * 2
    q_train = np.eye(12, 2)
    q_test = np.eye(12, 2) * 3

    class FakeFit:
        residuals = train
        nfev = data_rank = parameter_count = 1
        warnings = ()

        def predict(self, t, starts, rates):
            np.testing.assert_array_equal(rates, q_test)
            return validation

    def fake_fit(t, pressure, starts, rates, grid, *, connected, **kwargs):
        np.testing.assert_array_equal(pressure, train)
        np.testing.assert_array_equal(rates, q_train)
        calls.append(connected)
        return FakeFit()

    monkeypatch.setattr(bench, "fit_multiwell", fake_fit)
    result = bench.detect(train, q_train, validation, q_test)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0], np.eye(2, dtype=bool))
    assert calls[1] is None
    assert result["decision"] == "not_detected"


def test_independent_and_proportional_trials():
    # Exercise the actual simulator and fits. No assertion on success of
    # the detector for a particular random well or an arbitrary noise draw.
    other = bench.trial((1000, False, "independent"))
    assert other["source_rank"] == 2
    assert other["test_signal_rms_psi"] == 0
    assert not other["failure"]
    assert np.isfinite(other["rmse_gain"])
    linked = bench.trial((1000, True, "independent"))
    control = bench.trial((1000, True, "proportional"))
    assert linked["test_signal_rms_psi"] == control["test_signal_rms_psi"] > 0
    assert control["source_rank"] == 1
    assert control["decision"] == "unresolved"
    assert bench.summarize([control], "proportional")["detection_rate"] is None


def test_calibration_anchors_and_held_out_schedules_are_identical_by_design(monkeypatch):
    captured = []

    def record(p, q, held_out, future, *, calibrated):
        captured.append((p, q, held_out, future, calibrated))
        return {}

    monkeypatch.setattr(bench, "detect", record)
    bench.trial((1001, True, "replication"))
    bench.trial((1001, True, "calibrated"))
    first, second = captured
    assert not first[-1] and second[-1]
    for idx in (0, 2, 3):
        np.testing.assert_array_equal(first[idx], second[idx])
    # Exactly the first flowing observation of each training meter changes.
    rows, cols = np.nonzero(first[1] != second[1])
    expected = ((first[1] != 0).argmax(axis=0), np.arange(2))
    np.testing.assert_array_equal(rows[np.argsort(cols)], expected[0])
    np.testing.assert_array_equal(np.sort(cols), expected[1])
