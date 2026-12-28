"""End-to-end checks of case replay and the public long-form CSV contracts."""

import csv
import json
from collections import defaultdict

import numpy as np
import pytest
from scipy.special import exp1

from wellresponse import __version__
from wellresponse.cli import main

TIMES = np.arange(0.0, 24.1, 0.5)
STARTS = np.arange(0.0, 24.0, 4.0)
RATES = np.array([[2, 0], [0, -1], [1, 0], [0, -2], [2, 0], [0, 0]], float)
DATUM = [81.0, 93.0]
RADII = [[0.4, 4.0], [4.0, 0.5]]
SELF = {"first": 0.25, "last": 4.0, "nodes": 5, "tail": [8, 12, 16, 20, 24, 28, 32]}
INTERFERENCE = dict(SELF, first=0.5)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pressure():
    p = np.broadcast_to(DATUM, (len(TIMES), 2)).copy()
    lag = TIMES[:, None] - STARTS
    for i, j in np.ndindex(2, 2):
        unit = np.zeros_like(lag)
        unit[lag > 0] = 0.5 * exp1(RADII[i][j] ** 2 / (4 * lag[lag > 0]))
        p[:, i] -= unit @ np.diff(RATES[:, j], prepend=0.0)
    return p


@pytest.fixture
def case(tmp_path):
    # Deliberately vary column order and include text the case has not selected.
    folder = tmp_path / "input case"
    folder.mkdir()
    with (folder / "observed.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["B", "hours", "notes", "A"])
        for t, (a, b) in zip(TIMES, pressure(), strict=True):
            writer.writerow(["NaN" if t == 9 else b, t, "ignored", "" if t == 2 else a])
    with (folder / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["qB", "switch", "qA"])
        for t, (a, b) in zip(STARTS, RATES, strict=True):
            writer.writerow([b, t, a])
    (folder / "new-times.csv").write_text("t\n0\n4\n8\n12\n16\n20\n24\n28\n32\n")
    (folder / "new-rates.csv").write_text("qA,s,qB\n2,0,0\n0,4,-3\n")
    config = {
        "pressure": "observed.csv",
        "rates": "history.csv",
        "time_column": "hours",
        "start_column": "switch",
        "sources": ["qA", "qB"],
        "receivers": ["A", "B"],
        "prediction": {
            "times": "new-times.csv",
            "rates": "new-rates.csv",
            "time_column": "t",
            "start_column": "s",
        },
        "defaults": {"grid": SELF},
        "runs": [
            {
                "name": "single-B",
                "method": "single",
                "receiver": "B",
                "source": "qB",
                "p0": 93.0,
                "normalization": "drawdown",
                "selection": "buildups",
            },
            {
                "name": "directed",
                "method": "multiwell",
                "p0": DATUM,
                "rate_weight": ["fixed", 2.5],
                "connected": [[True, False], [True, True]],
            },
            {
                "name": "shared",
                "method": "constrained",
                "p0": DATUM,
                "p0_weight": ["fixed", 5],
                "constraints": {
                    "interference_grid": INTERFERENCE,
                    "late_start": 16,
                    "late_slope": 0,
                },
            },
            {
                "name": "reference",
                "method": "forward",
                "p0": DATUM,
                "responses": [
                    [{"model": "line_source", "radius": r} for r in row] for row in RADII
                ],
            },
        ],
    }
    path = folder / "experiment.json"
    path.write_text(json.dumps(config))
    return path


def run(path, out, *names):
    only = [arg for name in names for arg in ("--only", name)]
    return main(["run", str(path), "-o", str(out), *only])


@pytest.fixture
def mixed(tmp_path, case):
    out = tmp_path / "first run"
    assert run(case, out) == 0
    return out


def test_mixed_methods_and_replay_without_original_inputs(mixed, case, tmp_path):
    original_case = read_json(case)
    jobs = original_case["runs"]
    report = read_json(mixed / "summary.json")
    assert report["versions"]["wellresponse"] == __version__
    summary = report["runs"]
    assert {(j["name"], j["method"], j["status"]) for j in summary} == {
        (j["name"], j["method"], "ok") for j in jobs
    }
    simulated = read_csv(mixed / "reference" / "pressure.csv")
    np.testing.assert_array_equal([float(row["time"]) for row in simulated], TIMES)
    np.testing.assert_allclose(
        [[float(row["A"]), float(row["B"])] for row in simulated], pressure(), atol=1e-12, rtol=0
    )
    snapshot = read_json(mixed / "case.json")
    assert snapshot["runs"] == jobs
    for original, archived in [
        (original_case, snapshot),
        (original_case["prediction"], snapshot["prediction"]),
    ]:
        for key in ("pressure", "rates", "times"):
            if key in original:
                saved = mixed / archived[key]
                assert saved.parent == mixed / "inputs"
                assert saved.read_bytes() == (case.parent / original[key]).read_bytes()
    case.parent.rename(tmp_path / "original inputs unavailable")
    replay = tmp_path / "replayed"
    assert run(mixed / "case.json", replay) == 0
    for job in jobs:
        result = job["name"]
        assert (replay / result / "pressure.csv").read_bytes() == (
            mixed / result / "pressure.csv"
        ).read_bytes()


def test_long_fit_outputs_and_held_out_reconvolution(mixed):
    for job in ("single-B", "directed", "shared"):
        root = mixed / job
        info = read_json(root / "diagnostics.json")
        assert info["smoothness"] == (0.001 if job == "shared" else 1.0)
        assert info["smoothing_path"] == []
        receivers, sources = info["receivers"], info["sources"]
        datum = dict(zip(receivers, info["p0"], strict=True))
        assert info["objective"] == pytest.approx(sum(info["terms"].values()))
        assert sum(info["pressure_cost_by_receiver"]) == pytest.approx(info["terms"]["pressure"])
        costs = defaultdict(float)
        for value in read_csv(root / "penalties.csv"):
            cost = float(value["squared_cost"])
            assert cost == pytest.approx(float(value["weighted_residual"]) ** 2)
            costs[value["term"]] += cost
        assert costs == pytest.approx(
            {k: v for k, v in info["terms"].items() if k not in ("pressure", "rates", "datum")}
        )
        rows = read_csv(root / "pressure.csv")
        assert len(rows) == len(TIMES) * len(receivers)
        contributions = read_csv(root / "contributions.csv")
        assert len(contributions) == len(rows) * len(sources)
        drops = defaultdict(float)
        for row in contributions:
            drops[row["time"], row["receiver"]] += float(row["drawdown"])
            if job == "directed" and (row["receiver"], row["source"]) == ("A", "qB"):
                assert float(row["drawdown"]) == 0
        cost = 0
        for row in rows:
            estimate = float(row["predicted"])
            key = (row["time"], row["receiver"])
            assert estimate + drops[key] == pytest.approx(datum[row["receiver"]], abs=1e-10)
            if row["used"] == "1":
                residual = float(row["observed"]) - estimate
                assert float(row["residual"]) == pytest.approx(residual, abs=1e-11)
                cost += float(row["weight"]) * residual**2
            else:
                assert row["weight"] == row["residual"] == ""
        assert info["terms"]["pressure"] == pytest.approx(cost)
        levels = read_csv(root / "rates.csv")
        assert len(levels) == len(STARTS) * len(sources)
        meter_cost = 0.0
        for row in levels:
            j = ["qA", "qB"].index(row["source"])
            expected = RATES[list(STARTS).index(float(row["start"])), j]
            assert float(row["measured"]) == expected
            assert float(row["fitted"]) - expected == pytest.approx(float(row["adjustment"]))
            if job == "directed" and j == 1 and expected:
                meter_cost += 2.5 * float(row["adjustment"]) ** 2
            else:
                assert float(row["adjustment"]) == 0
        assert info["terms"]["rates"] == pytest.approx(meter_cost)
        if job == "shared":
            assert datum["A"] == DATUM[0]
            assert info["terms"]["datum"] == pytest.approx(5 * (datum["B"] - DATUM[1]) ** 2)

        # All lags in the new two-pulse history lie on exported knots. This
        # checks the new schedule without calling any library response kernel.
        response = read_csv(root / "response.csv")
        assert len(response) == 12 * len(receivers) * len(sources)
        units = {}
        for row in response:
            i, j, u = row["receiver"], row["source"], float(row["lag"])
            units[i, j, u] = float(row["unit_pressure"])
            assert int(row["beyond_history"]) == int(u > 24)
            if job == "directed" and (i, j) == ("A", "qB"):
                assert float(row["power"]) == float(row["derivative"]) == units[i, j, u] == 0
                assert row["log_derivative"] == ""
            else:
                assert float(row["derivative"]) == pytest.approx(
                    np.exp(float(row["log_derivative"]))
                )
        if job == "shared":
            assert ("A", "qA", 0.25) in units and ("A", "qB", 0.25) not in units
            assert ("A", "qB", 0.5) in units
            for (i, j, u), value in units.items():
                if i == "A" and j == "qB":
                    assert units["B", "qA", u] == value
        prediction = read_csv(root / "prediction.csv")
        assert len(prediction) == 9 * len(receivers)
        for row in prediction:
            i, t = row["receiver"], float(row["time"])
            pressure_hat = datum[i]
            if "qA" in sources and t > 0:
                pressure_hat -= 2 * units[i, "qA", t]
                if t > 4:
                    pressure_hat += 2 * units[i, "qA", t - 4]
            if t > 4:
                pressure_hat += 3 * units[i, "qB", t - 4]
            assert float(row["predicted"]) == pytest.approx(pressure_hat, abs=1e-10)


def test_auto_smoothing_for_ordinary_fits(case, tmp_path):
    config = read_json(case)
    config["defaults"]["smoothness"] = "auto"
    config["runs"] = [
        {"name": "one", "method": "single", "receiver": "A", "source": "qA", "p0": DATUM[0]},
        {"name": "both", "method": "multiwell", "p0": DATUM, "pressure_weight": [2, 3]},
        config["runs"][2],  # Automatic selection is unavailable for constrained runs.
    ]
    case.write_text(json.dumps(config))
    out = tmp_path / "auto"
    assert run(case, out) == 1
    records = {row["name"]: row for row in read_json(out / "summary.json")["runs"]}
    assert records["shared"]["status"] == "error"
    assert "constrain" in records["shared"]["error"].lower()
    assert not (out / "shared").exists()
    for name in ("one", "both"):
        assert records[name]["status"] == "ok"
        info = read_json(out / name / "diagnostics.json")
        assert info["controls"]["smoothness"] == "auto"
        assert len(info["smoothing_path"]) > 1
        chosen = next(r for r in info["smoothing_path"] if r["smoothness"] == info["smoothness"])
        assert not chosen["error"]
        assert chosen["pressure_cost"] == pytest.approx(sum(info["pressure_cost_by_receiver"]))
        n = sum(info["readings_used"])
        assert chosen["score"] == pytest.approx(
            n * chosen["pressure_cost"] / (n - chosen["effective_df"]) ** 2
        )
        assert chosen["score"] == min(
            row["score"] for row in info["smoothing_path"] if row["score"] is not None
        )
        assert (out / name / "prediction.csv").is_file()


def test_selection_distinguishes_gaps_from_excluded_readings(mixed):
    root = mixed / "single-B"
    rows = read_csv(root / "pressure.csv")
    assert {r["receiver"] for r in rows} == {"B"}
    # Explicit periods in the test data. Samples exactly at a switch belong
    # to the preceding period and the initial idle period is not a buildup.
    usable = {t for t in TIMES if (8 < t <= 12 or 16 < t <= 24) and t != 9}
    assert {float(r["time"]) for r in rows if r["used"] == "1"} == usable
    assert {float(r["time"]) for r in rows if not r["observed"]} == {9}
    assert read_json(root / "diagnostics.json")["readings_used"] == [len(usable)]
    expected = 1 / sum((93 - float(r["observed"])) ** 2 for r in rows if r["used"] == "1")
    assert all(float(r["weight"]) == pytest.approx(expected) for r in rows if r["used"] == "1")
    joint = read_csv(mixed / "shared" / "pressure.csv")
    assert {(float(r["time"]), r["receiver"]) for r in joint if r["used"] == "0"} == {
        (2, "A"),
        (9, "B"),
    }


def test_failed_run_is_isolated_and_repeated_only_selects_jobs(case, tmp_path):
    config = read_json(case)
    config["runs"].insert(
        1, {"name": "bad", "method": "single", "receiver": "unknown", "source": "qB"}
    )
    case.write_text(json.dumps(config))
    out = tmp_path / "with-failure"
    assert run(case, out) == 1
    status = {r["name"]: r["status"] for r in read_json(out / "summary.json")["runs"]}
    assert status == {
        "bad": "error",
        "single-B": "ok",
        "directed": "ok",
        "shared": "ok",
        "reference": "ok",
    }
    assert not (out / "bad").exists()
    selected = tmp_path / "subset"
    assert run(case, selected, "reference", "single-B") == 0
    assert {r["name"] for r in read_json(selected / "case.json")["runs"]} == {
        "single-B",
        "reference",
    }
    assert {r["name"] for r in read_json(selected / "summary.json")["runs"]} == {
        "single-B",
        "reference",
    }
    for name in ("bad", "directed", "shared"):
        assert not (selected / name).exists()
    for name in ("single-B", "reference"):
        assert (selected / name / "pressure.csv").is_file()
