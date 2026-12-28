"""End-to-end CSV checks for the installed CLI and its input guards."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wellresponse import __version__
from wellresponse.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("args, usage", [([], "usage: wr "), (["run"], "usage: wr run ")])
def test_command_help(args, usage, capsys):
    with pytest.raises(SystemExit) as exc:
        main([*args, "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert help_text.startswith(usage) and "WellResponse" in help_text


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"WellResponse {__version__}"


@pytest.fixture
def simple_case(tmp_path):
    # U(lag)=lag and a rectangular pulse of height two, shifted away from t=0.
    pressure = tmp_path / "p.csv"
    rates = tmp_path / "q.csv"
    pressure.write_text(
        "time,pressure\n" + "".join(f"{10 + i},{100 - 2 * min(i, 8)}\n" for i in range(1, 17)),
        encoding="utf-8-sig",
    )
    rates.write_text("start,rate\n10,2\n18,0\n", encoding="utf-8")
    return [str(pressure), str(rates), "-o", str(tmp_path / "fit")]


@pytest.mark.parametrize("averaged", [False, True])
def test_fixed_rates_estimate_initial_pressure(simple_case, averaged):
    args = [*simple_case, "--nodes", "5", "--initial", "1"]
    if averaged:
        # Average drawdown during production is one unit lower than its end value.
        Path(simple_case[0]).write_text(
            "time,pressure\n"
            + "".join(f"{10 + i},{101 - 2 * i if i <= 8 else 84}\n" for i in range(1, 17))
        )
        args.extend(["--duration", "1"])
    main(args)
    out = Path(simple_case[3])
    summary = json.loads((out / "diagnostics.json").read_text())
    assert summary["controls"]["p0"] is None
    assert summary["controls"]["duration"] == float(averaged)
    assert summary["smoothness"] == 1.0
    assert summary["smoothing_path"] == []
    assert summary["p0"] == pytest.approx(100.0)
    assert summary["max_abs_rate_adjustment"] == 0
    assert summary["pressure_rms"] < 1e-6
    response = np.genfromtxt(out / "response.csv", delimiter=",", names=True)
    np.testing.assert_allclose(response["lag"], [1, 2, 4, 8, 16])
    np.testing.assert_allclose(response["derivative"], response["lag"], rtol=1e-5)
    np.testing.assert_allclose(response["unit_pressure"], response["lag"], rtol=1e-5)
    np.testing.assert_allclose(np.exp(response["log_derivative"]), response["derivative"])


def test_auto_smoothness_reports_weighted_search(simple_case):
    pressure = Path(simple_case[0])
    pressure.write_text(pressure.read_text(encoding="utf-8-sig").replace("14,92", "14,92.1"))
    main(
        [
            *simple_case,
            "--smoothness",
            "auto",
            "--penalty",
            "slope",
            "--pressure-weight",
            "2.5",
            "--nodes",
            "5",
            "--initial",
            "1",
            "--p0",
            "100",
        ]
    )
    summary = json.loads((Path(simple_case[3]) / "diagnostics.json").read_text())
    assert summary["controls"]["smoothness"] == "auto"
    path = summary["smoothing_path"]
    assert len(path) > 1
    assert set(path[0]) == {"smoothness", "pressure_cost", "effective_df", "score", "error"}
    chosen = next(row for row in path if row["smoothness"] == summary["smoothness"])
    assert not chosen["error"]
    assert np.isfinite(chosen["score"])
    assert 0 <= chosen["effective_df"] <= summary["n_pressure"]
    assert chosen["pressure_cost"] == pytest.approx(
        2.5 * summary["n_pressure"] * summary["pressure_rms"] ** 2
    )


@pytest.mark.parametrize("value", ["automatic", "NaN", "inf"])
def test_invalid_smoothness(simple_case, value, capsys):
    with pytest.raises(SystemExit) as exc:
        main([*simple_case, "--smoothness", value])
    assert exc.value.code == 2
    assert "--smoothness" in capsys.readouterr().err
    assert not Path(simple_case[3]).exists()


def test_imperial_command(tmp_path):
    data = ROOT / "digitized" / "imperial"
    command = [
        sys.executable,
        "-m",
        "wellresponse",
        str(data / "2002_pressure.csv"),
        str(data / "2008_table1.csv"),
        "-o",
        str(tmp_path),
        "--time-col",
        "time_inferred",
        "--pressure-col",
        "p_red_5pct",
        "--start-col",
        "start",
        "--rate-col",
        "q_measured",
        "--p0",
        "60",
        "--first-lag",
        "2",
        "--nodes",
        "21",
        "--rate-weight",
        "44.8676",
        "--smoothness",
        "1.21351",
        "--initial",
        "0.5",
    ]
    # Also works for an uninstalled source checkout.
    completed = subprocess.run(
        command, cwd=ROOT / "src", capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    summary = json.loads((tmp_path / "diagnostics.json").read_text())
    assert summary["p0"] == 60
    assert summary["smoothness"] == 1.21351
    assert summary["smoothing_path"] == []
    assert summary["n_pressure"] == 273
    assert summary["n_periods"] == 15
    assert summary["pressure_rms"] == pytest.approx(1.01118, abs=1e-4)
    assert summary["first_lag"] == 2
    assert summary["last_lag"] == 200000
    assert sum(summary["terms"].values()) == pytest.approx(summary["objective"])
    assert 0 < summary["data_rank"] <= summary["parameter_count"]
    with (tmp_path / "rates.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15
    assert float(rows[0]["fitted_rate"]) == pytest.approx(1.57332, abs=1e-4)
    assert all(float(row["fitted_rate"]) == 0 for row in rows if float(row["rate"]) == 0)
    p = np.genfromtxt(tmp_path / "pressure.csv", delimiter=",", names=True)
    np.testing.assert_allclose(p["residual"], p["pressure"] - p["predicted"], atol=1e-12)


@pytest.mark.parametrize(
    ("pressure", "pattern"),
    [
        ("", "missing header"),
        ("time,pressure\n", "no data rows"),
        ("time,value\n0,1\n", "pressure"),
        ("time,pressure,pressure\n0,1,2\n", "exactly one"),
        ("time,pressure\n0,14,55\n", "expected 2 fields"),
        ("time,pressure\n1,bad\n", "p.csv:2: invalid number"),
        ("time,pressure\n1,NaN\n", "p.csv:2: nonfinite"),
    ],
)
def test_bad_csv(simple_case, pressure, pattern, capsys):
    Path(simple_case[0]).write_text(pressure)
    with pytest.raises(SystemExit) as exc:
        main(simple_case)
    assert exc.value.code == 2
    assert pattern in capsys.readouterr().err
    assert not Path(simple_case[3]).exists()


@pytest.mark.parametrize(
    ("option", "value"), [("--first-lag", "0"), ("--first-lag", "16"), ("--nodes", "1")]
)
def test_grid_rejected(simple_case, option, value, capsys):
    with pytest.raises(SystemExit) as exc:
        main([*simple_case, option, value])
    assert exc.value.code == 2
    assert option in capsys.readouterr().err
    assert not Path(simple_case[3]).exists()


def test_unordered_schedule(simple_case, capsys):
    Path(simple_case[1]).write_text("start,rate\n10,1\n10,0\n")
    with pytest.raises(SystemExit) as exc:
        main(simple_case)
    assert exc.value.code == 2
    assert "strictly increasing" in capsys.readouterr().err
    assert not Path(simple_case[3]).exists()


def test_failed_solver_does_not_publish_results(simple_case, capsys, monkeypatch):
    def fail(*args, **options):
        raise RuntimeError("failure to converge")

    monkeypatch.setattr("wellresponse.cli.fit", fail)
    with pytest.raises(SystemExit) as exc:
        main(simple_case)
    assert exc.value.code == 2
    assert "failure to converge" in capsys.readouterr().err
    assert not Path(simple_case[3]).exists()


def test_no_overwrite(simple_case, capsys):
    out = Path(simple_case[3])
    out.mkdir()
    keep = out / "diagnostics.json"
    keep.write_text("protected")
    with pytest.raises(SystemExit) as exc:
        main(simple_case)
    assert exc.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert list(out.iterdir()) == [keep]
    assert keep.read_text() == "protected"
