"""Shared input errors must leave the requested output location untouched."""

import json
from pathlib import Path

import pytest

from wellresponse.cli import main

CASES = Path(__file__).resolve().parents[1] / "examples" / "cases"


@pytest.fixture
def case(tmp_path):
    (tmp_path / "p.csv").write_text("time,p\n1,10\n2,9\n3,8\n")
    (tmp_path / "q.csv").write_text("start,q\n0,1\n")
    return {
        "pressure": "p.csv",
        "rates": "q.csv",
        "runs": [{"method": "single", "name": "a", "grid": [1.0, 3.0]}],
    }


def run(case, tmp_path, *args):
    path = tmp_path / "config.json"
    path.write_text(case if isinstance(case, str) else json.dumps(case))
    return main(["run", str(path), "-o", str(tmp_path / "out"), *args])


@pytest.mark.parametrize(
    "override",
    [
        {"runs": []},
        {"runs": None},
        {"runs": [{"method": "single", "name": "../x"}]},
        {"runs": [{"method": "single", "name": "inputs"}]},
        {"runs": [{"method": "single", "name": "x"}, {"method": "multiwell", "name": "X"}]},
        {"pressure": "missing.csv"},
        {"pressure": None},
        {"times": "p.csv"},
        {"unknown": 1},
        {"receivers": ["p", "p"]},
        {"sources": ["not_a_rate"]},
        {"sources": []},
        {"defaults": []},
        {"prediction": {"times": "p.csv"}},
    ],
)
def test_bad_config_is_rejected_before_publication(case, tmp_path, override):
    with pytest.raises(SystemExit) as err:
        run(case | override, tmp_path)
    assert err.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "content", ['{"rates":0,"rates":1}', '{"runs":[1e999]}', "[NaN]", "[Infinity]"]
)
def test_duplicate_keys_and_nonfinite_numbers(tmp_path, content, capsys):
    with pytest.raises(SystemExit):
        run(content, tmp_path)
    message = capsys.readouterr().err
    assert "duplicate JSON" in message or "nonfinite JSON" in message


@pytest.mark.parametrize(
    "text",
    [
        "start,q\n0,1\n0,2\n",
        "start,q\n0,\n",
        "start,q\n0,1,0\n",
        "start,q,q\n0,1,1\n",
        "start,q\n0,NaN\n",
        "start,q\n",
    ],
)
def test_malformed_rate_inputs(tmp_path, case, text):
    (tmp_path / "q.csv").write_text(text)
    with pytest.raises(SystemExit):
        run(case, tmp_path)
    assert not (tmp_path / "out").exists()


def test_unknown_selection_and_existing_destination(tmp_path, case):
    with pytest.raises(SystemExit):
        run(case, tmp_path, "--only", "missing")
    dst = tmp_path / "out"
    dst.mkdir()
    (dst / "keep").write_text("mine")
    with pytest.raises(SystemExit):
        run(case, tmp_path)
    assert (dst / "keep").read_text() == "mine"


@pytest.mark.parametrize("invalid", ["automatic", "1", True, None, [0.1]])
def test_smoothness_rejects_other_json_types(case, tmp_path, invalid):
    case["runs"][0]["smoothness"] = invalid
    assert run(case, tmp_path) == 1
    record = json.loads((tmp_path / "out" / "summary.json").read_text())["runs"][0]
    assert record["status"] == "error"
    assert "smoothness" in record["error"]


@pytest.mark.parametrize("name", ["forward", "imperial"])
def test_bundled_examples(tmp_path, name):
    dst = tmp_path / "out"
    assert main(["run", str(CASES / f"{name}.json"), "-o", str(dst)]) == 0
    if name == "imperial":
        info = json.loads((dst / "curvature" / "diagnostics.json").read_text())
        assert info["pressure_rms"] == pytest.approx(1.01118, abs=1e-4)
    else:
        assert (dst / "two-wells" / "pressure.csv").read_text().startswith("time,p1,p2")
