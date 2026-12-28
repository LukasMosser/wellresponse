"""Read a local JSON case and its named CSV columns. No solver logic here."""

import csv
import json
import re
import shutil
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def write_json(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def table(path, header, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite(token):
    raise ValueError(f"nonfinite JSON number {token}, use null or 'fixed' where applicable")


def _finite_float(token):
    value = float(token)
    if not np.isfinite(value):
        _reject_nonfinite(token)
    return value


def fields(obj, required, optional, label):
    if not isinstance(obj, dict):
        raise TypeError(f"{label} must be an object")
    unknown = obj.keys() - required - optional
    missing = required - obj.keys()
    if unknown:
        raise ValueError(f"unknown {label} fields {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing {label} fields {sorted(missing)}")


def load_case(path):
    with path.open(encoding="utf-8-sig") as stream:
        case = json.load(
            stream,
            object_pairs_hook=_unique_keys,
            parse_constant=_reject_nonfinite,
            parse_float=_finite_float,
        )
    fields(
        case,
        {"rates", "runs"},
        {
            "times",
            "pressure",
            "receivers",
            "sources",
            "time_column",
            "start_column",
            "prediction",
            "defaults",
        },
        "case",
    )
    if ("times" in case) == ("pressure" in case):
        raise ValueError("provide either pressure or times")
    if "times" in case and "receivers" not in case:
        raise ValueError("a times-only case must name its receivers")
    if not isinstance(case.get("defaults", {}), dict):
        raise TypeError("defaults must be an object")
    if not isinstance(case["runs"], list) or not case["runs"]:
        raise ValueError("runs must be a nonempty list")
    names = set()
    for job in case["runs"]:
        if not isinstance(job, dict) or not isinstance(job.get("method"), str):
            raise TypeError("each run needs a method")
        name = job.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(
                "run names must start with a letter or digit and use letters, digits, _ or -"
            )
        if name.lower() in names or name.lower() == "inputs":
            raise ValueError(f"duplicate or reserved run name {name!r}")
        names.add(name.lower())
    if "prediction" in case:
        fields(
            case["prediction"],
            {"times", "rates"},
            {"time_column", "start_column", "duration"},
            "prediction",
        )
    return case


def archive_inputs(case, base, out):
    """Snapshot before reading so case.json always replays the same bytes."""
    archive = deepcopy(case)
    inputs = out / "inputs"
    inputs.mkdir()
    for prefix, config in (("", archive), ("prediction_", archive.get("prediction", {}))):
        for key in ("pressure", "times", "rates"):
            if key not in config:
                continue
            value = config[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must give a CSV path")
            path = base / value
            if not path.is_file():
                raise ValueError(f"missing input file {path}")
            target = inputs / f"{prefix}{key}.csv"
            shutil.copyfile(path, target)
            config[key] = target.relative_to(out).as_posix()
    write_json(out / "case.json", archive)
    return archive


def _read(path, key, names, *, gaps=False):
    """Keep exact row order. Only pressure columns may have missing data."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or not all(h.strip() for h in header):
            raise ValueError(f"{path.name}: expected unique, nonempty headers")
        if names is None:
            names = [h for h in header if h != key]
        if not isinstance(names, list) or any(
            not isinstance(n, str) or not n.strip() for n in names
        ):
            raise ValueError(f"{path.name}: expected a list of column names")
        cols = [key, *names]
        if len(set(cols)) != len(cols) or not all(h in header for h in cols):
            raise ValueError(f"{path.name}: expected distinct columns {cols}, found {header}")
        indices = [header.index(h) for h in cols]
        data = []
        for row in reader:
            if not row:
                continue
            location = f"{path.name}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{location}: expected {len(header)} fields")
            parsed = []
            for k in indices:
                token = row[k].strip()
                if gaps and header[k] != key and token.lower() in ("", "nan"):
                    parsed.append(np.nan)
                    continue
                try:
                    value = float(token)
                except ValueError:
                    raise ValueError(f"{location}: invalid number in {header[k]}") from None
                if not np.isfinite(value):
                    raise ValueError(f"{location}: nonfinite {header[k]}")
                parsed.append(value)
            data.append(parsed)
    if not data:
        raise ValueError(f"no data in {path.name}")
    array = np.asarray(data)
    return array[:, 0], array[:, 1:], names


@dataclass
class History:
    time: np.ndarray
    pressure: np.ndarray | None
    starts: np.ndarray
    rates: np.ndarray
    receivers: list[str]
    sources: list[str]
    prediction: tuple | None


def read_history(case, base: Path):
    time_col = case.get("time_column", "time")
    start_col = case.get("start_column", "start")
    if "pressure" in case:
        t, p, receivers = _read(base / case["pressure"], time_col, case.get("receivers"), gaps=True)
    else:
        t, _, _ = _read(base / case["times"], time_col, [])
        p, receivers = None, case["receivers"]
    starts, rates, sources = _read(base / case["rates"], start_col, case.get("sources"))
    if not sources or not isinstance(receivers, list) or not receivers:
        raise ValueError("at least one receiver and source are required")
    if any(not isinstance(n, str) or not n.strip() for n in receivers) or len(
        set(receivers)
    ) != len(receivers):
        raise ValueError("receivers must be distinct nonempty column names")
    if np.any(np.diff(starts) <= 0):
        raise ValueError("rate start times must be strictly increasing")
    prediction = None
    if spec := case.get("prediction"):
        tv, _, _ = _read(base / spec["times"], spec.get("time_column", time_col), [])
        sv, qv, _ = _read(base / spec["rates"], spec.get("start_column", start_col), sources)
        if np.any(np.diff(sv) <= 0):
            raise ValueError("prediction rates must have increasing starts")
        if "duration" in spec and (
            type(spec["duration"]) not in (int, float) or spec["duration"] < 0
        ):
            raise ValueError("prediction duration must be a nonnegative number")
        prediction = tv, sv, qv, spec.get("duration")
    return History(t, p, starts, rates, receivers, sources, prediction)


def make_grid(spec, history):
    """Either a vector of lags or a log-spaced interval with optional tail knots."""
    if isinstance(spec, list):
        if any(type(x) not in (int, float) for x in spec):
            raise ValueError("grid requires numeric lags")
        grid = np.asarray(spec, float)
    else:
        fields(spec, {"first"}, {"last", "nodes", "tail"}, "grid")
        first = spec["first"]
        last = spec.get("last", float(history.time.max() - history.starts[0]))
        nodes = spec.get("nodes", 21)
        if type(first) not in (int, float) or type(last) not in (int, float):
            raise ValueError("first and last lags must be numbers")
        if type(nodes) is not int or nodes < 2 or not 0 < first < last:
            raise ValueError("grid requires nodes >= 2 and 0 < first < last")
        tail = spec.get("tail", [])
        if not isinstance(tail, list) or any(type(x) not in (int, float) for x in tail):
            raise ValueError("grid tail must list numeric lags")
        grid = np.concatenate([np.geomspace(first, last, nodes), tail])
    if (
        grid.ndim != 1
        or len(grid) < 2
        or not np.isfinite(grid).all()
        or grid[0] <= 0
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("grid must have at least two finite increasing positive lags")
    return grid
