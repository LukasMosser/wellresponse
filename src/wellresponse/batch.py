"""Run a file-based experiment. Each method receives the same input snapshot."""

import argparse
import csv
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy

from . import __version__
from .case_io import archive_inputs, load_case, make_grid, read_history, write_json
from .fit_job import run_fit
from .forward_job import run_forward

RUN_ERRORS = (
    ValueError,
    TypeError,
    RuntimeError,
    ArithmeticError,
    OSError,
    csv.Error,
    np.linalg.LinAlgError,
)


def _versions():
    return {
        "wellresponse": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _run_one(job, history, out):
    if "grid" not in job:
        raise ValueError("provide a grid for the response lags")
    grid = make_grid(job["grid"], history)
    if job["method"] == "forward":
        controls = {key: value for key, value in job.items() if key != "grid"}
        return run_forward(
            controls,
            history.time,
            history.starts,
            history.rates,
            grid,
            history.receivers,
            history.sources,
            out,
        )
    if job["method"] in ("single", "multiwell", "constrained"):
        return run_fit(job, history, grid, out)
    raise ValueError("method must be single, multiwell, constrained or forward")


def _run_all(case, history, root):
    records = []
    for run in case["runs"]:
        name = run["name"]
        record = {"name": name, "method": run["method"]}
        records.append(record)
        job = {**case.get("defaults", {}), **run}
        # Discard unfinished tables if this job fails, then continue with its neighbors.
        try:
            with TemporaryDirectory(dir=root.parent) as tmp:
                result = _run_one(job, history, Path(tmp))
                Path(tmp).rename(root / name)
        except RUN_ERRORS as exc:
            record.update(status="error", error=str(exc))
            print(f"{name} failed: {exc}", file=sys.stderr)
            continue
        record.update(status="ok", diagnostics=f"{name}/diagnostics.json")
        for key in ("pressure_rms", "objective", "data_rank", "parameter_count", "warnings"):
            if key in result:
                record[key] = result[key]
        label = (
            f"pressure RMS {result['pressure_rms']:.6g}"
            if "pressure_rms" in result
            else "simulated"
        )
        print(f"{name} ({run['method']})  {label}", flush=True)
        for warning in result.get("warnings", []):
            print(f"{name} warning: {warning}", file=sys.stderr)
    return records


def run_case(path, output, only=None):
    """Publish a replayable case, a run summary and all successful result directories."""
    case = load_case(path)
    if only:
        missing = set(only) - {run["name"] for run in case["runs"]}
        if missing:
            raise ValueError(f"unknown runs {sorted(missing)}")
        case["runs"] = [run for run in case["runs"] if run["name"] in only]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory, {output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "results"
        root.mkdir()
        archive = archive_inputs(case, path.parent, root)
        history = read_history(archive, root)
        records = _run_all(archive, history, root)
        write_json(root / "summary.json", {"versions": _versions(), "runs": records})
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"refusing to replace {output}")
        root.rename(output)
    return records


def main(argv):
    parser = argparse.ArgumentParser(
        prog="wr run",
        allow_abbrev=False,
        description="Run a WellResponse JSON case with single-well, multiwell or forward jobs.",
    )
    parser.add_argument(
        "case", type=Path, help="case file with CSV paths relative to its directory"
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="new results directory")
    parser.add_argument(
        "--only", metavar="NAME", action="append", help="select a named run (repeatable)"
    )
    args = parser.parse_args(argv)
    try:
        records = run_case(args.case, args.output, args.only)
    except RUN_ERRORS as exc:
        parser.error(str(exc))
    print(f"Saved {args.output / 'summary.json'}")
    return int(any(r["status"] == "error" for r in records))
