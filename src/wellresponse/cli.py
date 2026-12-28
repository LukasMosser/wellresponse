"""Dispatch case files or fit a single well directly from two CSVs."""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__, fit


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("expected a finite number")
    return value


def _smoothness(text):
    if text == "auto":
        return text
    try:
        return _finite(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a finite number or 'auto'") from None


def _parser():
    parser = argparse.ArgumentParser(
        prog="wr",
        description="WellResponse fits one well from two CSVs or runs a case with 'wr run CASE.json -o DIR'.",
        epilog="For multiwell, constrained, forward and batch runs see 'wr run --help'.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"WellResponse {__version__}")
    parser.add_argument("pressure_csv", type=Path, help="CSV of elapsed time and absolute pressure")
    parser.add_argument("rates_csv", type=Path, help="CSV of period start times and signed rates")
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        default=argparse.SUPPRESS,
        type=Path,
        help="results directory, existing files are never replaced",
    )
    columns = parser.add_argument_group("input columns")
    columns.add_argument("--time-col", default="time", help="observation time")
    columns.add_argument("--pressure-col", default="pressure", help="measured pressure")
    columns.add_argument("--start-col", default="start", help="rate start time")
    columns.add_argument("--rate-col", default="rate", help="production positive, shut-in zero")
    model = parser.add_argument_group("fit controls")
    model.add_argument("--nodes", type=int, default=21, help="number of log-spaced lag nodes")
    model.add_argument(
        "--first-lag", type=_finite, help="first node, otherwise smallest positive lag"
    )
    model.add_argument(
        "--duration",
        type=_finite,
        default=0.0,
        help="pressure averaging window ending at each time, zero for point samples",
    )
    model.add_argument("--p0", type=_finite, help="fixed initial pressure, otherwise estimated")
    model.add_argument(
        "--rate-weight",
        type=_finite,
        help="positive penalty on nonzero rate adjustments, omit to fix all rates",
    )
    model.add_argument("--pressure-weight", type=_finite, default=1.0, help="pressure error weight")
    model.add_argument(
        "--smoothness",
        type=_smoothness,
        default=1.0,
        metavar="WEIGHT|auto",
        help="nonnegative regularization weight or 'auto' for generalized cross-validation",
    )
    model.add_argument(
        "--penalty",
        choices=["curvature", "slope"],
        default="curvature",
        help="regularization of the log derivative",
    )
    model.add_argument("--initial", type=_finite, help="positive starting derivative on every node")
    model.add_argument("--max-nfev", type=int, default=300, help="maximum function evaluations")
    return parser


def _read_pair(path, first, second):
    """Read only the requested numeric columns. Keep input row order."""
    if first == second:
        raise ValueError(f"{path}: choose two distinct columns")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header:
            raise ValueError(f"{path}: missing header")
        for key in (first, second):
            if header.count(key) != 1:
                raise ValueError(f"{path}: expected exactly one {key!r} column, found {header}")
        indices = (header.index(first), header.index(second))
        rows = []
        for row in reader:
            if not row:
                continue
            where = f"{path}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{where}: expected {len(header)} fields, found {len(row)}")
            pair = []
            for i in indices:
                try:
                    value = float(row[i])
                except ValueError:
                    raise ValueError(f"{where}: invalid number in {header[i]!r}") from None
                if not math.isfinite(value):
                    raise ValueError(f"{where}: nonfinite number in {header[i]!r}")
                pair.append(value)
            rows.append(pair)
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return np.asarray(rows, dtype=float).T


def _make_grid(t, starts, first, nodes):
    if nodes < 2:
        raise ValueError("--nodes must be at least 2")
    if np.any(np.diff(starts) <= 0):
        raise ValueError("rate start times must be strictly increasing")
    last = t.max() - starts[0]
    if not np.isfinite(last) or last <= 0:
        raise ValueError("need at least one pressure sample after the first rate start")
    if first is None:
        # Exact switch times still carry a signal from the previous period.
        previous = np.searchsorted(starts, t, side="left") - 1
        mask = previous >= 0
        first = np.min(t[mask] - starts[previous[mask]])
    if not 0 < first < last:
        raise ValueError(f"set --first-lag above zero and below the last lag ({last:g})")
    return np.geomspace(first, last, nodes)


def _write_csv(path, header, *columns):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(zip(*columns, strict=True))


def _run(args):
    out = args.output
    for filename in ("response.csv", "pressure.csv", "rates.csv", "diagnostics.json"):
        path = out / filename
        if path.exists() or path.is_symlink():
            raise ValueError(f"{path} already exists, choose another --output directory")

    t, pressure = _read_pair(args.pressure_csv, args.time_col, args.pressure_col)
    starts, rates = _read_pair(args.rates_csv, args.start_col, args.rate_col)
    grid = _make_grid(t, starts, args.first_lag, args.nodes)
    controls = {
        "duration": args.duration,
        "p0": args.p0,
        "rate_weight": args.rate_weight,
        "pressure_weight": args.pressure_weight,
        "smoothness": args.smoothness,
        "penalty": args.penalty,
        "initial": args.initial,
        "max_nfev": args.max_nfev,
    }
    result = fit(t, pressure, starts, rates, grid, **controls)
    adjustments = result.rates - rates
    rms = float(np.sqrt(np.mean(np.square(result.residuals))))
    diagnostics = {
        "n_pressure": len(t),
        "n_periods": len(starts),
        "nodes": len(grid),
        "first_lag": float(grid[0]),
        "last_lag": float(grid[-1]),
        "p0": float(result.p0),
        "smoothness": result.smoothness,
        "smoothing_path": [asdict(point) for point in result.smoothing_path],
        "objective": float(result.objective),
        "terms": {key: float(value) for key, value in result.terms.items()},
        "optimality": float(result.optimality),
        "termination": result.termination,
        "data_rank": int(result.data_rank),
        "parameter_count": int(result.parameter_count),
        "pressure_rms": rms,
        "max_abs_rate_adjustment": float(np.max(np.abs(adjustments))),
        "nfev": int(result.nfev),
        "warnings": list(result.warnings),
        "controls": controls,
        "columns": {key: value for key, value in vars(args).items() if key.endswith("_col")},
    }
    summary = json.dumps(diagnostics, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out / "response.csv",
        "lag unit_pressure derivative log_derivative",
        result.grid,
        result.unit_pressure,
        result.derivative,
        result.log_derivative,
    )
    _write_csv(
        out / "pressure.csv",
        "time pressure predicted residual",
        t,
        pressure,
        result.predicted,
        result.residuals,
    )
    _write_csv(
        out / "rates.csv",
        "start rate fitted_rate adjustment",
        starts,
        rates,
        result.rates,
        adjustments,
    )
    with (out / "diagnostics.json").open("x", encoding="utf-8") as stream:
        stream.write(summary + "\n")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"Saved fit in {out} (p0 = {result.p0:.8g}, pressure RMS = {rms:.6g})")


def main(argv=None):
    """Keep the original two-CSV interface alongside named runs."""
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "run":
        from .batch import main as run

        return run(argv[1:])
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        _run(args)
    except (
        ValueError,
        RuntimeError,
        OSError,
        ArithmeticError,
        csv.Error,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))
