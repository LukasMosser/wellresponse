"""Validated JSON descriptions of forward models and local simulation output."""

import csv
import json
from inspect import signature
from math import isfinite

import numpy as np

from . import forward as fw

_MODELS = {
    "line_source": fw.LineSource,
    "plane_boundary": fw.PlaneBoundary,
    "parallel_faults": fw.ParallelFaults,
    "uniform_flux_fracture": fw.UniformFluxFracture,
    "radial_well": fw.RadialWell,
    "gringarten_approximation": fw.GringartenApproximation,
    "bilinear_fracture": fw.BilinearFracture,
    "radial_fv": fw.RadialFV,
    "closed_rectangle": fw.ClosedRectangle,
}


def _number(value, key):
    if type(value) in (int, float):
        try:
            if isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{key} must be a finite JSON number")


def _parameter(key, value, default):
    if value is None and default is None:
        return None
    if key in ("method", "boundary"):
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        return value
    if key in ("order", "cells"):
        if type(value) is not int:
            raise ValueError(f"{key} must be an integer")
        return value
    if key in ("size", "source", "receiver"):
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{key} must be a two-element array")
        return tuple(_number(x, key) for x in value)
    return _number(value, key)


def _model(spec):
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise TypeError("expected a model object or null")
    key = spec.get("model")
    if not isinstance(key, str) or key not in _MODELS:
        raise ValueError(f"unknown model {key!r}, choose from {', '.join(_MODELS)}")
    constructor = _MODELS[key]
    fields = signature(constructor).parameters
    kwargs = {}
    for name, value in spec.items():
        if name == "model":
            continue
        if name not in fields:
            raise ValueError(f"unknown {key} parameter {name!r}")
        kwargs[name] = _parameter(name, value, fields[name].default)
    missing = [k for k, param in fields.items() if k not in kwargs and param.default is param.empty]
    if missing:
        raise ValueError(f"missing {key} parameters {missing}")
    return constructor(**kwargs)


def _names(names, reserved):
    if (
        not isinstance(names, (list, tuple))
        or not names
        or any(not isinstance(x, str) or not x.strip() for x in names)
    ):
        raise ValueError(f"expected nonempty column names after {reserved}")
    if reserved in names or len(set(names)) != len(names):
        raise ValueError(f"duplicate column name in {[reserved, *names]}")
    return list(names)


def _array(values, key, ndim):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError(f"{key} must be a nonempty finite {ndim}-D numeric array")
    return np.asarray(a, float)


def _write(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def _curves(specs, lag, receivers, sources):
    models = []
    curves = []
    for i, row in enumerate(specs):
        models.append([])
        for j, spec in enumerate(row):
            try:
                model = _model(spec)
                if model is None:
                    unit = derivative = np.zeros_like(lag)
                else:
                    unit = model.step(lag)
                    derivative = model.derivative(lag)
                    if not np.isfinite(unit).all() or not np.isfinite(derivative).all():
                        raise ValueError("nonfinite unit response")
            except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                raise ValueError(
                    f"responses[{i}][{j}] ({receivers[i]} from {sources[j]}): {exc}"
                ) from exc
            models[i].append(model)
            label = None if spec is None else spec["model"]
            curves.append((receivers[i], sources[j], unit, derivative, label))
    return models, curves


def run_forward(job, times, starts, rates, lag, receivers, sources, out):
    """Evaluate a forward job. The caller supplies arrays and an existing fresh directory."""
    if not isinstance(job, dict) or job.get("method") != "forward":
        raise ValueError("expected a forward job")
    unknown = job.keys() - {"name", "method", "p0", "responses"}
    if unknown:
        raise ValueError(f"unknown forward fields {sorted(unknown)}")
    name = job.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("forward job requires a nonempty name")
    receivers = _names(receivers, "time")
    sources = _names(sources, "start")
    times = _array(times, "times", 1)
    starts = _array(starts, "starts", 1)
    rates = _array(rates, "rates", 2)
    lag = _array(lag, "lag", 1)
    if np.any(lag < 0):
        raise ValueError("lag must be nonnegative")
    if rates.shape != (len(starts), len(sources)):
        raise ValueError("rates must have one row per start and one column per source")
    p0 = job.get("p0", 0.0)
    if not isinstance(p0, list):
        p0 = [p0] * len(receivers)
    if len(p0) != len(receivers):
        raise ValueError("p0 must be scalar or have one value per receiver")
    p0 = [_number(value, "p0") for value in p0]
    specs = job.get("responses")
    if (
        not isinstance(specs, list)
        or len(specs) != len(receivers)
        or any(not isinstance(row, list) or len(row) != len(sources) for row in specs)
    ):
        raise ValueError("responses must have one row per receiver and one entry per source")

    for filename in ("pressure.csv", "rates.csv", "response.csv", "diagnostics.json"):
        if (out / filename).exists():
            raise FileExistsError(f"refusing to replace {out / filename}")
    models, curves = _curves(specs, lag, receivers, sources)
    pressure = fw.simulate(times, starts, rates, models, p0=p0)
    if not np.isfinite(pressure).all():
        raise ValueError("nonfinite simulated pressure")
    summary = {
        "name": name,
        "method": "forward",
        "samples": len(times),
        "periods": len(starts),
        "lags": len(lag),
        "receivers": receivers,
        "sources": sources,
        "p0": p0,
        "responses": specs,
        "active_links": sum(m is not None for row in models for m in row),
        "pressure_min": pressure.min(axis=0).tolist(),
        "pressure_max": pressure.max(axis=0).tolist(),
    }
    diagnostics = json.dumps(summary, indent=2, allow_nan=False)
    _write(out / "pressure.csv", ["time", *receivers], zip(times, *pressure.T, strict=True))
    _write(out / "rates.csv", ["start", *sources], zip(starts, *rates.T, strict=True))
    _write(
        out / "response.csv",
        ["lag", "receiver", "source", "unit_pressure", "derivative", "model"],
        (
            (u, receiver, source, value, slope, model)
            for receiver, source, values, slopes, model in curves
            for u, value, slope in zip(lag, values, slopes, strict=True)
        ),
    )
    with (out / "diagnostics.json").open("x", encoding="utf-8") as file:
        file.write(diagnostics + "\n")
    return summary
