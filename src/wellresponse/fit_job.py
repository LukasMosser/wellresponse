"""Translate one case-file run into a public solver call and lossless fit tables."""

from dataclasses import asdict, replace

import numpy as np

from .case_io import fields, make_grid, table, write_json
from .constraints import MultiwellConstraints
from .response import averaged_step
from .solver import fit, fit_multiwell
from .weights import buildup_pressures, pressure_weights

COMMON = {
    "p0",
    "p0_weight",
    "rate_weight",
    "pressure_weight",
    "pressure_target",
    "normalization",
    "smoothness",
    "penalty",
    "initial",
    "max_nfev",
    "duration",
    "ftol",
    "derivative_bounds",
    "selection",
}
MULTI = {
    "receiver_sources",
    "connected",
    "reciprocal",
    "interference_power",
    "line_source_level",
    "line_source_time",
}


def _single_history(data, job):
    def select(names, field):
        if len(names) > 1 and field not in job:
            raise ValueError(f"single run requires {field} from {names}")
        name = job.get(field, names[0])
        if name not in names:
            raise ValueError(f"unknown {field} {name!r}")
        return names.index(name)

    i = select(data.receivers, "receiver")
    j = select(data.sources, "source")
    prediction = data.prediction
    if prediction is not None:
        t, s, q, duration = prediction
        prediction = t, s, q[:, [j]], duration
    return replace(
        data,
        pressure=data.pressure[:, [i]],
        rates=data.rates[:, [j]],
        receivers=[data.receivers[i]],
        sources=[data.sources[j]],
        prediction=prediction,
    )


def _precision(x):
    if isinstance(x, list):
        return [_precision(v) for v in x]
    if x == "fixed":
        return np.inf
    if type(x) not in (int, float) or x <= 0 or not np.isfinite(x):
        raise ValueError("rate_weight and p0_weight require positive numbers or 'fixed'")
    return x


def _numeric(value, name):
    if isinstance(value, list):
        for element in value:
            _numeric(element, name)
    elif value is None and name == "p0":
        return
    elif type(value) not in (int, float):
        raise ValueError(f"{name} requires JSON numbers")


def _solve(job, data, grid):
    single = job["method"] == "single"
    constrained = job["method"] == "constrained"
    options = COMMON | ({"receiver", "source"} if single else MULTI)
    if constrained:
        options.add("constraints")
    fields(job, {"name", "method", "grid"}, options, "fit")
    controls = {key: value for key, value in job.items() if key in COMMON | MULTI}
    for key in (
        "p0",
        "initial",
        "pressure_weight",
        "pressure_target",
        "line_source_time",
        "line_source_level",
        "derivative_bounds",
        "receiver_sources",
    ):
        if key == "initial" and controls.get(key) in ("plateau", "line_source"):
            continue
        if key in controls:
            _numeric(controls[key], key)
    if "smoothness" in controls:
        weight = controls["smoothness"]
        if weight != "auto" and type(weight) not in (int, float):
            raise ValueError("smoothness requires a number or 'auto'")
    for key in ("ftol", "max_nfev", "duration", "interference_power"):
        if key in controls and type(controls[key]) not in (int, float):
            raise ValueError(f"{key} requires a number")
    for key in ("rate_weight", "p0_weight"):
        if key in controls:
            controls[key] = _precision(controls[key])
    if "reciprocal" in controls and not isinstance(controls["reciprocal"], bool):
        raise ValueError("reciprocal must be true or false")
    if constrained:
        cfg = job.get("constraints")
        fields(
            cfg,
            {"interference_grid"},
            {
                "late_start",
                "interference_smoothness",
                "weight",
                "slopes",
                "crossing",
                "late_slope",
                "curvature",
                "history_nodes",
                "constraint_scaling",
                "ordered_constraints",
                "late_mode",
                "late_epsilon",
            },
            "constraints",
        )
        cfg = dict(cfg)
        for key in (
            "weight",
            "interference_smoothness",
            "late_slope",
            "late_start",
            "late_epsilon",
        ):
            if key in cfg and type(cfg[key]) not in (int, float):
                if key == "late_start" and cfg[key] is None:
                    continue
                raise ValueError(f"{key} requires a number")
        cfg["interference_grid"] = make_grid(cfg["interference_grid"], data)
        controls["constraints"] = MultiwellConstraints(**cfg)
        controls.setdefault("reciprocal", True)
        controls.setdefault("smoothness", 0.001)

    p = data.pressure
    selection = controls.pop("selection", "all")
    if selection == "buildups":
        order = controls.get("receiver_sources", list(range(p.shape[1])))
        if order != list(range(p.shape[1])):
            raise ValueError("buildups require gauges in source order")
        p = buildup_pressures(data.time, p, data.starts, data.rates)
    elif selection != "all":
        raise ValueError("selection must be all or buildups")
    normalization = controls.pop("normalization", "none")
    if normalization == "cumming":
        if "pressure_target" not in controls:
            raise ValueError("cumming normalization requires pressure_target")
        normalization = "none"  # The denominator needs the initialized model.
    elif "pressure_target" in controls:
        raise ValueError("pressure_target requires cumming normalization")
    weight = controls.get("pressure_weight", 1.0)
    if single:
        p, q = p[:, 0], data.rates[:, 0]
    else:
        q = data.rates
    pw = pressure_weights(p, controls.get("p0"), normalization=normalization, weight=weight)
    controls["pressure_weight"] = pw
    solver = fit if single else fit_multiwell
    result = solver(data.time, p, data.starts, q, grid, **controls)
    return result, pw.reshape(data.pressure.shape) / result.pressure_divisor


def _response_rows(m, data):
    """Keep both directions of a shared response and the actual lag of every knot."""
    shape = (len(data.receivers), len(data.sources))
    powers = np.asarray(m.power).reshape(shape)
    values = [v.reshape(*shape, -1) for v in (m.unit_pressure, m.derivative, m.log_derivative)]
    initial = m.initial_derivative.reshape(*shape, -1)
    used = np.isfinite(m.residuals).reshape(data.pressure.shape)
    horizon = data.time[used.any(axis=1)].max() - data.starts[0]
    for i, j in np.ndindex(shape):
        grid = m.grid_for(i, j)
        if m.pair_grids is not None:
            first_own = data.starts[np.flatnonzero(data.rates[:, i])[0]]
            first_other = data.starts[np.flatnonzero(data.rates[:, j])[0]]
            horizon = max(
                data.time[used[:, i]].max() - first_other, data.time[used[:, j]].max() - first_own
            )
        for k, u in enumerate(grid):
            step, d, z = (v[i, j, k] for v in values)
            yield (
                data.receivers[i],
                data.sources[j],
                u,
                step,
                d,
                z if powers[i, j] else None,
                powers[i, j],
                int(u > horizon),
                initial[i, j, k],
            )


def _contributions(m, data):
    """Each drawdown is signed. Their sum plus the predicted pressure equals p0."""
    lag = np.maximum(data.time[:, None] - data.starts, 0.0)
    unique, indices = np.unique(lag, return_inverse=True)
    indices = indices.reshape(lag.shape)
    jumps = np.diff(m.rates.reshape(data.rates.shape), axis=0, prepend=0.0)
    shape = (len(data.receivers), len(data.sources))
    powers = np.asarray(m.power).reshape(shape)
    z = m.log_derivative.reshape(*shape, -1)
    for i, j in np.ndindex(shape):
        drop = np.zeros(len(data.time))
        if powers[i, j]:
            step = averaged_step(unique, m.grid_for(i, j), z[i, j], m.duration, power=powers[i, j])
            drop = step[indices] @ jumps[:, j]
        for t, value in zip(data.time, drop):
            yield t, data.receivers[i], data.sources[j], value


def _pressure_rows(data, predicted, residual, pw):
    for k, t in enumerate(data.time):
        for i, name in enumerate(data.receivers):
            obs = data.pressure[k, i]
            used = np.isfinite(residual[k, i])
            yield (
                t,
                name,
                obs if np.isfinite(obs) else None,
                int(used),
                predicted[k, i],
                residual[k, i] if used else None,
                pw[k, i] if used else None,
            )


def _predict(m, data, out):
    t, s, q, duration = data.prediction
    if m.rates.ndim == 1:
        q = q[:, 0]
    pred = m.predict(t, s, q, duration=duration).reshape(len(t), -1)
    table(
        out / "prediction.csv",
        "time receiver predicted",
        ((u, name, pred[k, i]) for k, u in enumerate(t) for i, name in enumerate(data.receivers)),
    )


def run_fit(job, data, grid, out):
    if data.pressure is None:
        raise ValueError("fitting requires a pressure CSV")
    if job["method"] == "single":
        data = _single_history(data, job)
    m, pw = _solve(job, data, grid)
    fitted = m.rates.reshape(data.rates.shape)
    pred = m.predicted.reshape(data.pressure.shape)
    res = m.residuals.reshape(data.pressure.shape)
    if data.prediction is not None:
        _predict(m, data, out)
    table(
        out / "pressure.csv",
        "time receiver observed used predicted residual weight",
        _pressure_rows(data, pred, res, pw),
    )
    table(
        out / "rates.csv",
        "start source measured fitted adjustment",
        (
            (u, name, data.rates[k, j], fitted[k, j], fitted[k, j] - data.rates[k, j])
            for k, u in enumerate(data.starts)
            for j, name in enumerate(data.sources)
        ),
    )
    table(
        out / "response.csv",
        "receiver source lag unit_pressure derivative log_derivative power beyond_history initial_derivative",
        _response_rows(m, data),
    )
    table(out / "contributions.csv", "time receiver source drawdown", _contributions(m, data))
    table(out / "singular_values.csv", "index singular_value", enumerate(m.singular_values, 1))
    table(
        out / "penalties.csv",
        "term index weighted_residual squared_cost",
        (
            (key, i, v, v**2)
            for key, values in m.penalty_residuals.items()
            for i, v in enumerate(values, 1)
        ),
    )
    diagnostics = {
        "name": job["name"],
        "method": job["method"],
        "controls": job,
        "receivers": data.receivers,
        "sources": data.sources,
        "p0": np.atleast_1d(m.p0).tolist(),
        "smoothness": m.smoothness,
        "smoothing_path": [asdict(point) for point in m.smoothing_path],
        "duration": m.duration,
        "readings_used": np.isfinite(res).sum(axis=0).tolist(),
        "rmse_by_receiver": np.sqrt(np.nanmean(res**2, axis=0)).tolist(),
        "pressure_cost_by_receiver": np.nansum(pw * res**2, axis=0).tolist(),
        "pressure_rms": float(np.sqrt(np.nanmean(res**2))),
        "pressure_gap_squared": m.pressure_divisor
        if job.get("normalization") == "cumming"
        else None,
        "effective_constraint_weight": m.constraint_weight,
        "constraint_rows_slope_value": m.constraint_rows,
        "data_rank": int(m.data_rank),
        "parameter_count": m.parameter_count,
        "objective": m.objective,
        "terms": m.terms,
        "nfev": m.nfev,
        "optimality": m.optimality,
        "termination": m.termination,
        "warnings": list(m.warnings),
    }
    write_json(out / "diagnostics.json", diagnostics)
    return diagnostics
