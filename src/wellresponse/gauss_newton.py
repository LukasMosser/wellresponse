"""Diagnostic Gauss–Newton updates for a vector of weighted residuals.

Use the default package solver for the usual bounded deconvolution fits.
Here the full search direction, accepted fraction and damping are observable.
The strategies are experiments, not a claim about unpublished software.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Update:
    """One accepted vector. Iteration zero records the initial objective."""

    x: np.ndarray
    objective: float
    alpha: float
    damping: float
    trials: int
    gain: float
    step_norm: float


def damping_rows(jacobian, metric, n_pressure):
    """Return L for the extra term mu * ||L d||² in the *step* problem.

    For 'structured', diagonalize the pressure part of J.T @ J and retain
    the full linearized curvature and constraint blocks. Their right hand
    sides in the extra rows are zero. The nonlinear objective is unchanged.
    """
    n = jacobian.shape[1]
    if metric == "identity":
        return np.eye(n)
    if metric == "diagonal":
        return np.diag(np.linalg.norm(jacobian, axis=0))
    if metric != "structured":
        raise ValueError("metric must be identity, diagonal or structured")
    if type(n_pressure) is not int or not 0 < n_pressure < len(jacobian):
        raise ValueError("structured damping needs the leading pressure row count")
    column_norms = np.linalg.norm(jacobian[:n_pressure], axis=0)
    return np.vstack([np.diag(column_norms), jacobian[n_pressure:]])


def direction(jacobian, residual, damping=0.0, rows=None):
    """Solve an augmented least-squares problem without forming normal equations."""
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("damping must be nonnegative and finite")
    if damping:
        if rows is None:
            rows = np.eye(jacobian.shape[1])
        jacobian = np.vstack([jacobian, np.sqrt(damping) * rows])
        residual = np.r_[residual, np.zeros(len(rows))]
    # Rank-revealing QR also handles weakly determined response knots.
    return lstsq(jacobian, -residual, lapack_driver="gelsy")[0]


def iterate(
    fun,
    jac,
    initial,
    *,
    method="halve",
    metric="identity",
    n_pressure=None,
    damping=1.0,
    decrease=3.0,
    increase=10.0,
    frozen=False,
    max_steps=50,
):
    """Yield the start and each accepted descent step, without box constraints.

    'halve' starts each line search at 1. 'reuse' tries twice the last
    accepted fraction (capped at 1). 'line' minimizes along the direction
    on [0,1]. 'lm' changes damping and resolves on every failed trial.
    In LM mode a successful step divides damping by decrease, failure
    multiplies it by increase. frozen=True retains the initial L.
    A custom metric(jacobian) can return the damping rows L directly.

    Stop at max_steps or when no trial yields a strict reduction. The
    caller can stop earlier to implement a particular convergence test.
    A FloatingPointError from fun on a trial is treated as a rejection.
    """
    if method not in ("halve", "reuse", "line", "lm"):
        raise ValueError("unknown Gauss–Newton method")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if method == "lm" and not (
        np.isfinite([damping, decrease, increase]).all()
        and damping > 0
        and decrease >= 1
        and increase > 1
    ):
        raise ValueError("invalid LM damping or adjustment factors")
    x = np.array(initial, dtype=float, copy=True)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("expected a finite initial vector")
    r = np.asarray(fun(x), float)
    if r.ndim != 1 or not np.isfinite(r @ r):
        raise ValueError("expected a finite residual vector")
    loss = float(r @ r)
    yield Update(x.copy(), loss, 0.0, 0.0, 0, 0.0, 0.0)
    mu = damping if method == "lm" else 0.0
    alpha = 1.0
    rows = None
    for _ in range(max_steps):
        if loss == 0:
            return
        j = np.asarray(jac(x), float)
        if j.shape != (len(r), len(x)) or not np.isfinite(j).all():
            raise ValueError("expected a finite Jacobian with one row per residual")
        if method == "lm" and (rows is None or not frozen):
            rows = (
                np.asarray(metric(j), float)
                if callable(metric)
                else damping_rows(j, metric, n_pressure)
            )
            if rows.ndim != 2 or rows.shape[1] != len(x) or not np.isfinite(rows).all():
                raise ValueError("expected finite damping rows with one column per parameter")

        trials = 0
        best = None

        def trial(fraction, step, point=x, current=loss, shape=r.shape):
            nonlocal trials, best
            trials += 1
            try:
                with np.errstate(over="raise", invalid="raise"):
                    candidate = point + fraction * step
                    values = np.asarray(fun(candidate), float)
                    if values.shape != shape:
                        raise ValueError("trial residual shape must remain fixed")
                    value = float(values @ values)
            except FloatingPointError:
                return np.inf
            if value < current and (best is None or value < best[0]):
                best = (value, candidate, values, fraction, step)
            return value if np.isfinite(value) else np.inf

        if method == "lm":
            for _attempt in range(20):
                step = direction(j, r, mu, rows)
                trial(1.0, step)
                if best is not None:
                    break
                mu *= increase
        else:
            step = direction(j, r)
            if method == "line":
                trial(1.0, step)
                minimize_scalar(
                    trial, args=(step,), method="bounded", bounds=(0, 1), options={"xatol": 1e-6}
                )
            else:
                while alpha >= 1 / 1024:
                    trial(alpha, step)
                    if best is not None:
                        break
                    alpha /= 2
        if best is None:
            return
        value, candidate, values, fraction, step = best
        delta = fraction * step
        predicted = r + j @ delta
        reduction = loss - predicted @ predicted
        gain = (loss - value) / reduction if reduction > 0 else np.nan
        x, r, loss = candidate, values, value
        yield Update(
            x.copy(), loss, fraction, mu, trials, float(gain), float(np.linalg.norm(delta))
        )
        if method == "lm":
            mu = max(mu / decrease, np.finfo(float).eps)
        alpha = min(2 * fraction, 1.0) if method == "reuse" else 1.0
