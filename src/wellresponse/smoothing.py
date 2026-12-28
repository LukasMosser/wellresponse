"""Choose one roughness weight by local generalized cross-validation (GCV)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SmoothingTrial:
    """A candidate fit. Failed or saturated candidates have no GCV score."""

    smoothness: float
    pressure_cost: float | None = None
    effective_df: float | None = None
    score: float | None = None
    error: str | None = None


def _effective_df(augmented, n_pressure):
    """Trace of the pressure-to-pressure block of the linearized hat matrix.

    Columns describe *all* locally free parameters. The first rows describe
    the weighted measurements, the rest describe priors and roughness.
    Projecting with the thin SVD avoids squaring the condition number and
    never forms the square observation-by-observation influence matrix.
    """
    u, s, _ = np.linalg.svd(augmented, full_matrices=False)
    if not s.size:
        return 0.0
    rank = np.count_nonzero(s > s[0] * max(augmented.shape) * np.finfo(float).eps)
    return float(np.sum(u[:n_pressure, :rank] ** 2))


def _scale(pressure, weight, operator):
    """Weighted within-gauge variation divided by squared penalty norm.

    weight is the residual multiplier (square root of precision). Center
    each gauge separately so arbitrary gauge datums do not set the search.
    """
    variation = 0.0
    for y, w in zip(pressure.T, weight.T):
        good = np.isfinite(y)
        y, w = y[good], w[good]
        centered = y - y[0]
        centered -= np.average(centered, weights=w**2)
        variation += np.sum((w * centered) ** 2)
    scale = float(variation / np.sum(operator**2))
    if not np.isfinite(scale) or scale * 1e-8 <= 0:
        raise ValueError("automatic smoothing needs finite, varying pressure within a gauge")
    return scale


def choose_smoothing(pressure, weight, operator, evaluate):
    """Search by decades, then check half-steps on either side of the winner.

    evaluate(lambda) returns the pressure SSE and the augmented Jacobian
    at that fit. Every trial uses all observed pressures and the same seed.
    """
    n = int(np.isfinite(pressure).sum())
    scale = _scale(pressure, weight, operator)
    path = []

    def trial(value):
        value = float(value)
        try:
            cost, jac = evaluate(value)
            df = _effective_df(jac, n)
            if n - df < 1.0:
                return SmoothingTrial(
                    value, cost, df, error="less than one residual degree of freedom"
                )
            score = (cost / n) / (1 - df / n) ** 2
            if not np.isfinite(score):
                raise FloatingPointError("nonfinite GCV score")
            return SmoothingTrial(value, cost, df, score)
        except (RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return SmoothingTrial(value, error=str(exc))

    def winner():
        valid = [row for row in path if row.score is not None]
        if len(valid) < 2:
            raise RuntimeError(
                "automatic smoothing needs at least two successful, unsaturated fits"
            )
        # Prefer the smoother estimate on an exact tie.
        return min(valid, key=lambda row: (row.score, -row.smoothness))

    coarse = scale * np.logspace(-8, 0, 9)
    path.extend(trial(value) for value in coarse)
    best = winner().smoothness
    for factor in (1 / np.sqrt(10), np.sqrt(10)):
        if coarse[0] < best * factor < coarse[-1]:
            path.append(trial(best * factor))
    path.sort(key=lambda row: row.smoothness)
    return winner().smoothness, tuple(path)
