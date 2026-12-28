"""Explicit pressure scaling for reproducing a weighted least-squares fit."""

import numpy as np


def pressure_weights(pressure, p0=None, *, normalization="none", weight=1.0):
    """Return coefficients multiplying squared pressure errors, excluding gaps.

    For a matrix of observations (time, gauge), normalize each column by
    its own sum of squares, except for pooled_drawdown. The denominator
    is fixed throughout a fit, including when p0 has an adjustable prior.
    Single-well vectors are also accepted. Weight may be a scalar, one
    coefficient per gauge or an array matching the observations.
    """
    if any(np.iscomplexobj(x) for x in (pressure, p0, weight)):
        raise ValueError("pressure, datum and weight must be real")
    p = np.asarray(pressure, float)
    if p.ndim not in (1, 2) or not p.size or np.isinf(p).any():
        raise ValueError("expected pressure samples with NaN only for gaps")
    w = np.broadcast_to(np.asarray(weight, float), p.shape)
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("pressure weights must be finite and positive")
    if normalization == "none":
        return w.copy()
    if not np.isfinite(p).any(axis=0).all():
        raise ValueError("normalization needs observations at every gauge")

    if normalization in ("drawdown", "pooled_drawdown"):
        datum = np.broadcast_to(np.asarray(p0, float).squeeze(), p.shape[1:])
        if not np.isfinite(datum).all():
            raise ValueError("drawdown normalization requires a finite reference p0")
        signal = datum - p
    elif normalization == "centered":
        signal = p - np.nanmean(p, axis=0)
    elif normalization == "pressure":
        signal = p
    else:
        raise ValueError(f"unknown pressure normalization {normalization!r}")

    axis = None if normalization == "pooled_drawdown" else 0
    energy = np.nansum(signal**2, axis=axis)
    if np.any(energy <= 0) or not np.isfinite(energy).all():
        raise ValueError("pressure normalization needs a finite, nonzero sum of squares")
    return w / energy


def buildup_pressures(t, pressure, starts, rates):
    """Use pressure after own shut-ins. A switch sample ends the previous period."""
    if pressure.shape[1] != rates.shape[1]:
        raise ValueError("buildups require one receiver per source in source order")
    period = np.searchsorted(starts, t, side="left") - 1
    flowing = rates != 0
    after_flow = np.logical_or.accumulate(flowing, axis=0)
    keep = (period[:, None] >= 0) & after_flow[period] & ~flowing[period]
    return np.where(keep, pressure, np.nan)
