"""Causal unit-rate response with piecewise-linear log derivative in log time.

Times are physical lags in one consistent unit. On the grid, z is the
natural logarithm of dP/d(ln t), where P is positive unit-rate drawdown.
"""

import numpy as np


def _real(values, name):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _log_span(lo, hi):
    # log1p preserves closely spaced knots even when log(hi) rounds to
    # log(lo). A difference of logarithms handles very wide time ranges.
    with np.errstate(over="ignore"):
        relative = (hi - lo) / lo
    if np.isinf(relative).any():
        return np.where(np.isinf(relative), np.log(hi) - np.log(lo), np.log1p(relative))
    return np.log1p(relative)


def _nodes(grid):
    g = _real(grid, "grid")
    if g.ndim != 1 or g.size < 2 or g[0] <= 0 or np.any(g[1:] <= g[:-1]):
        raise ValueError("grid must be a strictly increasing vector of at least two positive times")
    return g, _log_span(g[:-1], g[1:])


def _cell(a, b, width, fraction, jacobian):
    """Integrate through 'fraction' of a log-time cell of the given width.

    Normalize exp(z) by its maximum on the *clipped* segment. In a coordinate
    s running from the larger endpoint to the smaller, the weight is exp(-x*s).
    This also handles large positive b-a without evaluating exp(b-a).
    """
    delta = (b - a) * fraction
    x = np.abs(delta)
    mass = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
    peak = np.maximum(a, np.where(fraction == 1, b, a + delta))
    integral = np.exp(peak) * (width * fraction * mass)
    if not jacobian:
        return integral

    # Mean s = 1/x - 1/expm1(x), with its series at zero. The affine
    # basis functions of the original cell must be evaluated *after*
    # mapping s back into that cell, including the clipped fraction.
    small = x < 0.05
    v = np.where(small, x, 0.0)
    w = np.where(small, 1.0, x)
    series = 0.5 - v * (1 / 12 - v**2 * (1 / 720 - v**2 / 30240))
    mean = np.where(small, series, 1 / w - np.exp(-w) / (-np.expm1(-w)))
    # Keep both weights accurate when the derivative rises very steeply.
    left = np.where(delta > 0, (1 - fraction) + fraction * mean, 1 - fraction * mean)
    right = fraction * np.where(delta > 0, 1 - mean, mean)
    return integral * left, integral * right


def _evaluate(lag, grid, z, jacobian):
    g, h = _nodes(grid)
    z = _real(z, "z")
    if z.shape != g.shape:
        raise ValueError("z must have one value per grid node")
    lag = _real(lag, "lag")
    t = lag.reshape(-1)
    # A grid covering the record may differ from a computed lag by a few ulps.
    if t.size and t.max() > g[-1] and t.max() - g[-1] > (8 * np.finfo(float).eps) * g[-1]:
        raise ValueError("grid must cover the largest positive lag")
    u = np.clip(t, g[0], g[-1])
    j = np.searchsorted(g, u, side="right").clip(1, g.size - 1) - 1
    f = (_log_span(g[j], u) / h[j]).clip(0, 1)

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        first = np.exp(z[0])
        early = t < g[0]
        storage = first * (np.maximum(t[early], 0.0) / g[0])
        full = _cell(z[:-1], z[1:], h, 1.0, jacobian)
        part = _cell(z[j], z[j + 1], h[j], f, jacobian)

        if not jacobian:
            base = np.cumsum(np.r_[first, full])
            result = base[j] + part
            result[early] = storage
            return result.reshape(lag.shape)

        # At knot j, all lower nodes have both contributions. Node j
        # has only the right endpoint contribution from cell j-1.
        left, right = full
        incoming = np.r_[first, right]
        complete = incoming.copy()
        complete[:-1] += left
        result = np.where(np.arange(g.size) < j[:, None], complete, 0.0)
        rows = np.arange(t.size)
        result[rows, j] = incoming[j] + part[0]
        result[rows, j + 1] = part[1]
        result[early, 0] = storage
        return result.reshape(lag.shape + (g.size,))


def step(lag, grid, z):
    """Return P(lag) as an array with the shape of lag, including 0-D scalars.

    P is zero at nonpositive lags and equals exp(z[0])*lag/grid[0] up
    through the first node (pure storage). No late extrapolation is used.
    """
    return _evaluate(lag, grid, z, False)


def step_jacobian(lag, grid, z):
    """Analytic dP/dz with shape np.shape(lag) + (len(grid),).

    Each sensitivity integrates the corresponding piecewise-linear basis
    function times exp(z). The first node also determines early storage.
    """
    return _evaluate(lag, grid, z, True)


def _short_rectangles(lo, duration, grid, z):
    """Integrate faint late contributions directly to avoid cancellation.

    Measure offsets from the smaller lag, preserving even intervals for
    which subtracting the two rounded lags would give zero.
    """
    g, h = _nodes(grid)
    z = np.asarray(z, dtype=float)
    start = np.clip(g[0] - lo, 0.0, duration)
    total = np.exp(z[0]) * (start / g[0])
    for j, width in enumerate(h):
        end = np.clip(g[j + 1] - lo, 0.0, duration) if j + 1 < len(h) else duration
        active = end > start
        if np.any(active):
            a = lo[active] + start[active]
            span = np.log1p((end[active] - start[active]) / a)
            left = (_log_span(g[j], a) / width).clip(0, 1)
            right = np.minimum(left + span / width, 1.0)
            dz = z[j + 1] - z[j]
            total[active] += _cell(z[j] + dz * left, z[j] + dz * right, span, 1.0, False)
        start = end
    return total


def design(t, starts, grid, z):
    """Map piecewise-constant rate *levels* to drawdown at observation times.

    Column i is a unit rectangle from starts[i] to starts[i+1], with the
    last level held indefinitely. Rates before starts[0] are zero. Thus
    p = p_initial - design(...) @ rates for production-positive signed rates.
    """
    t = _real(t, "t")
    starts = _real(starts, "starts")
    if t.ndim != 1:
        raise ValueError("t must be a vector of observation times")
    if starts.ndim != 1 or not starts.size or np.any(starts[1:] <= starts[:-1]):
        raise ValueError("starts must be a nonempty strictly increasing vector")
    lags = t[:, None] - starts
    values = step(lags, grid, z)
    rectangles = values[:, :-1] - values[:, 1:]
    # A small rate pulse may be unresolvable by subtracting two large
    # cumulative drawdowns. Only reintegrate pairs at risk of cancellation.
    i, j = np.nonzero((values[:, 1:] > 0) & (rectangles < 1e-6 * values[:, 1:]))
    if i.size:
        rectangles[i, j] = _short_rectangles(lags[i, j + 1], starts[j + 1] - starts[j], grid, z)
    values[:, :-1] = rectangles
    return values


def penalty(grid, kind="curvature"):
    """Return the matrix D and target k for the residual D @ z - k.

    'curvature' uses unnormalized slope changes (Onur et al. 2008),
    starting from a unit storage slope. 'slope' uses first slopes with
    unit Frobenius norm and zero target (von Schroeter et al. 2001).
    """
    g, h = _nodes(grid)
    slopes = np.diff(np.eye(g.size), axis=0) / h[:, None]
    target = np.zeros(g.size - 1)
    if kind == "slope":
        return slopes / np.linalg.norm(slopes), target
    if kind == "curvature":
        target[0] = 1.0
        return np.vstack((slopes[:1], np.diff(slopes, axis=0))), target
    raise ValueError("kind must be 'curvature' or 'slope'")
