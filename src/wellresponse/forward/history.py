"""Direct superposition of jumps, independent of the inverse solver."""

import numpy as np


def _array(x, name):
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real")
    a = np.asarray(x, float)
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be nonempty and finite")
    return a


def simulate(t, starts, rates, responses, *, p0=0.0):
    """Absolute pressure at observation times for signed piecewise-constant rates.

    Pass a single model and 1-D rates, or a rectangular [gauge][source]
    collection of models and 2-D rates. None is an absent connection. Each
    model implements a causal step(lag) for unit production. Rate levels
    begin at starts, with zero prehistory and an open-ended last period.
    """
    t = _array(t, "t")
    starts = _array(starts, "starts")
    q = _array(rates, "rates")
    datum = _array(p0, "p0")
    if t.ndim != 1 or starts.ndim != 1 or np.any(np.diff(starts) <= 0):
        raise ValueError("t and starts must be vectors, with strictly increasing starts")
    single = q.ndim == 1
    if single:
        q = q[:, None]
        responses = [[responses]]
    if q.ndim != 2 or len(q) != len(starts):
        raise ValueError("rates must have one row per start")
    links = np.asarray(responses, dtype=object)
    if links.ndim != 2 or links.shape[1] != q.shape[1] or not links.shape[0]:
        raise ValueError("responses must have shape (receivers, sources)")
    pressure = np.broadcast_to(
        np.broadcast_to(datum, (links.shape[0],)), (len(t), links.shape[0])
    ).copy()
    jumps = np.diff(q, axis=0, prepend=0.0)
    for i, j in np.ndindex(links.shape):
        model = links[i, j]
        if model is None:
            continue
        if not callable(getattr(model, "step", None)):
            raise TypeError("each connection must provide step(lag) or be None")
        ix = np.flatnonzero(jumps[:, j] != 0)
        if not ix.size:
            continue
        # Group identical lags within bounded blocks before expensive transforms.
        for part in np.array_split(ix, max(1, int(np.ceil(len(t) * len(ix) / 200000)))):
            lag = np.maximum(t[:, None] - starts[part], 0.0)
            u, inv = np.unique(lag, return_inverse=True)
            v = np.zeros_like(u)
            v[u > 0] = model.step(u[u > 0])
            if not np.isfinite(v).all():
                raise FloatingPointError("nonfinite forward response")
            pressure[:, i] -= v[inv.reshape(lag.shape)] @ jumps[part, j]
    return pressure[:, 0] if single else pressure
