"""Independent assembly for the six unequal-length grids in Fig. 3.37.

Restricted to this fixed-rate, fixed-datum experiment. The production solver
has a rectangular knot array. Here each pair instead owns a slice of a single
vector. Reuse the package's analytical pressure integral and its Jacobian.
"""

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.sparse import csr_matrix

from wellresponse.constraints import _interpolation
from wellresponse.response import _response

PAIRS = ("11", "12", "13", "22", "23", "33")
SELF = ("11", "22", "33")
CROSS = ("12", "13", "23")
LATE = 17000.0
PLOT_FACTOR = np.exp(2)


def grids(t, p, starts, rates, *, factor=PLOT_FACTOR):
    """Reapply each history spacing until the requested endpoint."""
    start = [starts[np.flatnonzero(q)[0]] for q in rates.T]
    end = [t[np.isfinite(gauge)].max() for gauge in p.T]
    last = (max(end) - min(start)) * factor
    out = {}
    for pair in PAIRS:
        i, j = [int(v) - 1 for v in pair]
        horizon = max(end[i] - start[j], end[j] - start[i])
        first = 0.001 if i == j else 1.0
        history = np.geomspace(first, horizon, 30)
        width = np.log(horizon / first) / 29
        tail = horizon * np.exp(np.arange(width, np.log(last / horizon), width))
        out[pair] = np.r_[history, LATE, tail[tail > LATE], last]
    return out


class Continued:
    """Unit late slopes, convergence to 11 and crossings on the union grid."""

    def __init__(
        self,
        data,
        ordered,
        delay=5,
        a=1.5e-5,
        b=1.2e-5,
        factor=PLOT_FACTOR,
        distinct_crossings=False,
        amplitude=0.5,
        energy=False,
    ):
        t, p, starts, rates = data
        self.grid = grids(*data, factor=factor)
        self.cols = {}
        self.n = 0
        for pair, g in self.grid.items():
            self.cols[pair] = slice(self.n, self.n + len(g))
            self.n += len(g)
        eye = np.eye(self.n)
        basis = {pair: eye[cols] for pair, cols in self.cols.items()}
        repeat = 2 if ordered else 1
        self.blocks = {}
        slopes, values, crossing = [], [], []
        for pair, g in self.grid.items():
            op = np.diff(basis[pair], axis=0) / np.diff(np.log(g))[:, None]
            d = np.diff(op, axis=0, prepend=0.0)
            target = np.zeros(len(op))
            target[0] = 1 if pair in SELF else 20
            self.blocks["k" + pair] = (d, target, np.sqrt(a if pair in SELF else b))
            copies = 1 if pair in SELF else repeat
            slopes.extend([op[g[:-1] >= LATE]] * copies)
            if pair != "11":
                values.extend([basis[pair][-1] - basis["11"][-1]] * copies)
            if pair in CROSS:
                for well in pair:
                    main = self.grid[2 * well]
                    lags = np.union1d(g, main[main >= g[0]])
                    rows = _interpolation(g, lags) @ basis[pair]
                    rows -= _interpolation(main, lags) @ basis[2 * well]
                    crossing.extend([rows] * (1 if distinct_crossings else copies))

        slopes, values, crossing = map(np.vstack, (slopes, values, crossing))
        # A signed equality has the cost of its two opposing zero-width hinges.
        ns, nv = 2 * len(slopes), 2 * len(values) + len(crossing)
        self.gamma = 0.001 * (ns + nv) / (ns * 0.01**2 + nv * 0.1**2)
        for key, m in (("crossing", crossing), ("late_slope", slopes), ("endpoint", values)):
            self.blocks[key] = (m, float(key == "late_slope"), np.sqrt(self.gamma))

        # Maps from step values on the unique lags to each gauge/source
        # contribution. Well indices in the drawing start at 1.
        lag = np.maximum(t[:, None] - starts, 0)
        self.lag, inv = np.unique(lag, return_inverse=True)
        self.mappings = []
        self.observed = {}
        levels = {}
        for i, gauge in enumerate(p.T, 1):
            good = np.isfinite(gauge)
            self.observed[i] = gauge[good] - 5000
            for j, q in enumerate(rates.T, 1):
                jumps = np.diff(q, prepend=0.0)
                rr, cc = np.nonzero(np.broadcast_to(jumps, (good.sum(), len(q))))
                m = csr_matrix(
                    (jumps[cc], (rr, inv.reshape(lag.shape)[good][rr, cc])),
                    shape=(good.sum(), len(self.lag)),
                )
                self.mappings.append((i, "".join(sorted(f"{i}{j}")), m))
                if i == j:
                    template = m @ np.log(np.maximum(self.lag / 0.001, 1))
                    levels[str(i)] = -(template @ self.observed[i]) / (template @ template)

        self.initial = np.empty(self.n)
        for pair, g in self.grid.items():
            i, j = pair
            value = (
                np.log(levels[i])
                if i == j
                else np.log(amplitude * np.sqrt(levels[i] * levels[j])) - delay / g
            )
            self.initial[self.cols[pair]] = value
        if energy:
            self.weights = {i: np.sqrt(500 / (v @ v)) for i, v in self.observed.items()}
        else:
            gap = np.concatenate(list(self.pressure(self.initial, False).values())) - 1
            self.weights = dict.fromkeys(self.observed, np.sqrt(1000 / (gap @ gap)))

    def pressure(self, z, jac):
        steps = {
            pair: _response(self.lag, g, z[self.cols[pair]], 0, 1 if pair in SELF else 20, jac)
            for pair, g in self.grid.items()
        }
        result = {
            i: np.zeros((len(v), self.n)) if jac else v.copy() for i, v in self.observed.items()
        }
        for i, pair, m in self.mappings:
            if jac:
                result[i][:, self.cols[pair]] += m @ steps[pair]
            else:
                result[i] += m @ steps[pair]
        return result

    def pieces(self, z, jac=False):
        parts = {f"p{i}": self.weights[i] * error for i, error in self.pressure(z, jac).items()}
        for name, (matrix, target, scale) in self.blocks.items():
            residual = matrix @ z - target
            if name == "crossing":
                val = matrix * (residual > 0)[:, None] if jac else np.maximum(residual, 0)
            else:
                val = matrix if jac else residual
            parts[name] = scale * val
        return parts

    def evaluate(self, z, jac=False):
        return np.concatenate(list(self.pieces(z, jac).values()))


def replay_continued(data, name, options):
    fit = Continued(data, **options)
    history = []

    def jac(z):
        history.append(z.copy())
        return fit.evaluate(z, True)

    sol = least_squares(
        fit.evaluate,
        fit.initial,
        jac=jac,
        bounds=(-160, 70),
        ftol=1e-8,
        xtol=1e-12,
        gtol=1e-10,
        max_nfev=1000,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    for k, z in enumerate(history):
        parts = fit.pieces(z)
        costs = {key: v @ v for key, v in parts.items()}
        counts = {
            "n_" + key: np.count_nonzero(abs(parts[key]) > 1e-10 * np.sqrt(fit.gamma))
            for key in ("crossing", "late_slope", "endpoint")
        }
        main = sum(costs["k" + p] for p in SELF)
        cross = sum(costs["k" + p] for p in CROSS)

        def level(t, curve=z[fit.cols["13"]]):
            return 1000 * _response(t, fit.grid["13"], curve, 0, 20) - 1

        yield dict(
            case=name,
            update=k,
            objective=sum(costs.values()),
            pressure=sum(costs[f"p{i}"] for i in (1, 2, 3)),
            curvature=main + cross,
            constraint=sum(costs[key] for key in ("crossing", "late_slope", "endpoint")),
            main=main,
            interference=cross,
            **costs,
            slopes=0,
            n_slopes=0,
            **counts,
            gamma=fit.gamma,
            hour_1psi=brentq(level, 0, 13200) if level(13200) >= 0 else None,
        )
