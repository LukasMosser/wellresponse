"""Weighted variable projection for piecewise-constant source histories."""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from .constraints import MultiwellConstraints, ShapePenalty, _pair_lags
from .kernel import penalty as make_penalty
from .response import _response, averaged_step
from .smoothing import SmoothingTrial, choose_smoothing


def _vec(x, name):
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real")
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return x


def _history(t, starts, rates, duration):
    t = _vec(t, "t")
    starts = _vec(starts, "starts")
    if np.any(np.diff(starts) <= 0):
        raise ValueError("starts must be strictly increasing")
    if np.iscomplexobj(rates):
        raise ValueError("rates must be real")
    q = np.asarray(rates, float)
    if q.ndim != 2 or len(q) != len(starts) or not q.shape[1] or not np.isfinite(q).all():
        raise ValueError("rates must be finite, with shape (periods, sources)")
    if not np.isscalar(duration) or not np.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    return t, starts, q


def _broadcast(x, shape, name):
    try:
        if np.iscomplexobj(x):
            raise ValueError
        return np.broadcast_to(np.asarray(x, float), shape).copy()
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be real and broadcastable to {shape}") from exc


def _links(nr, ns, receiver_sources, connected, reciprocal, interference_power):
    if receiver_sources is None:
        receiver_sources = np.arange(nr)
    own = np.asarray(receiver_sources)
    if own.shape != (nr,) or own.dtype.kind not in "iu" or np.any(own < -1) or np.any(own >= ns):
        raise ValueError("receiver_sources must list one source index or -1 per gauge")
    if reciprocal and len(set(own[own >= 0])) != sum(own >= 0):
        raise ValueError("reciprocity requires unique source indices for producing gauges")
    if connected is None:
        connected = np.ones((nr, ns), bool)
    mask = np.asarray(connected)
    if mask.dtype.kind != "b" or mask.shape != (nr, ns) or not np.all(mask.any(axis=1)):
        raise ValueError(
            "connected must be a boolean (gauges, sources) mask with each gauge active"
        )
    if not np.isfinite(interference_power) or interference_power <= 0:
        raise ValueError("interference_power must be finite and positive")
    ids = np.full((nr, ns), -1, int)
    powers = []
    for r, source in np.ndindex(nr, ns):
        if reciprocal and own[r] >= 0:
            reverse = np.flatnonzero(own == source)
            if reverse.size:
                j = reverse[0]
                if mask[r, source] != mask[j, own[r]]:
                    raise ValueError("connected mask conflicts with reciprocity")
                if j < r:
                    ids[r, source] = ids[j, own[r]]
                    continue
        if mask[r, source]:
            ids[r, source] = len(powers)
            powers.append(1.0 if own[r] == source else interference_power)
    return ids, np.array(powers)


@dataclass
class FitResult:
    """Fitted response and diagnostics. Residuals are observations minus predictions.

    For constrained fits, grid holds the self lags. Use grid_for(i,j) to
    get the matching grid for any self or interference response.
    The single-well API returns vectors. Multiwell time series have columns
    for sources (rates) or receivers (pressures). Response arrays have shape
    (receivers, sources, nodes). A masked connection has zero response and
    log derivative -infinity. The data rank excludes smoothing and rate priors.
    penalty_residuals contains each weighted smoothing or shape residual.
    Its blockwise sums of squares are the corresponding entries in terms.
    smoothness is the numerical weight used. smoothing_path contains the
    candidate GCV scores when automatic smoothing was requested.
    """

    grid: np.ndarray
    log_derivative: np.ndarray
    derivative: np.ndarray
    unit_pressure: np.ndarray
    starts: np.ndarray
    rates: np.ndarray
    p0: float | np.ndarray
    predicted: np.ndarray
    residuals: np.ndarray
    duration: float
    power: float | np.ndarray
    objective: float
    terms: dict[str, float]
    nfev: int
    optimality: float
    termination: str
    data_rank: int
    parameter_count: int
    singular_values: np.ndarray
    warnings: tuple[str, ...]
    interference_grid: np.ndarray | None = None
    penalty_residuals: dict[str, np.ndarray] = field(default_factory=dict)
    pair_grids: np.ndarray | None = None
    initial_derivative: np.ndarray | None = None
    pressure_divisor: float = 1.0
    constraint_weight: float | None = None
    constraint_rows: tuple[int, int] | None = None
    smoothness: float = 1.0
    smoothing_path: tuple[SmoothingTrial, ...] = ()

    def grid_for(self, i=0, j=0):
        """Node lags for receiver i and source j, both zero based."""
        shape = (1, 1) if self.rates.ndim == 1 else self.log_derivative.shape[:2]
        if not (0 <= i < shape[0] and 0 <= j < shape[1]):
            raise IndexError("receiver or source index is outside this fit")
        if self.pair_grids is not None:
            return self.pair_grids[i, j]
        if self.interference_grid is not None and i != j:
            return self.interference_grid
        return self.grid

    def derivative_at(self, lag, i=0, j=0):
        """Evaluate dP/dln(t) with the same interpolation and startup as predict."""
        if np.iscomplexobj(lag):
            raise ValueError("lags must be real")
        t = np.asarray(lag, dtype=float)
        g = self.grid_for(i, j)
        if not np.isfinite(t).all() or np.any(t - g[-1] > 8 * np.finfo(float).eps * g[-1]):
            raise ValueError("lags must be finite and covered by the response grid")
        if self.rates.ndim == 1:
            z, power = self.log_derivative, self.power
        else:
            z, power = self.log_derivative[i, j], self.power[i, j]
        if power == 0:
            return np.zeros_like(t)
        u = np.clip(t, g[0], g[-1])
        log_d = np.interp(np.log(u), np.log(g), z)
        return np.exp(log_d) * (np.clip(t, 0, g[0]) / g[0]) ** power

    def predict(self, t, starts=None, rates=None, *, duration=None):
        """Predict absolute pressure. Optional schedules replace the entire history.

        Include prehistory when extending the record. Grid coverage is checked
        against the first supplied start. Windows end at t and use the fitted
        duration by default.
        """
        single = self.rates.ndim == 1
        if (starts is None) != (rates is None):
            raise ValueError("provide both starts and rates, or neither")
        if starts is None:
            starts, rates = self.starts, self.rates
        if duration is None:
            duration = self.duration
        if single:
            rates = _vec(rates, "rates")[:, None]
        t, starts, q = _history(t, starts, rates, duration)
        z = self.log_derivative
        if single:
            z = z[None, None, :]
        if q.shape[1] != z.shape[1]:
            raise ValueError("number of sources must match the fit")
        lag, inv = np.unique(np.maximum(t[:, None] - starts, 0.0), return_inverse=True)
        inv = inv.reshape(len(t), len(starts))
        jumps = np.diff(q, axis=0, prepend=0.0)
        pred = np.broadcast_to(self.p0, (len(t), z.shape[0])).copy()
        for i, j in np.ndindex(z.shape[:2]):
            if np.isneginf(z[i, j, 0]):
                continue
            power = self.power if single else self.power[i, j]
            response = averaged_step(lag, self.grid_for(i, j), z[i, j], duration, power=power)
            pred[:, i] -= response[inv] @ jumps[:, j]
        return pred[:, 0] if single else pred


class _Profile:
    """Profile the linear unknowns and differentiate the residual via a thin QR."""

    def __init__(
        self,
        t,
        p,
        starts,
        q,
        grid,
        p0,
        rw,
        pw,
        penalty,
        smoothness,
        ids,
        powers,
        duration,
        *,
        constraints=None,
        p0_weight=None,
    ):
        self.q, self.p = q, p
        self.ids, self.powers = ids, powers
        self.duration = duration
        self.k = len(grid)
        self.n = len(powers) * self.k
        self.links = list(zip(*np.nonzero(ids >= 0)))
        self.weight = np.sqrt(pw)
        self.good = np.isfinite(p)
        self.weight[~self.good] = 0.0
        self.nobs = self.good.sum()
        # Solve for changes from the reported datum. Unknown datums use
        # zero as the reference and have no prior row.
        self.pbase = np.nan_to_num(p0, nan=0.0)
        self.missing_datum = np.isnan(p0)
        if p0_weight is None:
            p0_weight = np.full(len(p0), np.inf)
        self.gauge_free = np.isnan(p0) | np.isfinite(p0_weight)
        self.datum_prior = np.isfinite(p0_weight[self.gauge_free])
        self.datum_scale = np.sqrt(p0_weight[np.isfinite(p0_weight)])
        self.rate_free = np.isfinite(rw) & (q != 0)
        self.free_indices = np.nonzero(self.rate_free.T)
        self.nq = len(self.free_indices[0])
        self.np0 = self.gauge_free.sum()
        self.nl = self.np0 + self.nq
        self.prior = np.sqrt(rw.T[self.free_indices])
        self.linear_rows = self.nobs + self.nq + len(self.datum_scale)
        self.shape = None
        if constraints is not None:
            horizons = None
            if constraints.history_nodes is not None:
                horizons = _pair_lags(t, p, starts, q, ids)
            self.shape = ShapePenalty(grid, ids, powers, smoothness, constraints, horizons)
            self.grids = self.shape.grids
        else:
            self.grids = np.broadcast_to(grid, (len(powers), self.k))
            D, target = make_penalty(grid, penalty)
            targets = np.tile(target, (len(powers), 1))
            if penalty == "curvature":
                targets[:, 0] = powers
            self.D = block_diag(*([D * np.sqrt(smoothness)] * len(powers)))
            self.target = targets.ravel() * np.sqrt(smoothness)

        # Use distinct lags and sparse sums of rate jumps. Daily histories
        # then require only O(days) kernel evaluations for each response.
        lag = np.maximum(t[:, None] - starts, 0.0)
        self.lag, inv = np.unique(lag, return_inverse=True)
        inv = inv.reshape(lag.shape)
        self.mapping = []
        self.rate_columns = []
        offset = self.np0
        for j, levels in enumerate(q.T):
            jump = np.diff(levels, prepend=0.0)
            nz = np.flatnonzero(jump)
            M = csr_matrix(
                (np.tile(jump[nz], len(t)), inv[:, nz].ravel(), np.arange(len(t) + 1) * len(nz)),
                shape=(len(t), len(self.lag)),
            )
            M.sum_duplicates()
            self.mapping.append(M)
            ix = np.flatnonzero(self.rate_free[:, j])
            # Additional terminal column is a zero response at the open end.
            stop = np.column_stack([inv, np.full(len(t), len(self.lag), dtype=int)])
            self.rate_columns.append((slice(offset, offset + len(ix)), inv[:, ix], stop[:, ix + 1]))
            offset += len(ix)

    def regularization(self, z, jacobian=False):
        if self.shape is not None:
            return self.shape.evaluate(z, jacobian)
        return {"regularization": self.D if jacobian else self.D @ z - self.target}

    def terms(self, penalties, residual):
        """Weighted sums of squares for each term of the objective."""
        blocks = {
            "pressure": residual[: self.nobs],
            "rates": residual[self.nobs : self.nobs + self.nq],
        }
        if len(self.datum_scale):
            blocks["datum"] = residual[self.nobs + self.nq : self.linear_rows]
        blocks.update(penalties)
        return {name: float(r @ r) for name, r in blocks.items()}

    def _linear_system(self, values):
        """Return A, b and the unweighted columns for min_x ||A x - b||.

        The first columns adjust datums. Remaining columns adjust rate
        levels. Their effect is the difference between two shifted steps.
        """
        b = self.p - self.pbase
        L = np.zeros((*self.p.shape, self.nl))
        L[:, :, : self.np0] = np.eye(self.p.shape[1])[:, self.gauge_free]
        for i, j in self.links:
            v = values[self.ids[i, j]]
            b[:, i] += self.mapping[j] @ v
            sl, lo, hi = self.rate_columns[j]
            if sl.start < sl.stop:
                L[:, i, sl] = np.r_[v, 0.0][hi] - v[lo]
        A = np.zeros((self.linear_rows, self.nl))
        A[: self.nobs] = L[self.good] * self.weight[self.good, None]
        A[self.nobs : self.nobs + self.nq, self.np0 :] = np.diag(self.prior)
        if len(self.datum_scale):
            rows = self.nobs + self.nq + np.arange(len(self.datum_scale))
            A[rows, np.flatnonzero(self.datum_prior)] = self.datum_scale
        rhs = np.zeros(self.linear_rows)
        rhs[: self.nobs] = b[self.good] * self.weight[self.good]
        return A, rhs, L

    def _sensitivities(self, nodes, x, r):
        """Return the direct residual Jacobian and the (dA).T @ r correction."""
        # H is the direct, unprojected pressure derivative with x held fixed.
        H = np.zeros((*self.p.shape, self.n))
        adj = np.zeros((self.nl, self.n))
        wr = np.zeros_like(self.p)
        wr[self.good] = self.weight[self.good] * r[: self.nobs]
        derivatives = [
            _response(self.lag, grid, u, self.duration, a, True)
            for grid, u, a in zip(self.grids, nodes, self.powers)
        ]
        for i, j in self.links:
            h = self.ids[i, j]
            cols = slice(h * self.k, (h + 1) * self.k)
            dv = derivatives[h]
            H[:, i, cols] -= self.mapping[j] @ dv
            sl, lo, hi = self.rate_columns[j]
            if sl.start < sl.stop:
                delta = np.vstack([dv, np.zeros(self.k)])[hi] - dv[lo]
                H[:, i, cols] += np.einsum("tjk,j->tk", delta, x[sl])
                adj[sl, cols] += np.einsum("tjk,t->jk", delta, wr[:, i])

        J = np.zeros((len(r), self.n))
        J[: self.nobs] = H[self.good] * self.weight[self.good, None]
        return J, adj

    def evaluate(self, z, jacobian=False, details=False, *, augmented=False):
        """Profile rates and datums, then append the response penalties."""
        nodes = z.reshape(-1, self.k)
        values = [
            _response(self.lag, grid, u, self.duration, a)
            for grid, u, a in zip(self.grids, nodes, self.powers)
        ]
        A, rhs, L = self._linear_system(values)
        if self.nl:
            Q, R = np.linalg.qr(A, mode="reduced")
            x = np.linalg.solve(R, Q.T @ rhs)
        else:
            x = np.empty(0)
        r = A @ x - rhs
        residual = np.concatenate([r, *self.regularization(z).values()])
        if not jacobian and not details and not augmented:
            return residual

        J, adj = self._sensitivities(nodes, x, r)
        if augmented:
            # GCV needs the direct derivatives before profiling. A includes
            # the free datum and rate columns and their quadratic prior rows.
            direct = np.column_stack([J, A])
            penalty = np.pad(self.D, ((0, 0), (0, self.nl)))
            return np.vstack([direct, penalty])
        if details:
            rates = self.q.copy()
            rates.T[self.free_indices] += x[self.np0 :]
            p0 = self.pbase.copy()
            p0[self.gauge_free] += x[: self.np0]
            # b includes observed NaNs, so reconstruct predictions directly.
            pred = np.broadcast_to(p0, self.p.shape).copy()
            for i, j in self.links:
                pred[:, i] -= self.mapping[j] @ values[self.ids[i, j]]
            pred += L[:, :, self.np0 :] @ x[self.np0 :]
            return p0, rates, pred, residual, np.column_stack([J[: self.nobs], A[: self.nobs]])
        if self.nl:
            # The second term involving dA^T r matters away from an exact fit.
            J -= Q @ (Q.T @ J + np.linalg.solve(R.T, adj))
        return np.vstack([J, *self.regularization(z, jacobian=True).values()])


def _plateau_initial(problem):
    """Single-well plateau from SPE 71574 Eq. 58, plus an explicit cross guess.

    Ignore the small pre-first-node integral when estimating each self
    amplitude, as in the single-well paper. The factor 1/2 for interference
    is a reconstruction hypothesis, not a documented multiwell formula.
    """
    ids = problem.ids
    if ids.shape[0] != ids.shape[1] or np.any(ids < 0) or np.any(ids != ids.T):
        raise ValueError("plateau initialization needs a complete reciprocal group in source order")
    levels = []
    for i, h in enumerate(ids.diagonal()):
        if problem.powers[h] != 1 or problem.duration:
            raise ValueError(
                "plateau initialization requires point readings and aligned self links"
            )
        first = problem.grids[h, 0]
        template = np.log(np.maximum(problem.lag / first, 1.0))
        keep = problem.good[:, i]
        x = (problem.mapping[i] @ template)[keep]
        p = problem.p[keep, i]
        datum = p.max() if problem.missing_datum[i] else problem.pbase[i]
        scale = x @ (datum - p)
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError("no positive self plateau at this first lag, supply initial levels")
        levels.append(scale / (x @ x))
    amplitudes = np.empty(len(problem.powers))
    for i, j in zip(*np.triu_indices(len(ids))):
        amplitudes[ids[i, j]] = levels[i] if i == j else 0.5 * np.sqrt(levels[i] * levels[j])
    return np.repeat(np.log(amplitudes), problem.k)


def _line_source_initial(problem, time, level):
    """SPE 166458 p. 458 gives the shapes, but leaves A and B unspecified.

    D(t) = A exp(-B/t) has log slope B/t. Choose B to match the imposed
    left slope at the first knot unless the caller supplies a diffusion time.
    """
    z = _plateau_initial(problem).reshape(-1, problem.k)
    ids = problem.ids
    if len(ids) < 2:
        raise ValueError("line_source requires at least two wells")
    i, j = np.triu_indices(len(ids), 1)
    h = ids[i, j]

    def pairs(value, name):
        matrix = _broadcast(value, ids.shape, name)
        v = matrix[i, j]
        if not np.isfinite(v).all() or np.any(v <= 0) or not np.array_equal(v, matrix[j, i]):
            raise ValueError(f"{name} must have symmetric positive finite off-diagonal values")
        return v

    g = problem.grids[h]
    if level is not None:
        z[h] = np.log(pairs(level, "line_source_level"))[:, None]
    if time is None:
        delay = problem.powers[h] * g[:, 0]
    else:
        delay = pairs(time, "line_source_time")
    z[h] -= delay[:, None] / g
    return z.ravel()


def _pressure_divisor(problem, z, target):
    """SPE 166458 Eq. 14. Use measured rates and initial datums before projection."""
    datum = np.where(problem.missing_datum, np.nanmax(problem.p, axis=0), problem.pbase)
    residual = problem.p - datum
    for i, j in problem.links:
        h = problem.ids[i, j]
        response = _response(
            problem.lag,
            problem.grids[h],
            z.reshape(-1, problem.k)[h],
            problem.duration,
            problem.powers[h],
        )
        residual[:, i] += problem.mapping[j] @ response
    desired = _broadcast(target, problem.p.shape, "pressure_target")
    gap = (residual - desired)[problem.good]
    divisor = float(gap @ gap)
    if not np.isfinite(divisor) or divisor <= 0:
        raise ValueError("pressure_target requires a finite nonzero gap from the starting residual")
    return divisor


def _initial(problem, initial):
    shape = (len(problem.powers), problem.k)
    if isinstance(initial, str):
        if initial != "plateau":
            raise ValueError(
                "initial must be a derivative level, array, 'plateau' or 'line_source'"
            )
        return _plateau_initial(problem)
    if initial is not None:
        d = _broadcast(initial, shape, "initial")
        if np.any(d <= 0) or not np.isfinite(d).all():
            raise ValueError("initial must specify finite positive derivative levels")
        return np.log(d).ravel()
    # Compare pressure excursions to a unit response on the actual schedule.
    # Weaker starting interference avoids letting remote sources dominate.
    levels = [[] for _ in problem.powers]
    for i, j in problem.links:
        h = problem.ids[i, j]
        power = problem.powers[h]
        v = _response(problem.lag, problem.grids[h], np.zeros(problem.k), problem.duration, power)
        mask = problem.good[:, i]
        y = problem.p[mask, i]
        drop = (problem.mapping[j] @ v)[mask]
        if problem.gauge_free[i]:
            magnitude = np.std(y)
            signal = np.std(drop)
        else:
            magnitude = np.linalg.norm(y - problem.pbase[i])
            signal = np.linalg.norm(drop)
        if signal and magnitude:
            is_main = power == 1 if problem.shape is None else problem.shape.is_main[h]
            levels[h].append(magnitude / signal * (1.0 if is_main else 0.1))
    return np.repeat([np.log(np.median(a)) if a else 0.0 for a in levels], problem.k)


def fit_multiwell(
    t,
    pressure,
    starts,
    rates,
    grid,
    *,
    p0=None,
    rate_weight=None,
    smoothness=1.0,
    penalty="curvature",
    pressure_weight=1.0,
    initial=None,
    max_nfev=300,
    duration=0.0,
    receiver_sources=None,
    connected=None,
    reciprocal=False,
    interference_power=None,
    constraints: MultiwellConstraints | None = None,
    p0_weight=None,
    ftol=1e-12,
    derivative_bounds=None,
    on_iteration=None,
    pressure_target=None,
    line_source_time=None,
    line_source_level=None,
):
    """Fit pair responses to one common, signed, piecewise-constant rate schedule.

    Pressure has shape (samples, gauges), with NaNs for missing measurements.
    Rates have shape (periods, sources). Positive is production. Use one time
    unit throughout. The last rate persists. Each sample is instantaneous or
    covers [t-duration,t]. Every source is zero before the first start.

    p0 is fixed when supplied, or estimated independently for each gauge
    (NaN entries are free). A finite positive rate_weight allows nonzero
    measured levels to vary. Use infinity to fix selected levels. All rates
    are fixed by default. Weight arrays broadcast to their data shapes.
    Weights multiply squared residuals. initial is a positive derivative
    level or a vector of levels on the grid, never its logarithm.
    Use smoothness="auto" for local generalized cross-validation of one
    common weight without MultiwellConstraints. This estimates pressure
    prediction error, not the accuracy of individual interference curves.
    For point samples in a complete reciprocal group, initial="plateau"
    estimates each self level by regression and starts cross responses at
    half the geometric mean of the two estimated self amplitudes.
    With initial="line_source", use A exp(-B/t) for interference.
    A defaults to the cross plateau and B to the first lag times the
    startup slope. Set line_source_level (A) or line_source_time (B)
    to a positive scalar or symmetric matrix of pair parameters.

    A finite pressure_target activates SPE 166458 Eq. 14. The signed
    initial modeled minus measured drawdown is compared with the target
    over all gauges once, before profiling any free rates or datums.
    The supplied pressure weights are divided by the squared gap norm.

    receiver_sources maps each gauge to its own source (default in order,
    -1 for observation only). False entries of the boolean connected mask
    have zero response. Reciprocal links can share one response if comparable
    units and reservoir physics justify that choice. The cross-well early
    power is an explicit modeling assumption for this extension.

    For a complete reciprocal group in gauge order, supply MultiwellConstraints
    and reciprocal=True. Then grid is the self grid, interference has its own
    grid, and curvature defaults to changes of angle (Appendix A.30). The startup
    interference power defaults to 20 in this mode and 2 otherwise.
    With constraints.history_nodes, grid and interference_grid are templates.
    Use grid_for(i,j) to retrieve each actual vector of fitted lags.

    With finite p0 and finite positive p0_weight the datum is estimated
    with a quadratic penalty around p0. Infinity fixes a known datum.
    A NaN datum has no prior and must not have a finite weight.

    Optional derivative_bounds=(lower, upper) apply to the positive derivative
    in physical units. ftol is the relative least-squares cost tolerance.
    Default numerical log bounds are -70 to 70. A lower explicit floor
    down to exp(-700) permits very small early interference values.

    Optional on_iteration(log_derivative, terms) receives independent
    snapshots at the initial point and each accepted trust-region update
    where the Jacobian is evaluated. Rejected trial points are excluded.
    The arrays and term names match FitResult. Recording recomputes
    residuals at each snapshot and does not change the stopping test.
    """
    t, starts, q = _history(t, starts, rates, duration)
    grid = _vec(grid, "grid")
    make_penalty(grid, penalty)
    if np.iscomplexobj(pressure):
        raise ValueError("pressure must be real")
    p = np.asarray(pressure, float)
    if p.ndim != 2 or len(p) != len(t) or not p.shape[1] or np.isinf(p).any():
        raise ValueError(
            "pressure must have shape (samples, gauges) and may contain NaNs only for gaps"
        )
    nr, ns = p.shape[1], q.shape[1]
    initial_p = _broadcast(np.nan if p0 is None else p0, (nr,), "p0")
    if np.isinf(initial_p).any():
        raise ValueError("p0 must be finite or unspecified")
    datum_weight = _broadcast(np.inf if p0_weight is None else p0_weight, (nr,), "p0_weight")
    if np.any(datum_weight <= 0) or np.isnan(datum_weight).any():
        raise ValueError("p0_weight must be positive or infinity")
    if np.any(np.isfinite(datum_weight) & np.isnan(initial_p)):
        raise ValueError("a finite p0_weight requires a finite reference p0")
    if np.any(np.isfinite(p).sum(axis=0) <= np.isnan(initial_p).astype(int)):
        raise ValueError("too few finite observations for one or more gauges")
    automatic = isinstance(smoothness, str) and smoothness == "auto"
    if automatic:
        if constraints is not None:
            raise ValueError("automatic smoothing is unavailable with MultiwellConstraints")
        smoothness = 1.0  # Build the unscaled regularization operator once.
    elif not isinstance(smoothness, (int, float, np.integer, np.floating)) or (
        not np.isfinite(smoothness) or smoothness < 0
    ):
        raise ValueError("smoothness must be finite and nonnegative or 'auto'")
    if not np.isfinite(ftol) or not np.finfo(float).eps < ftol < 1.0:
        raise ValueError("ftol must lie between machine epsilon and one")
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    pw = _broadcast(pressure_weight, p.shape, "pressure_weight")
    rw = _broadcast(np.inf if rate_weight is None else rate_weight, q.shape, "rate_weight")
    if (pw <= 0).any() or not np.isfinite(pw).all():
        raise ValueError("pressure_weight must be finite and positive")
    if (rw <= 0).any() or np.isnan(rw).any():
        raise ValueError("rate_weight must be positive or infinity for fixed rates")
    if interference_power is None:
        interference_power = 20.0 if constraints is not None else 2.0
    ids, powers = _links(nr, ns, receiver_sources, connected, reciprocal, interference_power)
    if (
        isinstance(initial, str)
        and initial in ("plateau", "line_source")
        and receiver_sources is not None
        and not np.array_equal(receiver_sources, np.arange(ns))
    ):
        raise ValueError("plateau initialization requires gauges in source order")
    if constraints is not None:
        if not isinstance(constraints, MultiwellConstraints):
            raise TypeError("constraints must be a MultiwellConstraints instance")
        if nr != ns or not reciprocal or np.any(ids < 0):
            raise ValueError(
                "constraints require a complete reciprocal group with one gauge per source"
            )
        if receiver_sources is not None and not np.array_equal(receiver_sources, np.arange(ns)):
            raise ValueError("for constraints, order the gauges to match the sources")
        if penalty != "curvature":
            raise ValueError("select constrained smoothing via MultiwellConstraints.curvature")
    notes = []
    seen = np.any(np.isfinite(p), axis=1)
    for i in range(nr):
        active = ids[i] >= 0
        history = q[starts < np.max(t[np.isfinite(p[:, i])])][:, active]
        if not history.size or not np.any(history):
            raise ValueError(f"no active rate history before observations at gauge {i}")
        if np.linalg.matrix_rank(history) < history.shape[1]:
            notes.append(
                f"Gauge {i} has linearly dependent source histories. "
                "Individual responses may be unidentifiable."
            )
    if grid[-1] > np.max(t[seen]) - starts[0] + 1e-10 * grid[-1]:
        notes.append(
            "The final node extends past the observed history. Late predictions depend on "
            "smoothing and any imposed shape constraints."
        )
    if np.any(~(ids >= 0).any(axis=0)):
        notes.append("Some sources have no active link and contribute no pressure.")
    problem = _Profile(
        t,
        p,
        starts,
        q,
        grid,
        initial_p,
        rw,
        pw,
        penalty,
        smoothness,
        ids,
        powers,
        duration,
        constraints=constraints,
        p0_weight=datum_weight,
    )
    line_source = isinstance(initial, str) and initial == "line_source"
    if line_source:
        z0 = _line_source_initial(problem, line_source_time, line_source_level)
    else:
        if line_source_time is not None or line_source_level is not None:
            raise ValueError("line source parameters require initial='line_source'")
        z0 = _initial(problem, initial)
    lower, upper = -70.0, 70.0
    if derivative_bounds is not None:
        interval = np.asarray(derivative_bounds, dtype=float)
        if interval.shape != (2,) or not (0 < interval[0] < interval[1] < np.inf):
            raise ValueError("derivative_bounds must be two ordered positive finite limits")
        lower, upper = np.log(interval)
        if lower < -700 or upper > 70:
            raise ValueError("rescale units or choose bounds in the allowed log range [-700,70]")
        if initial is not None and not line_source and (np.any(z0 < lower) or np.any(z0 > upper)):
            raise ValueError("initial derivative must lie within derivative_bounds")
        if not line_source:
            z0 = np.clip(z0, lower, upper)
    elif not line_source and (np.abs(z0) >= 70.0).any():
        raise ValueError(
            "rescale pressure and rate units to start within log derivative bounds (-70,70)"
        )

    if line_source:
        # Very early line-source values can be smaller than machine precision.
        if np.any(z0 > upper) or not np.isfinite(z0).all():
            raise ValueError("line source seed exceeds the allowed range")
        if np.any(z0 < lower):
            notes.append("Line-source initialization was clipped at the lower derivative bound.")
        z0 = np.maximum(z0, lower)

    divisor = 1.0
    if pressure_target is not None:
        divisor = _pressure_divisor(problem, z0, pressure_target)
        problem.weight /= np.sqrt(divisor)

    if on_iteration is not None and not callable(on_iteration):
        raise TypeError("on_iteration must be callable")

    def solve(callback):
        def jac(z):
            if callback is None:
                return problem.evaluate(z, jacobian=True)
            curves = z.reshape(-1, problem.k)[ids]
            curves[ids < 0] = -np.inf
            costs = problem.terms(problem.regularization(z), problem.evaluate(z))
            callback(curves, costs)
            return problem.evaluate(z, jacobian=True)

        try:
            sol = least_squares(
                problem.evaluate,
                z0,
                jac=jac,
                bounds=(lower, upper),
                method="trf",
                max_nfev=max_nfev,
                ftol=ftol,
                xtol=1e-12,
                gtol=1e-10,
            )
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            raise RuntimeError("ill-conditioned fit, check data scales, grid and weights") from exc
        if not sol.success or not np.isfinite(sol.cost):
            raise RuntimeError(f"deconvolution failed after {sol.nfev} evaluations. {sol.message}")
        return sol

    path = ()
    if automatic:
        operator, target = problem.D, problem.target

        def set_weight(value):
            problem.D = np.sqrt(value) * operator
            problem.target = np.sqrt(value) * target

        def evaluate_trial(value):
            set_weight(value)
            trial = solve(None)
            residual = trial.fun[: problem.nobs]
            augmented = problem.evaluate(trial.x, augmented=True)
            free = np.r_[trial.active_mask == 0, np.ones(problem.nl, dtype=bool)]
            return float(residual @ residual), augmented[:, free]

        smoothness, path = choose_smoothing(p, problem.weight, operator, evaluate_trial)
        set_weight(smoothness)
        if any(row.error is not None for row in path):
            notes.append("Some smoothing candidates were excluded. Inspect smoothing_path.")
        valid = [row.smoothness for row in path if row.score is not None]
        if smoothness in (valid[0], valid[-1]):
            notes.append("GCV selected an endpoint of the successful smoothing range.")

    # Only the final fit is shown to the user's iteration callback.
    sol = solve(on_iteration)
    if sol.optimality > 1e-3 * (1.0 + 2 * sol.cost):
        notes.append("The optimizer stopped with a large scaled gradient. Check fit stability.")
    if np.any(sol.x <= lower + 0.0001) or np.any(sol.x >= upper - 0.0001):
        notes.append("A derivative reached a bound. Treat its amplitude as unresolved.")
    p0out, qout, pred, res, J = problem.evaluate(sol.x, details=True)
    singular = np.linalg.svd(J, compute_uv=False)
    count = J.shape[1]
    rank = int(np.sum(singular > singular[0] * max(J.shape) * np.finfo(float).eps))
    if rank < count:
        notes.append(
            f"Pressure sensitivity rank {rank} of {count}. Some parameters depend on priors."
        )
    elif singular[-1] < singular[0] * 1e-9:
        notes.append("The pressure sensitivity is ill-conditioned in these units.")
    if np.any(qout * q < 0):
        notes.append("At least one adjusted rate changed sign. Review the rate model and weights.")
    if problem.nq and not np.any((q != 0) & np.isinf(rw)):
        notes.append(
            "All nonzero rates are adjustable. Meter priors set the absolute response scale."
        )
    penalties = problem.regularization(sol.x)
    terms = problem.terms(penalties, res)
    z = np.full((nr, ns, len(grid)), -np.inf)
    units = np.zeros_like(z)
    power = np.zeros((nr, ns))
    for i, j in problem.links:
        h = ids[i, j]
        z[i, j] = sol.x.reshape(-1, len(grid))[h]
        power[i, j] = powers[h]
        curve_grid = problem.grids[h]
        units[i, j] = averaged_step(curve_grid, curve_grid, z[i, j], 0.0, power=powers[h])
    return FitResult(
        grid.copy(),
        z,
        np.exp(z),
        units,
        starts.copy(),
        qout,
        p0out,
        pred,
        p - pred,
        float(duration),
        power,
        sum(terms.values()),
        terms,
        sol.nfev,
        float(sol.optimality),
        str(sol.message),
        rank,
        count,
        singular,
        tuple(notes),
        None if constraints is None else constraints.interference_grid.copy(),
        penalties,
        problem.grids[ids] if constraints is not None and constraints.history_nodes else None,
        np.where(ids[..., None] >= 0, np.exp(z0.reshape(-1, problem.k))[ids], 0.0),
        divisor,
        None if problem.shape is None else problem.shape.effective_weight,
        None if problem.shape is None else (problem.shape.slope_rows, problem.shape.value_rows),
        float(smoothness),
        path,
    )


def fit(
    t,
    pressure,
    starts,
    rates,
    grid,
    *,
    p0=None,
    rate_weight=None,
    p0_weight=None,
    smoothness=1.0,
    penalty="curvature",
    pressure_weight=1.0,
    initial=None,
    max_nfev=300,
    duration=0.0,
    ftol=1e-12,
    derivative_bounds=None,
    pressure_target=None,
):
    """Fit a single well. See fit_multiwell for conventions, using 1-D series here.

    Use penalty="slope" for SPE 71574 or "curvature" for SPE 102575 Eq. 8.
    A free p0 and fixed rates are the defaults. Measured zero rates never move.
    Use a finite p0_weight with a measured p0 to fit a datum with a prior.
    Set smoothness="auto" to estimate the penalty weight from the fitted
    history by local GCV. Inspect the returned smoothness and smoothing_path.
    """
    if np.iscomplexobj(pressure) or np.ndim(pressure) != 1:
        raise ValueError("pressure must be a real vector")
    p = np.asarray(pressure, float)
    q = _vec(rates, "rates")
    rw = None if rate_weight is None else _broadcast(rate_weight, q.shape, "rate_weight")[:, None]
    pw = _broadcast(pressure_weight, p.shape, "pressure_weight")[:, None]
    result = fit_multiwell(
        t,
        p[:, None],
        starts,
        q[:, None],
        grid,
        p0=p0,
        rate_weight=rw,
        p0_weight=p0_weight,
        smoothness=smoothness,
        penalty=penalty,
        pressure_weight=pw,
        initial=initial,
        max_nfev=max_nfev,
        duration=duration,
        ftol=ftol,
        derivative_bounds=derivative_bounds,
        pressure_target=None
        if pressure_target is None
        else _broadcast(pressure_target, p.shape, "pressure_target")[:, None],
    )
    result.p0 = float(result.p0[0])
    result.power = 1.0
    for name in ("log_derivative", "derivative", "unit_pressure", "initial_derivative"):
        setattr(result, name, getattr(result, name)[0, 0])
    for name in ("rates", "predicted", "residuals"):
        setattr(result, name, getattr(result, name)[:, 0])
    return result
