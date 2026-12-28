"""Shape penalties for reciprocal multiwell deconvolution.

Cumming et al. (2019), SPE 195271-MS, Eqs. 9–22, describe the inequality
penalties. Each row contributes only its positive violation. All calculations
use log derivative against natural log lag.
"""

from dataclasses import dataclass

import numpy as np

from .kernel import _nodes, penalty


@dataclass(frozen=True)
class MultiwellConstraints:
    """Configure the constrained mode of fit_multiwell for one connected group.

    The grid passed to fit_multiwell is used for self responses. Supply the
    same node count and last lag here, but choose a later first lag for
    interference. Grids and late_start use the input time unit.

    late_start=None disables late convergence. 'line' fits a shared intercept
    with fixed late_slope. 'terminal' compares slopes after late_start with
    late_slope and final values with the first well. 'reference' uses that
    well's final slope instead. The latter two modes allow a late_epsilon
    deadband on both slope and endpoint comparisons.

    Weight multiplies the sum of squared shape violations. With
    constraint_scaling='cumming' it is gamma_0 in SPE 195271-MS, p. 7,
    divided by the mean squared tolerance across inequality rows. Setting
    weight to zero keeps separate grids and smoothing as a control.
    The default 'angle' follows the verbal description in A.30. The
    optional 'normalized_slope' compares changes of slope using the
    Frobenius-normalized Imperial difference operator. 'slope_change'
    uses the same jumps with explicit weights and no rescaling. Neither
    numerical convention is confirmed for the thesis software.

    Set history_nodes to re-space that many leading knots for each
    distinct pair through its last usable lag. The remaining knots form
    a common tail. Omit to use the original two grids unchanged.

    ordered_constraints=True counts each reciprocal interference curve
    twice in all shape constraints, including the tolerance average. It
    leaves pressure, curvature and the number of unknowns unchanged.
    """

    interference_grid: np.ndarray
    late_start: float | None = None
    interference_smoothness: float = 0.001
    weight: float = 0.001
    slopes: bool = True
    crossing: bool = True
    late_slope: float = 1.0
    curvature: str = "angle"
    history_nodes: int | None = None
    constraint_scaling: str = "none"
    late_mode: str = "line"
    late_epsilon: float = 0.0
    ordered_constraints: bool = False

    def __post_init__(self):
        grid, _ = _nodes(self.interference_grid)
        grid = grid.copy()
        grid.flags.writeable = False
        object.__setattr__(self, "interference_grid", grid)
        if self.constraint_scaling not in ("none", "cumming"):
            raise ValueError("constraint_scaling must be none or cumming")
        if self.late_mode not in ("line", "terminal", "reference"):
            raise ValueError("late_mode must be line, terminal or reference")
        if (
            isinstance(self.late_epsilon, bool)
            or not isinstance(self.late_epsilon, (int, float, np.integer, np.floating))
            or not np.isfinite(self.late_epsilon)
            or self.late_epsilon < 0
        ):
            raise ValueError("late_epsilon must be finite and nonnegative")
        if self.late_epsilon and self.late_mode == "line":
            raise ValueError("late_epsilon requires terminal or reference mode")
        if self.curvature not in ("angle", "normalized_slope", "slope_change"):
            raise ValueError("curvature must be angle, normalized_slope or slope_change")
        if self.history_nodes is not None and (
            type(self.history_nodes) is not int or not 2 <= self.history_nodes < len(grid)
        ):
            raise ValueError("history_nodes requires at least two history knots and one tail knot")
        for name in ("interference_smoothness", "weight"):
            value = getattr(self, name)
            if not np.isscalar(value) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.late_start is not None and not grid[0] <= self.late_start < grid[-1]:
            raise ValueError("late_start must lie within the grid before its last node")
        if not 0 <= self.late_slope <= 1:
            raise ValueError("late_slope must be between zero and one")
        for flag in (self.slopes, self.crossing, self.ordered_constraints):
            if not isinstance(flag, (bool, np.bool_)):
                raise TypeError("slopes, crossing and ordered_constraints must be boolean")


def _pair_lags(t, pressure, starts, rates, ids):
    """Last observed gauge time minus first active source time, shared by reciprocity."""
    first = []
    for q in rates.T:
        active = np.flatnonzero(q)
        if not active.size:
            raise ValueError("pair-specific grids require every source to flow")
        first.append(starts[active[0]])
    last = [np.max(t[np.isfinite(p)]) for p in pressure.T]
    spans = np.subtract.outer(last, first)
    horizon = np.zeros(ids.max() + 1)
    np.maximum.at(horizon, ids, spans)
    return horizon


def _interpolation(grid, times):
    """Rows taking log values at grid nodes to piecewise-linear values at times."""
    x = np.log(grid)
    u = np.log(times)
    right = np.searchsorted(x, u).clip(1, len(x) - 1)
    fraction = (u - x[right - 1]) / (x[right] - x[right - 1])
    basis = np.eye(len(grid))
    return (1 - fraction[:, None]) * basis[right - 1] + fraction[:, None] * basis[right]


class ShapePenalty:
    """Build the linear comparisons once. Only hinge activity and angles vary.

    ids[i,j] is the index of the shared curve for wells i and j.
    The unknown vector z stores one contiguous block per distinct curve.
    """

    def __init__(self, main_grid, ids, powers, smoothness, settings, horizons=None):
        cross_grid = settings.interference_grid
        if len(main_grid) != len(cross_grid) or main_grid[-1] != cross_grid[-1]:
            raise ValueError("self and interference grids need equal node counts and final lags")
        if main_grid[0] > cross_grid[0]:
            raise ValueError("the first self lag must not exceed the first interference lag")

        self.powers = powers
        self.is_main = np.isin(np.arange(len(powers)), np.diag(ids))
        self.ordered = settings.ordered_constraints
        self.copies = np.where(self.is_main | (not self.ordered), 1, 2)
        self.grids = np.where(self.is_main[:, None], main_grid, cross_grid)
        n = settings.history_nodes
        if n is not None:
            if horizons is None or not np.array_equal(main_grid[n:], cross_grid[n:]):
                raise ValueError("pair-specific grids need horizons and matching tail knots")
            for grid, end in zip(self.grids, horizons, strict=True):
                if not grid[0] < end < grid[n]:
                    raise ValueError(
                        "each pair horizon must fall between first lag and first tail knot"
                    )
                grid[:n] = np.geomspace(grid[0], end, n)
        self.width = np.diff(np.log(self.grids), axis=1)
        if np.any(self.width <= 0):
            raise ValueError("constrained nodes must remain distinct on the log axis")
        # A.43 sums over ordered pairs. A reciprocal cross term occurs twice.
        self.curvature_scale = np.sqrt(
            np.where(self.is_main, smoothness, 2 * settings.interference_smoothness)
        )
        self.angles = settings.curvature == "angle"
        if settings.curvature == "normalized_slope":
            for h, grid in enumerate(self.grids):
                matrix, _ = penalty(grid, "curvature")
                self.curvature_scale[h] /= np.linalg.norm(matrix)
        self.k = len(main_grid)
        self.n = self.grids.size
        self.blocks = {}
        self.slope_rows = self.value_rows = 0
        self.effective_weight = float(settings.weight)
        self.weight_scale = np.sqrt(self.effective_weight)
        self.line_mode = settings.late_mode == "line"
        if not settings.weight:
            return

        if settings.slopes:
            self._slope_bounds()
        if settings.crossing:
            self._crossing_bounds(ids)
        if settings.late_start is not None:
            if self.line_mode:
                self._common_line(settings.late_start, settings.late_slope)
            else:
                self._terminal_conditions(ids[0, 0], settings)

        if settings.constraint_scaling == "cumming":
            # Eq. 13 (p. 7) uses one multiplier for the entire vector, including
            # inactive bounds. The tolerances are distinct from late_epsilon.
            count = self.slope_rows + self.value_rows
            total = self.slope_rows * 0.01**2 + self.value_rows * 0.1**2
            self.effective_weight = self.effective_weight / (total / count) if count else 0.0
            if not np.isfinite(self.effective_weight):
                raise ValueError("constraint scaling produced a nonfinite weight")
            self.weight_scale = np.sqrt(self.effective_weight)

    def _slope_bounds(self):
        """Main slopes in [-1,1], interference slopes nonnegative."""
        slopes = np.diff(np.eye(self.k), axis=0)
        matrices, limits = [], []
        for h, width in enumerate(self.width):
            matrix = self._on_curve(h, slopes / width[:, None])
            if self.is_main[h]:
                matrices.extend([matrix, -matrix])
                limits.extend([np.ones(len(width)), np.ones(len(width))])
            else:
                matrices.extend([-matrix] * self.copies[h])
                limits.extend([np.zeros(len(width))] * self.copies[h])
        self.blocks["slopes"] = (np.vstack(matrices), np.concatenate(limits))
        self.slope_rows += len(self.blocks["slopes"][0])

    def _on_curve(self, h, rows):
        """Place a local linear operator in the columns of curve h."""
        out = np.zeros((len(rows), self.n))
        out[:, h * self.k : (h + 1) * self.k] = rows
        return out

    def _crossing_bounds(self, ids):
        # Between adjacent knots of the union both curves are straight.
        # Checking their difference at both ends covers the whole interval.
        rows = []
        for i, j in zip(*np.triu_indices(len(ids), k=1)):
            cross = self.grids[ids[i, j]]
            for well in (i, j):
                h = ids[well, well]
                own = self.grids[h]
                lags = np.union1d(own[own >= cross[0]], cross)
                interference = self._on_curve(ids[i, j], _interpolation(cross, lags))
                difference = interference - self._on_curve(h, _interpolation(own, lags))
                rows.extend([difference] * self.copies[ids[i, j]])
        if rows:
            self.blocks["crossing"] = (np.vstack(rows), 0.0)
            self.value_rows += len(self.blocks["crossing"][0])

    def _common_line(self, start, slope):
        # For a specified slope the least-squares intercept is the mean of
        # z - slope*log(t). Center both terms to eliminate it analytically.
        rows, offsets = [], []
        for h, grid in enumerate(self.grids):
            lags = np.r_[start, grid[grid > start]]
            rows.extend([self._on_curve(h, _interpolation(grid, lags))] * self.copies[h])
            offsets.extend([slope * np.log(lags / start)] * self.copies[h])
        matrix = np.vstack(rows)
        target = np.concatenate(offsets)
        self.blocks["late"] = (matrix - matrix.mean(axis=0), target - target.mean())
        # A signed residual has the same squared norm as its two hinge rows.
        self.value_rows += 2 * len(matrix)

    def _terminal_conditions(self, reference, settings):
        """Pair late slope bounds (Eqs. 16 or 18) and endpoint bounds (Eq. 19)."""
        basis = np.eye(self.k)
        differences = np.diff(basis, axis=0)
        point = self._on_curve(reference, basis[-1:])
        slope = self._on_curve(reference, differences[-1:] / self.width[reference, -1])
        compare_slopes = settings.late_mode == "reference"
        slopes, values = [], []
        for h, grid in enumerate(self.grids):
            # Select a segment by its left knot, including an exact match.
            keep = grid[:-1] >= settings.late_start
            if h == reference and compare_slopes:
                keep[-1] = False  # Comparing the reference to itself is vacuous.
            if keep.any():
                rows = self._on_curve(h, differences[keep] / self.width[h, keep, None])
                slopes.extend([rows - slope if compare_slopes else rows] * self.copies[h])
            if h != reference:
                values.extend([self._on_curve(h, basis[-1:]) - point] * self.copies[h])

        if not slopes and not values:
            return
        n_slopes = sum(len(rows) for rows in slopes)
        self.slope_rows += 2 * n_slopes
        self.value_rows += 2 * len(values)
        matrix = np.vstack(slopes + values)
        target = np.zeros(len(matrix))
        if not compare_slopes:
            target[:n_slopes] = settings.late_slope
        self.blocks["late"] = (
            np.vstack([matrix, -matrix]),
            np.r_[target, -target] + settings.late_epsilon,
        )

    def _curvature(self, z, jacobian):
        """Changes of angle or slope, including the prescribed startup line."""
        slopes = np.diff(z.reshape(self.grids.shape), axis=1) / self.width
        scale = self.curvature_scale[:, None]
        if not jacobian:
            directions = np.column_stack([self.powers, slopes])
            if self.angles:
                directions = np.arctan(directions)
            turns = np.diff(directions, axis=1)
            return (scale * turns).ravel()

        # d atan(s) / ds = 1 / (1+s²). The startup slope is fixed.
        local = np.diff(np.eye(self.k), axis=0)
        denominator = self.width * (1 + slopes**2) if self.angles else self.width
        directions = (scale / denominator)[:, :, None] * local
        turns = np.diff(directions, axis=1, prepend=0.0)
        result = np.zeros((len(slopes) * (self.k - 1), self.n))
        for h, block in enumerate(turns):
            result[h * (self.k - 1) : (h + 1) * (self.k - 1), h * self.k : (h + 1) * self.k] = block
        return result

    def evaluate(self, z, jacobian=False):
        """Named blocks of the weighted residual or its analytic derivative."""
        parts = {"curvature": self._curvature(z, jacobian)}
        for name, (matrix, target) in self.blocks.items():
            error = matrix @ z - target
            if name == "late" and self.line_mode:
                value = matrix if jacobian else error
            else:
                # At a hinge use the derivative from the feasible side.
                value = matrix * (error > 0)[:, None] if jacobian else np.maximum(error, 0.0)
            parts[name] = self.weight_scale * value
        return parts
