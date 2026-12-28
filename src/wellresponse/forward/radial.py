"""Independent annular finite volumes for dimensionless single-well diffusion."""

import numpy as np
from scipy.linalg import svd


def _parameter(value, name):
    if not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


class RadialFV:
    """Finite-radius unit-rate drawdown for a homogeneous circular reservoir.

    Radius and diffusivity at the well are one. Time, wellbore storage C_D,
    skin S, pressure and rates are dimensionless. Positive production increases
    drawdown. The exterior is sealed ('closed') or held at zero drawdown
    ('constant_pressure'). S is a nonnegative contact resistance.

    'cells' counts radial intervals. The cells+1 nodes include the sandface
    and outer radius. 'volumes' holds the annular weights, excluding C_D.
    Reuse one instance for many times. See docs/radial.md for the discretization.
    """

    def __init__(self, outer_radius=100.0, boundary="closed", storage=0.0, skin=0.0, cells=256):
        self.outer_radius = _parameter(outer_radius, "outer_radius")
        self.storage = _parameter(storage, "storage")
        self.skin = _parameter(skin, "skin")
        if self.outer_radius <= 1.0:
            raise ValueError("outer_radius must exceed unit well radius")
        if self.storage < 0 or self.skin < 0:
            raise ValueError("storage and skin must be nonnegative")
        if boundary not in ("closed", "constant_pressure"):
            raise ValueError("boundary must be 'closed' or 'constant_pressure'")
        if not isinstance(cells, (int, np.integer)) or cells < 2:
            raise ValueError("cells must be an integer of at least 2")
        self.boundary = boundary
        self.cells = int(cells)

        # In x = log r, the outward drawdown flux is simply -dp/dx.
        # Cubic grading resolves the rapid transient at the well.
        x = np.log(self.outer_radius) * np.linspace(0.0, 1.0, self.cells + 1) ** 3
        self.radii = np.exp(x)
        self.radii[-1] = self.outer_radius
        faces = np.r_[x[0], (x[1:] + x[:-1]) / 2, x[-1]]
        self.volumes = 0.5 * np.exp(2 * faces[:-1]) * np.expm1(2 * np.diff(faces))
        conductance = 1.0 / np.diff(x)
        closed = boundary == "closed"
        mass = self.volumes.copy() if closed else self.volumes[:-1].copy()

        # A skin resistance carries the formation flux, not the surface rate.
        # Positive storage upstream of a resistance needs a separate state.
        self._separate_well = self.storage > 0 and self.skin > 0
        self._jump = self.skin if self.storage == 0 else 0.0
        if self._separate_well:
            mass = np.r_[self.storage, mass]
            conductance = np.r_[1.0 / self.skin, conductance]
        else:
            mass[0] += self.storage

        # B = sqrt(G) incidence M^(-1/2). Diagonalizing B.T @ B explicitly
        # squares the condition number. Work directly with the bidiagonal B.
        # A closed system has one empty row and one constant-pressure mode.
        n = mass.size
        operator = np.zeros((n, n), order="F")
        i = np.arange(conductance.size)
        operator[i, i] = np.sqrt(conductance / mass[i])
        j = np.arange(n - 1)
        operator[j, j + 1] = -np.sqrt(conductance[j] / mass[j + 1])
        _, sigma, vt = svd(operator, full_matrices=False, overwrite_a=True, lapack_driver="gesvd")
        if closed:
            sigma, vt = sigma[:-1], vt[:-1]
        self._decay = sigma**2
        if not np.isfinite(self._decay).all() or np.any(self._decay <= 0):
            raise ArithmeticError("Unresolved radial modes. Check geometry, storage and skin.")
        self._uniform = 1.0 / mass.sum() if closed else 0.0
        modes = vt / np.sqrt(mass)
        self._weights = modes[:, 0] ** 2
        # Profile coefficients omit the distinct well state, if present.
        self._spatial = modes[:, :1] * modes[:, int(self._separate_well) :]
        self.radii.flags.writeable = self.volumes.flags.writeable = False

    def _evaluate(self, t, *, derivative=False, profile=False):
        if np.iscomplexobj(t):
            raise ValueError("times must be finite real numbers")
        t = np.asarray(t, dtype=float)
        if not np.isfinite(t).all():
            raise ValueError("times must be finite real numbers")
        lag = np.maximum(t.ravel(), 0.0)
        extra = (self.cells + 1,) if profile else ()
        out = np.empty((lag.size, *extra))
        # Bound temporary matrices when a caller supplies a large lag table.
        block = max(1, 524288 // len(self._decay))
        for start in range(0, lag.size, block):
            part = slice(start, start + block)
            u = lag[part]
            with np.errstate(under="ignore", over="ignore"):
                decay = -u[:, None] * self._decay
                if derivative:
                    out[part] = u * (self._uniform + np.exp(decay) @ self._weights)
                    continue
                integrated = -np.expm1(decay) / self._decay
            if profile:
                last = self._spatial.shape[1]
                out[part, :last] = integrated @ self._spatial + self._uniform * u[:, None]
                if self.boundary == "constant_pressure":
                    out[part, -1] = 0.0
            else:
                out[part] = integrated @ self._weights + self._uniform * u + self._jump * (u > 0)
        return out.reshape(t.shape + extra)

    def step(self, t):
        """Dimensionless well drawdown P_w(t) for a unit rate starting at zero.

        The result is zero for t <= 0. With no wellbore storage a positive
        skin contributes an instantaneous jump S for strictly positive time.
        """
        return self._evaluate(t)

    def derivative(self, t):
        """Return t dP_w/dt for t > 0, and zero for nonpositive lags."""
        return self._evaluate(t, derivative=True)

    def profile(self, t):
        """Reservoir drawdown at self.radii, shape np.shape(t) + (cells+1,).

        The first position is the sandface pressure drop, excluding skin.
        """
        return self._evaluate(t, profile=True)
