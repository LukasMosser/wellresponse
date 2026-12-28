"""Laplace-space well models and two independent numerical inversions.

The real-axis calculation follows Lukas Mosser's Imperial assignments 2
and 3. The contour inversion uses the fixed Talbot rule of Abate and Valko.
Both operate on transforms of unit *step* responses.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import factorial

import numpy as np
from scipy.special import kve

from .analytic import _positive, _time


def stehfest_weights(order=10):
    """Gaver-Stehfest weights, accumulated as exact rationals before conversion."""
    if not isinstance(order, (int, np.integer)) or order % 2 or not 2 <= order <= 18:
        raise ValueError("Stehfest order must be an even integer from 2 to 18")
    m = int(order) // 2
    result = []
    for i in range(1, 2 * m + 1):
        v = sum(
            Fraction(
                k**m * factorial(2 * k),
                factorial(m - k)
                * factorial(k)
                * factorial(k - 1)
                * factorial(i - k)
                * factorial(2 * k - i),
            )
            for k in range((i + 1) // 2, min(i, m) + 1)
        )
        result.append((-1) ** (i + m) * v)
    return np.asarray(result, float)


@lru_cache(maxsize=32)
def _rule(method, order):
    if method == "stehfest":
        v = stehfest_weights(order)
        return np.log(2.0) * np.arange(1, len(v) + 1), np.log(2.0) * v
    if method != "talbot":
        raise ValueError("method must be 'talbot' or 'stehfest'")
    if not isinstance(order, (int, np.integer)) or not 8 <= order <= 36:
        raise ValueError("fixed Talbot order must be an integer between 8 and 36")
    theta = np.arange(1, order) * np.pi / order
    cot = 1 / np.tan(theta)
    r = 2 * order / 5
    delta = np.r_[r, r * theta * (cot + 1j)]
    weight = 0.4 * np.exp(delta) * np.r_[0.5, 1 + 1j * (theta * (1 + cot**2) - cot)]
    return delta, weight


def invert_laplace(transform, t, *, method="talbot", order=None, derivative=False):
    """Invert a vectorized transform for t>0. Nonpositive times return zero.

    derivative=True returns t*P'(t) by inverting s*F(s) and multiplying
    by t. If P jumps at startup the zero-time impulse is excluded.
    The transform must accept complex arrays for the contour method.
    """
    if order is None:
        order = 10 if method == "stehfest" else 22
    nodes, weights = _rule(method, order)
    times = _time(t)
    out = np.zeros(times.size)
    positions = np.flatnonzero(times)
    for off in range(0, len(positions), 4096):
        ix = positions[off : off + 4096]
        window = times.ravel()[ix]
        s = nodes[None, :] / window[:, None]
        vals = transform(s)
        mult = nodes * weights if derivative else weights
        out[ix] = np.sum((vals * mult).real, axis=1) / window
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite transform inversion, check parameters and lag range")
    return out.reshape(times.shape)


class _LaplaceModel:
    def step(self, t):
        return invert_laplace(self.transform, t, method=self.method, order=self.order)

    def derivative(self, t):
        return invert_laplace(
            self.transform, t, method=self.method, order=self.order, derivative=True
        )


@dataclass(frozen=True)
class RadialWell(_LaplaceModel):
    """Unit-radius well with storage and skin in a homogeneous or dual continuum.

    Use 0 < omega < 1 and exchange > 0 for Warren-Root pseudosteady
    transfer. Time uses total storage. An optional sealing fault adds a
    line-source image at twice fault_distance inside the storage feedback.
    This last operation is a small-well approximation.
    """

    storage: float = 0.0
    skin: float = 0.0
    omega: float = 1.0
    exchange: float = 0.0
    fault_distance: float | None = None
    method: str = "talbot"
    order: int | None = None

    def __post_init__(self):
        if not np.isfinite([self.storage, self.skin, self.omega, self.exchange]).all():
            raise ValueError("well parameters must be finite")
        if min(self.storage, self.skin, self.exchange) < 0 or not 0 < self.omega <= 1:
            raise ValueError("storage, skin and exchange must be nonnegative and 0 < omega <= 1")
        if self.omega < 1 and self.exchange == 0:
            raise ValueError("dual porosity requires positive exchange")
        if self.fault_distance is not None and (
            not np.isfinite(self.fault_distance) or self.fault_distance <= 1
        ):
            raise ValueError("fault_distance must exceed the well radius")

    def transform(self, s):
        s = np.asarray(s)
        m = 1 - self.omega
        f = 1.0 if m == 0 else self.omega + m * self.exchange / (self.exchange + m * s)
        u = np.sqrt(s * f)
        # Scaled Bessel functions cancel the exp(-u) that underflows in K0/K1.
        impedance = kve(0, u) / (u * kve(1, u)) + self.skin
        if self.fault_distance is not None:
            # At early times the Talbot contour reaches large complex arguments.
            # Evaluate K0 in scaled form first to avoid NaNs near underflow.
            image = 2 * self.fault_distance * u
            impedance = impedance + kve(0, image) * np.exp(-image)
        return impedance / (s * (1.0 + s * self.storage * impedance))


@dataclass(frozen=True)
class GringartenApproximation(_LaplaceModel):
    """Assignment 3 log approximation for tD/CD. Compare only in its valid range.

    The positive-real approximation is restricted to Stehfest sampling where
    the approximate impedance is positive. Use RadialWell at short times.
    """

    cd_exp_2skin: float = 1.0e4
    order: int = 10
    method: str = "stehfest"

    def __post_init__(self):
        _positive(cd_exp_2skin=self.cd_exp_2skin)
        if self.method != "stehfest":
            raise ValueError(
                "the notebook approximation only supports real-axis Stehfest inversion"
            )

    def _impedance(self, s):
        # Retain the rounded Euler constant factor from the notebook.
        impedance = np.log(2 / (1.781 * np.sqrt(s / self.cd_exp_2skin)))
        if (impedance <= 0).any():
            raise ValueError("outside the log approximation domain, use RadialWell")
        return impedance

    def transform(self, s):
        s = np.asarray(s)
        impedance = self._impedance(s)
        return impedance / (s * (1 + s * impedance))

    def derivative(self, t):
        """Differentiate the finite Stehfest sum on the notebook's time axis.

        For G=s*F=Z/(1+sZ), dG/dln(t) = -s*dG/ds at each node.
        Inverting s*F directly does not differentiate the approximate sum.
        """

        def log_transform(s):
            z = self._impedance(s)
            return (0.5 + s * z**2) / (s * (1 + s * z) ** 2)

        return invert_laplace(log_transform, t, method=self.method, order=self.order)


@dataclass(frozen=True)
class BilinearFracture(_LaplaceModel):
    """Finite-length fracture with one-dimensional matrix leakoff.

    In Laplace space each wing solves p'' = a² p with sealed tip and
    -p'(0)=pi/F. This reduced Cartesian model crosses from a quarter
    slope to a half slope. It has no late pseudoradial regime.
    """

    conductivity: float = 1.0
    method: str = "talbot"
    order: int | None = None

    def __post_init__(self):
        _positive(conductivity=self.conductivity)

    def transform(self, s):
        a = np.sqrt(2 * np.sqrt(s) / self.conductivity)
        # For Re(a) > 20, |tanh(a) - 1| < 9e-18. Some complex math
        # libraries overflow at much larger inputs despite this finite limit.
        tangent = np.tanh(np.where(a.real > 20, 20.0, a))
        return np.pi / (s * self.conductivity * a * tangent)
