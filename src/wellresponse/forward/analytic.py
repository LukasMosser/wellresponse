"""Analytic causal Green functions. All inputs are dimensionless."""

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, exp1


def _positive(**kwargs):
    for key, val in kwargs.items():
        if not np.isscalar(val) or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{key} must be finite and positive")


def _time(t):
    if np.iscomplexobj(t):
        raise ValueError("times must be real")
    t = np.asarray(t, float)
    if not np.isfinite(t).all():
        raise ValueError("times must be finite")
    return np.maximum(t, 0.0)


def _argument(radius, t):
    return np.divide(0.25 * radius**2, t, out=np.full_like(t, np.inf), where=t > 0)


@dataclass(frozen=True)
class LineSource:
    """Infinite, homogeneous plane. Radius is strictly positive."""

    radius: float = 1.0
    scale: float = 1.0

    def __post_init__(self):
        _positive(radius=self.radius, scale=self.scale)

    def step(self, t):
        return self.scale * 0.5 * exp1(_argument(self.radius, _time(t)))

    def derivative(self, t):
        return self.scale * 0.5 * np.exp(-_argument(self.radius, _time(t)))


@dataclass(frozen=True)
class PlaneBoundary:
    """Line-source well with an image across one straight boundary.

    The well pressure is sampled at radius and its image at twice the
    perpendicular well-to-plane distance, in the small-well approximation.
    """

    distance: float
    boundary: str = "sealed"
    radius: float = 1.0
    scale: float = 1.0

    def __post_init__(self):
        _positive(distance=self.distance, radius=self.radius, scale=self.scale)
        if self.distance <= self.radius or self.boundary not in ("sealed", "constant_pressure"):
            raise ValueError("use distance > radius and 'sealed' or 'constant_pressure'")

    def _value(self, t, derivative):
        t = _time(t)
        x = _argument(self.radius, t)
        y = _argument(2 * self.distance, t)
        if self.boundary == "sealed":
            return (
                self.scale
                * 0.5
                * ((np.exp(-x) + np.exp(-y)) if derivative else (exp1(x) + exp1(y)))
            )
        if derivative:
            # Avoid subtracting exponentials close to 1 at late times.
            u = _argument(np.sqrt(4 * self.distance**2 - self.radius**2), t)
            return -self.scale * 0.5 * np.exp(-x) * np.expm1(-u)
        return self.scale * 0.5 * (exp1(x) - exp1(y))

    def step(self, t):
        return self._value(t, False)

    def derivative(self, t):
        return self._value(t, True)


@dataclass(frozen=True)
class ParallelFaults:
    """Two parallel sealing planes, at distances left and right from the well."""

    left: float
    right: float
    radius: float = 1.0
    scale: float = 1.0

    def __post_init__(self):
        _positive(left=self.left, right=self.right, radius=self.radius, scale=self.scale)
        if min(self.left, self.right) <= self.radius:
            raise ValueError("faults must lie outside the well")

    def _value(self, t, derivative):
        t = _time(t)
        L = self.left + self.right
        # The closest omitted image is > 7 diffusion lengths away.
        n = 1 + int(np.ceil(np.sqrt(49 * t.max(initial=0.0)) / L))
        if n > 10000:
            raise ValueError("too many images for this time range and channel width")

        def evaluate(radius):
            x = _argument(radius, t)
            return np.exp(-x) if derivative else exp1(x)

        result = evaluate(self.radius)
        for i in range(n):
            result = result + evaluate(2 * (self.left + i * L)) + evaluate(2 * (self.right + i * L))
            result = result + 2 * evaluate(2 * (i + 1) * L)
        return result * self.scale * 0.5

    def step(self, t):
        return self._value(t, False)

    def derivative(self, t):
        return self._value(t, True)


@dataclass(frozen=True)
class UniformFluxFracture:
    """Center pressure of a uniform line segment of length twice half_length."""

    half_length: float = 1.0
    scale: float = 1.0

    def __post_init__(self):
        _positive(half_length=self.half_length, scale=self.scale)

    def step(self, t):
        return self.scale * 0.5 * exp1(_argument(self.half_length, _time(t))) + 2 * self.derivative(
            t
        )

    def derivative(self, t):
        t = _time(t)
        return (
            0.5
            * self.scale
            * np.sqrt(np.pi * t)
            / self.half_length
            * erf(np.sqrt(_argument(self.half_length, t)))
        )
