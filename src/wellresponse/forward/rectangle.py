"""Image-well solution for a closed rectangle in a homogeneous plane."""

from dataclasses import dataclass

import numpy as np
from scipy.special import exp1

from .analytic import _positive, _time
from .laplace import RadialWell


@dataclass(frozen=True)
class ClosedRectangle:
    """One receiver-source response in a sealed rectangle.

    Lengths share a unit, diffusivity uses length squared per time, and
    scale is the pressure per rate multiplier for dimensionless drawdown.
    The origin is the lower left corner. At a well, the direct image uses
    the finite-radius RadialWell response. All other terms use line sources.
    Storage and skin affect only the direct self term. This approximation
    requires that storage has died out before appreciable interference.
    """

    size: tuple[float, float]
    source: tuple[float, float]
    receiver: tuple[float, float]
    radius: float = 1.0
    diffusivity: float = 1.0
    scale: float = 1.0
    storage: float = 0.0  # dimensionless C_D
    skin: float = 0.0

    def __post_init__(self):
        _positive(radius=self.radius, diffusivity=self.diffusivity, scale=self.scale)
        geom = np.asarray([self.size, self.source, self.receiver], float)
        if geom.shape != (3, 2) or not np.isfinite(geom).all():
            raise ValueError("size, source and receiver must each contain two finite coordinates")
        if np.any(geom[1:] <= self.radius) or np.any(geom[1:] >= geom[0] - self.radius):
            raise ValueError("both well circles must lie inside the rectangle")
        dist = np.linalg.norm(geom[1] - geom[2])
        if 0 < dist <= 2 * self.radius:
            raise ValueError("distinct wells must not overlap")
        if dist and (self.skin or self.storage):
            raise ValueError("storage and skin are available only on a self response")
        RadialWell(self.storage, self.skin)

    @staticmethod
    def _squares(length, source, receiver, reach):
        # Image families at 2mL + xs and 2mL - xs. Use a symmetric
        # distance for numerical reciprocity of the first family.
        n = int(np.ceil(reach / (2 * length))) + 1
        if n > 100000:
            raise ValueError("too many images for this lag and reservoir size")
        offset = 2 * length * np.arange(-n, n + 1, dtype=float)
        x = np.r_[offset + abs(receiver - source), offset + receiver + source]
        return x[np.abs(x) <= reach] ** 2

    def _evaluate(self, t, derivative):
        t = _time(t)
        tau = self.diffusivity * t.ravel()
        result = np.zeros_like(tau)
        nz = np.flatnonzero(tau > 0)
        # Work in bands so early lags need very few images. Omit Gaussian
        # tails with r²/(4 alpha t) > 42. Avoid exp1 at a zero self distance.
        bands = np.floor(np.log2(tau[nz]) / 2)
        for band in np.unique(bands):
            where = nz[bands == band]
            limit = 4 * 42 * np.max(tau[where])
            dx, dy = [
                self._squares(L, a, b, np.sqrt(limit))
                for L, a, b in zip(self.size, self.source, self.receiver)
            ]
            if dx.size * dy.size > 2_000_000:
                raise ValueError("too many images for this lag and reservoir size")
            r2 = (dx[:, None] + dy).ravel()
            r2 = r2[(r2 > 0) & (r2 <= limit)]
            if not r2.size:
                continue
            block = max(1, 300000 // len(r2))
            for start in range(0, len(where), block):
                ix = where[start : start + block]
                u = r2 / (4 * tau[ix, None])
                result[ix] = 0.5 * np.sum(np.exp(-u) if derivative else exp1(u), axis=1)
        if np.array_equal(self.source, self.receiver):
            own = RadialWell(self.storage, self.skin)
            fn = own.derivative if derivative else own.step
            result += fn(tau / self.radius**2)
        return self.scale * result.reshape(t.shape)

    def step(self, t):
        return self._evaluate(t, False)

    def derivative(self, t):
        return self._evaluate(t, True)
