"""Exact instantaneous and finite-window responses, including delayed interference."""

import numpy as np

from .kernel import step, step_jacobian


def _adjust_first(value, early, exact, offset, jac):
    # Below the first knot, subtracting the linear storage continuation
    # can erase a steep power law entirely. Set its value directly.
    first = value[..., 0] if jac else value
    adjusted = np.where(early, exact, first + offset)
    if jac:
        value[..., 0] = adjusted
        return value
    return adjusted


def _point(t, grid, z, power, jac):
    evaluate = step_jacobian if jac else step
    value = evaluate(t, grid, z)
    if power == 1:
        return value
    # Continue dP/d(ln t) as d_0 (t/t_0)^power. Only node zero changes.
    f = np.clip(t, 0, grid[0]) / grid[0]
    d0 = np.exp(z[0])
    return _adjust_first(value, t <= grid[0], d0 * f**power / power, d0 * (1 / power - 1), jac)


def _area(t, grid, z, power, jac):
    # Integral_0^t P(u) du = t P(t) - integral_0^t exp(z(ln u)) du.
    # Multiplication by u in log coordinates adds ln(grid) to the nodes.
    evaluate = step_jacobian if jac else step
    u = np.maximum(t, 0.0)
    response = _point(u, grid, z, power, jac)
    moment = evaluate(u, grid, z + np.log(grid))
    area = (u[..., None] if jac else u) * response - moment
    # The early area is u P(u)/(power+1). Later, replace the moment's
    # first interval contribution g0*d0 with g0*d0/(power+1).
    first = response[..., 0] if jac else response
    offset = grid[0] * np.exp(z[0]) * (1 - 1 / (power + 1))
    return _adjust_first(area, u <= grid[0], u * first / (power + 1), offset, jac)


def _response(lag, grid, z, duration, power, jac=False):
    if duration == 0:
        return _point(lag, grid, z, power, jac)
    return (_area(lag, grid, z, power, jac) - _area(lag - duration, grid, z, power, jac)) / duration


def averaged_step(lag, grid, z, duration, *, power=1.0):
    """Mean unit-rate drawdown on [lag-duration, lag], with zero before startup.

    A zero duration selects the instantaneous response. Power is the log-log
    slope of the pressure derivative before the first node, normally 1 for
    self responses. A value greater than 1 delays the interference response.
    """
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    if not np.isfinite(power) or power <= 0:
        raise ValueError("power must be finite and positive")
    return _response(
        np.asarray(lag, float), np.asarray(grid, float), np.asarray(z, float), duration, power
    )
