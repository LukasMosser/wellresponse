"""Small numerical experiments for SPE 71574 and SPE 102575, with NumPy.

Run: python verify_deconvolution.py   (or: uv run --with numpy verify_deconvolution.py)
Add --runs 100 to repeat the noisy test with 100 deterministic random seeds.
This educational solver uses 2008 Eq. 8, equal log spacing, adjustable nonzero
rates and a free initial pressure. It is not the original authors' software.
No input files, network access or proprietary data are needed.
"""
import argparse
import numpy as np


def exprel(x):
    """Integral of exp(s*x) for 0 <= s <= 1, including the flat limit."""
    x = np.asarray(x, dtype=float)
    return np.divide(np.expm1(x), x, out=np.ones_like(x), where=(x != 0))


def step(lag, grid, z):
    """Unit-rate pressure drop. Integrate a linear z(log time) exactly."""
    lag = np.asarray(lag, dtype=float)
    if np.any(lag > grid[-1]):
        raise ValueError("Increase the last node to cover every positive lag.")
    dz = np.diff(z)
    h = np.diff(np.log(grid))
    d = np.exp(z)
    base = np.r_[d[0], d[0] + np.cumsum(d[:-1] * h * exprel(dz))]
    j = np.clip(np.searchsorted(grid, lag, side="right") - 1, 0, len(grid) - 2)
    u = np.log(np.maximum(lag, grid[0]) / grid[j])
    result = base[j] + d[j] * u * exprel(dz[j] * u / h[j])
    return np.where(lag < grid[0], d[0] * np.maximum(lag, 0.) / grid[0], result)


def design(t, starts, grid, z):
    """Each column is a unit-rate rectangle, with the last one open ended."""
    P = step(t[:, None] - starts, grid, z)
    return np.column_stack((P[:, :-1] - P[:, 1:], P[:, -1]))


def curvature(grid):
    """D and k in the unnormalized 2008 convention, including first slope."""
    h = np.diff(np.log(grid))
    slopes = np.diff(np.eye(len(grid)), axis=0) / h[:, None]
    return np.vstack((slopes[:1], np.diff(slopes, axis=0))), np.eye(len(h))[0]


def checks():
    # Independent exact solutions for storage and a constant radial derivative.
    grid = np.geomspace(0.04, 100., 13)
    u = np.r_[-1., 0., 0.005, grid, np.geomspace(0.01, 98., 301)]
    np.testing.assert_allclose(step(u, grid, np.log(2*grid)), 2*np.maximum(u, 0.),
                               rtol=2e-13)
    radial = np.where(u <= grid[0], np.maximum(u, 0.)/grid[0],
                      1 + np.log(np.maximum(u, grid[0])/grid[0]))
    np.testing.assert_allclose(step(u, grid, np.zeros_like(grid)), radial, rtol=2e-13)
    np.testing.assert_allclose(exprel([-1e-12, 0., 1e-12]),
                               [1-5e-13, 1, 1+5e-13], rtol=1e-15)

    # Unit-height log-time cell [0,1], clipped to [0,1/4]. Test A-5.
    def partial(a, b):
        return np.exp(a) * 0.25 * exprel(0.25 * (b-a))
    eps = 1e-5
    fd = np.array([partial(eps, 0.) - partial(-eps, 0.),
                   partial(0., eps) - partial(0., -eps)]) / (2*eps)
    np.testing.assert_allclose(fd, [7/32, 1/32], atol=2e-11, rtol=0)
    print("Clipped cell, left and right sensitivities:", fd)

    # Independent quadrature on a nonuniform grid for all clipped cells.
    rng = np.random.default_rng(103)
    knots = np.array([0.01, 0.07, 0.21, 2., 15., 23., 100.])
    z = rng.normal(size=len(knots))
    z[2] = z[1] + 1e-12
    x, w = np.polynomial.legendre.leggauss(24)
    def quadrature(lag):
        if lag <= knots[0]:
            return max(lag, 0.) * np.exp(z[0]) / knots[0]
        edges = np.log(np.r_[knots[knots < lag], lag])
        total = np.exp(z[0])
        for a, b in zip(edges, edges[1:]):
            points = (a+b)/2 + x*(b-a)/2
            total += (b-a)/2 * (w @ np.exp(np.interp(points, np.log(knots), z)))
        return total
    expected = np.array([quadrature(t) for t in u])
    np.testing.assert_allclose(step(u, knots, z), expected, rtol=2e-13, atol=1e-14)
    print("Largest absolute difference vs split quadrature:", max(abs(step(u, knots, z)-expected)))
    t = np.array([0., 0.05, 3., 3.01, 5., 16., 99.])
    starts, q = np.array([0., 3., 5.]), np.array([2., 0., -1.])
    C = design(t, starts, knots, z)
    direct = [2*quadrature(s) - 2*quadrature(s-3) - quadrature(s-5) for s in t]
    np.testing.assert_allclose(C @ q, direct, rtol=2e-13, atol=1e-13)
    split = design(t, np.array([0., 1., 3., 5.]), knots, z) @ [2., 2., 0., -1.]
    np.testing.assert_allclose(split, direct, atol=1e-13)
    for scale in [0.25, 1.2, 10.]:
        np.testing.assert_allclose(design(t, starts, knots, z-np.log(scale)) @ (scale*q),
                                   direct, atol=2e-13)
    # Collinear well histories cannot distinguish even reciprocal kernels.
    Q = np.column_stack((q, 2*q))
    H = np.array([[3., 0.5], [0.5, 4.]])
    null = np.array([2., -1.])
    np.testing.assert_allclose(Q @ H, Q @ (H + 0.125*np.outer(null, null)))
    assert np.linalg.matrix_rank(Q) == 1

    D, k = curvature(np.geomspace(2., 200000., 21))
    np.testing.assert_allclose(D @ np.log(np.geomspace(2., 200000., 21)), k, atol=1e-13)
    norm2 = np.sum(D**2)
    np.testing.assert_allclose(norm2, 350.063, atol=0.0005, rtol=0)
    print(f"Onur example ||D||_F^2 = {norm2:.7f}, 424.868/||D||_F^2 = {424.868/norm2:.7f}")


def solve(t, pm, starts, qm, grid, sigma_p, sigma_q, sigma_curv, free):
    """A small variable projection solver. All zero rates here are known shut-ins.

    Use SVD-based least squares for each trial response and central differences
    of the *profiled residual* for damped Gauss-Newton. No parameter bounds.
    Suitable only for these small examples. All times, including t=0, are global.
    """
    D, k = curvature(grid)
    fixed = ~free
    count = int(np.sum(free))
    prior = np.column_stack((np.zeros(count), np.eye(count))) / sigma_q

    def profile(z):
        C = design(t, starts, grid, z)
        A = np.vstack((np.column_stack((np.ones(t.size), -C[:, free])) / sigma_p, prior))
        b = np.r_[(pm + C[:, fixed] @ qm[fixed])/sigma_p, qm[free]/sigma_q]
        v, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        if rank < A.shape[1]:
            raise ValueError("Linear subproblem is rank deficient")
        y = qm.copy()
        y[free] = v[1:]
        return np.r_[A @ v - b, (D @ z - k)/sigma_curv], v[0], y

    # Fit a constant log derivative level with the measured rate history.
    unit = design(t, starts, grid, np.zeros_like(grid)) @ qm
    drop = np.max(pm) - pm
    z = np.full_like(grid, np.log((unit @ drop)/(unit @ unit)))
    eye = np.eye(len(z))
    damping = 1e-2
    for iteration in range(250):
        r, p0, qfit = profile(z)
        delta = 1e-5
        J = np.column_stack([(profile(z+e)[0]-profile(z-e)[0])/(2*delta)
                             for e in delta*eye])
        cost = r @ r
        for _ in range(20):
            dz = np.linalg.lstsq(np.vstack((J, np.sqrt(damping)*eye)),
                                 np.r_[-r, np.zeros_like(z)], rcond=None)[0]
            if np.max(abs(dz)) < 1e-7:
                if np.linalg.norm(J.T @ r, np.inf) > 1e-3*(1+cost):
                    raise RuntimeError("Step stagnated away from stationarity")
                return z, p0, qfit
            if np.max(abs(dz)) <= 4.:
                trial = profile(z + dz)[0]
                if trial @ trial < cost:
                    # A badly misspecified fixed-rate fit may converge slowly.
                    # Check both relative objective change and stationarity.
                    if (cost - trial @ trial < 1e-11*(1+cost)
                            and np.linalg.norm(J.T @ r, np.inf) < 1e-6*(1+cost)):
                        return z, p0, qfit
                    z += dz
                    damping = max(1e-9, damping/4.)
                    break
            damping *= 10
        else:
            raise RuntimeError("No descent")
    raise RuntimeError("Iteration limit")


def truth(t):
    """Manufactured response with storage-like onset and smooth late upturn.
    Independent closed form, not a particular reservoir solution.
    """
    return (0.04*np.log1p(t/0.08) + 0.03*np.log1p(t/30.),
            0.04*t/(t+0.08) + 0.03*t/(t+30.))


def make_history(starts, levels, end, n):
    """Generate pressures by summing exact jumps, independent of step/design."""
    t = np.concatenate([np.r_[s, s+np.geomspace(0.001, 0.99*(b-s), n)]
                        for s, b in zip(starts, np.r_[starts[1:], end])])
    p = np.full_like(t, 3000.)
    for start, jump in zip(starts, np.diff(levels, prepend=0.)):
        p -= jump * truth(np.maximum(t-start, 0.))[0]
    return t, p


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def benchmark(seed=71574, verbose=True):
    starts = np.array([0., 16., 24., 44., 63., 90., 102.])
    rates = np.array([600., 0., 800., 350., 0., 700., 0.])
    t, p = make_history(starts, rates, 144., 40)
    # A second test starts from equilibrium, with known rates and a new schedule.
    st = np.array([0., 9., 39., 70.])
    qt = np.array([450., 900., 0., 500.])
    tt, pt = make_history(st, qt, 110., 50)
    grid = np.geomspace(0.001, 144., 31)
    interior = (grid >= 0.01) & (grid <= 70.)
    _, dtrue = truth(grid)
    # The calibrated case gets extra information: the first rate is exact.
    rng = np.random.default_rng(seed)
    sp, sq, sc = 0.20, 30., 0.12
    pm = p + sp*rng.standard_normal(p.size)
    qm = rates.copy()
    qm[rates != 0] += sq*rng.standard_normal(np.count_nonzero(rates))
    if verbose:
        print(f"Training points {len(t)}, independent points {len(tt)}, scored nodes {sum(interior)}")
        print("Measured rates", qm.round(4))
    scores = []
    for mode in ("Fixed", "Adjusted", "Calibrated"):
        free = (rates != 0) & (mode != "Fixed")
        observed = qm.copy()
        if mode == "Calibrated":
            free[0] = False
            observed[0] = rates[0]
        z, p0, y = solve(t, pm, starts, observed, grid, sp, sq, sc, free)
        fit = p0 - design(t, starts, grid, z) @ y
        prediction = p0 - design(tt, st, grid, z) @ qt
        derivative_error = rms(np.exp(z[interior])/dtrue[interior] - 1.)
        prediction_error = rms(prediction - pt)
        rate_error = rms((y-rates)[rates!=0])
        scores.append([rms(fit-pm), rate_error, 100*derivative_error, prediction_error])
        if verbose:
            print(mode, "rates", y.round(4))
            print(f"  p0 {p0:.5f} psi, training RMS vs noisy pressures {rms(fit-pm):.5f} psi")
            print(f"  flowing rate RMS vs truth {rate_error:.4f} STB/d")
            print(f"  derivative relative RMS {100*derivative_error:.4f}%, new test RMS {prediction_error:.5f} psi")
        assert np.all(y[~free] == observed[~free])
        if seed == 71574 and mode == "Adjusted":
            # Regression check for this seed, not a general accuracy target.
            np.testing.assert_allclose(scores[-1], [0.20252, 24.9815, 3.8653, 4.70457],
                                       rtol=0.001)
    # Negative control. All meters read 20% high and both histories fit exactly
    # if the unit response is reduced by the reciprocal factor.
    biased = np.full_like(t, 3000.)
    for start, jump in zip(starts, np.diff(1.2*rates, prepend=0.)):
        biased -= jump * truth(np.maximum(t-start, 0.))[0]/1.2
    np.testing.assert_allclose(biased, p, rtol=0., atol=2e-12)
    if verbose:
        print(f"Scale control: max pressure change {max(abs(biased-p)):.3g} psi, derivative bias {100*(1/1.2-1):.3f}%")
    return np.array(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1, help="number of noise realizations")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("use at least one run")
    checks()
    results = [benchmark(71574+i, verbose=(i == 0)) for i in range(args.runs)]
    if args.runs > 1:
        print(f"Across {len(results)} runs, seeds 71574 through {71573+len(results)}")
        print("Rows: fixed, adjusted, calibrated. Columns: fit psi, q STB/d, derivative %, new test psi")
        for percentile in (50, 95):
            print(f"p{percentile}", np.percentile(results, percentile, axis=0), sep="\n")
