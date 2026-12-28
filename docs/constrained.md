# Constrained multiwell deconvolution

[Worked notebook](../examples/constrained-multiwell.ipynb) · [Reproduction script](../examples/constrained_three_wells.py) · [Method source](https://doi.org/10.25560/97021) · [All results](../results/constrained_holdout.csv)

[Run this example from CSVs](run.md) or read the [arrival analysis](arrival.md). Continuous threshold crossings refine the sampled comparison below to 1,412 h in the full fit and 2,632 h in the simulator.

Version 0.5 added [an explicit slope-change interpretation](cumming.md), pair-specific grids and `initial="plateau"`. Version 0.6 adds the [2014 and 2019 paper equations](cumming-papers.md). The results on this page retain the baseline settings.

**Well 1 to well 3 is partially recovered.** In the independently simulated three-well test, the earlier bounded fit missed almost the entire interference response. The constrained fit recovers much of the late derivative. It predicts the drawdown too early. It misses the original 5% cutoffs on this pair.

![A one-source test after fitting the three simultaneous histories](constrained-recovery.png)

The curves use 1,000 STB/day at well 1, all other rates zero and a fresh equilibrium start. The reference simulation predicts 91.26 psi of final drawdown at well 3. All fits below are scored on the **same 201 log-spaced lags from 0.001 to 13,400 hours**. No simulated pressure from the isolated run enters the optimization.

| Fit | Final drop at well 3 | Drawdown error | Derivative error |
|---|---:|---:|---:|
| [Previous 24-node bounded fit](three-wells.md) | 0.15 psi¹ | 99.79% | 99.90% |
| New grids and smoothing, shape penalties off | 0.63 psi | 99.55% | 98.94% |
| Slopes and crossings, common late line off | <0.01 psi | 100.00% | 100.00% |
| **All constraints, full history** | **98.34 psi** | **20.68%** | **8.88%** |
| All constraints, buildup pressures only | 120.34 psi | 59.05% | 19.98% |
| Full history, crossing penalty off | 90.66 psi | 14.37% | 13.02% |
| Full history, default interference smoothing of 0.001 | 105.21 psi | 23.90% | 9.74% |

¹ The earlier fit used different grids and smoothing. The second row isolates the effect of all shape penalties under the new settings. Each error is the Euclidean norm of the error divided by the norm of the matching reference drawdown or derivative. A nearly correct endpoint can hide large errors along the curve. For example, in the full constrained result the first sampled drop at or above 1 psi occurs at 1,462 h, versus 2,819 h in the reference. The reported times are limited by the sampling grid.

The common line matters because every connected pair eventually shares reservoir depletion. Imposing it supplies information about connectivity. **This test cannot establish an unknown connection from pressure data alone.** The full constrained fit gives a joint pressure RMSE of 0.117 psi and an isolated 1–3 RMSE of 2.52 psi. Its pressure Jacobian has numerical rank 163 of 192, including columns for extrapolated nodes that the measured data cannot constrain. A rank calculation includes pressure rows only, deliberately excluding all prior rows.

## Reproduce a single fit

From the project root, install with `uv sync --locked --all-extras`. The following example uses the independently simulated data and reproduces the full-history row. The numbers with units are specific to this case.

```python
import numpy as np
from wellresponse import MultiwellConstraints, fit_multiwell
from examples.imperial_three_wells import experiment

t, p, starts, rates = experiment()
end = t[-1] - starts[0]
tail = [17_000.0, 100 * end]
main = np.r_[np.geomspace(0.001, end, 30), tail]
cross = np.r_[np.geomspace(1.0, end, 30), tail]

shape = MultiwellConstraints(
    interference_grid=cross,
    interference_smoothness=0.01,
    late_start=17_000.0,
    late_slope=1.0,
    weight=0.001,
)
fit = fit_multiwell(
    t, p, starts, rates, main,
    p0=5_000.0,
    reciprocal=True,
    interference_power=20.0,
    pressure_weight=1_000 / np.nansum((5_000 - p)**2, axis=0),
    smoothness=0.001,
    constraints=shape,
    ftol=1e-8,
    max_nfev=500,
)

lag = np.geomspace(0.001, end, 201)
p3 = fit.predict(lag, [0.0], [[1_000.0, 0.0, 0.0]])[:, 2]
d31 = fit.derivative_at(lag, 2, 0)
print(5_000.0 - p3[-1], fit.terms, fit.warnings)
```

Use `fit.grid_for(i, j)` to locate the knots of `fit.derivative[i, j]` and `fit.unit_pressure[i, j]`. Receiver index $i$ comes first, source index $j$ second, both starting at zero. Use `derivative_at` between knots and during startup. Directly interpolating the cross response on `fit.grid` would incorrectly use the self lags. A new rate schedule passed to `predict` replaces the full history.

For this constrained mode, put one gauge per well in the same order as the rate columns. Fit one fully connected group at a time. Missing pressure readings may be NaN. Keep the complete rate history. Use the ordinary [multiwell mode](method.md) for passive gauges, a specified mask of disconnected pairs or nonreciprocal responses. Apply these assumptions only when rates, pressure units and well physics justify them.

## From equations to code

The implementation follows the Cumming and colleagues method described by Kambiz Razminia in [*Developing a Practical Workflow for the Application of Multiwell Deconvolution*](https://doi.org/10.25560/97021). The references below use printed page numbers. The thesis describes the objective and physical restrictions but leaves the detailed function $\psi$ in Eq. A.44 unspecified. This is an independent open implementation. Exact agreement with the Imperial software has not been established.

| Read in order | What to look for | Thesis reference |
|---|---|---|
| [`kernel.py`](../src/wellresponse/kernel.py) | `_cell` integrates a segment of the log derivative. `step_jacobian` differentiates those integrals. | pp. 197–199, A.18–A.27 |
| [`response.py`](../src/wellresponse/response.py) | `_point` handles time before the first node, including a steep early interference slope. | p. 198, footnote 8 and Table 3.1 |
| [`solver.py`](../src/wellresponse/solver.py) | `_links` assigns one index per reciprocal pair. `_Profile._linear_system` and `evaluate` combine pressures, shared rates and datums. | pp. 202–203, A.40–A.43 |
| [`constraints.py`](../src/wellresponse/constraints.py) | `ShapePenalty` constructs the slope, crossing and convergence residuals and the exact Jacobian of each active piece. | pp. 29–30, Fig. 2.1, Eq. 2.5 and p. 203, A.44 |
| [`constrained_three_wells.py`](../examples/constrained_three_wells.py) | `recover` states the weights and grid. `buildup_pressures` selects readings without dropping earlier rates. | Table 3.1, pp. 62–68, Figs. 3.32–3.37 |
| [`three_well_recovery.py`](../examples/three_well_recovery.py) | `holdouts` tests one source at a time against the [independent forward model](three-wells.md). | Package verification experiment |

### 1. Represent each response once

$U_{ij}$ is the unit-step drawdown at receiver $i$ from source $j$. Write $x=\ln t$, $D=dU/dx$ and $z=\ln D$. Interpolate $z$ linearly between adjacent nodes in $x$. For $0<t<t_1$ use

$$
D(t)=e^{z_1}(t/t_1)^a,\qquad U(t)=D(t)/a.
$$

Self curves use $a=1$. The default for constrained interference is $a=20$, compared with 2 in the ordinary solver. A steep power can make $U$ extremely small. The code computes this expression directly to avoid cancellation. Both signals vanish at nonpositive lag. Given rate jumps, the pressure is

$$
\widehat p_i(t)=\widehat p_{0i}
-\sum_j\sum_m(\widehat q_{mj}-\widehat q_{m-1,j}) U_{ij}(t-s_m).
$$

A positive rate denotes production. Reciprocity sets $z_{ij}=z_{ji}$ by sharing the unknown vector. Three wells therefore use six curves. No penalty is needed for reciprocity.

### 2. Fit pressures, optional rate corrections and optional initial pressures

With $W$ denoting weights on **squared** errors, we minimize

$$
\sum_{i,k} W^p_{ki}(\widehat p_i(t_k)-p_i(t_k))^2
+\sum_{m,j}W^q_{mj}(\widehat q_{mj}-q_{mj})^2
+\sum_i W^0_i(\widehat p_{0i}-p_{0i})^2
+\sum_{i,j}\lambda_{ij}\|\kappa(z_{ij})\|_2^2
+\gamma\|\psi(z)\|_2^2 .
$$

Only measured pressures and estimable quantities contribute. Weights are square-rooted when forming residual vectors. For a given $z$, rate and datum corrections are linear and are solved by thin QR. The nonlinear solver receives the profiled residual and its [analytic derivative](method.md). For example, with a measured initial pressure of 5,000 psi and standard deviation 2 psi, `p0=5000, p0_weight=0.25` applies the corresponding inverse variance when other weights are on the same statistical scale. A known datum defaults to fixed. A NaN datum is free with no prior. Finite positive `rate_weight` allows nonzero rates to move, while measured zeros remain fixed.

### 3. Smooth the response and penalize violations

In constrained mode, a segment has slope $b_k=(z_{k+1}-z_k)/(x_{k+1}-x_k)$. Following the angle description on p. 199, use $\kappa_k=\arctan b_k-\arctan b_{k-1}$ with the startup slope $a$ preceding the first finite segment. Ordered pairs in A.43 count each cross curve twice. The earlier solver retains its previous slope-change and first-slope penalties.

The optional `MultiwellConstraints(curvature="normalized_slope", ...)` uses $\kappa_k=(b_k-b_{k-1})/\|D\|_F$ on each curve, including the startup comparison. The matrix $D$ is returned by `penalty(grid, "curvature")` and includes the row for the first segment. This is an experimental interpretation of the [figure measurements](thesis-curves.md). All baseline values on this page retain `curvature="angle"`.

Let $[v]_+=\max(v,0)$. Our explicit choices for $\psi$ are as follows.

* **Slopes.** For each self segment use $[b-1]_+$ and $[-1-b]_+$. For each interference segment use $[-b]_+$. A flat cross segment is permitted as the limiting case of a positive slope.
* **Crossings.** For each distinct pair use $[z_{ij}-z_{ii}]_+$ and $[z_{ij}-z_{jj}]_+$ on the union of knots in the common lag range. The difference is linear between consecutive union knots. A soft penalty allows small physical crossings, including the [1–2 crossing in this reservoir](three-wells.md).
* **Late convergence.** For every distinct response, interpolate at `late_start` and take every later knot. Form $v=z-b_\mathrm{late}\ln(t/t_\mathrm{start})$. Subtract the mean across all these values. This fits the common intercept analytically. A slope of 1 models closed depletion. A slope of 0 models a shared plateau. Omit `late_start` to omit this term.

Each inequality contributes zero while satisfied. At exact equality the Jacobian uses the feasible side. The angle derivative is $1/(1+b^2)$ times the slope derivative. The common-line derivative uses the same centering as its residual. Set `weight=0` to remove all three shape terms while retaining both grids and the angle penalty. Passing `constraints=None` returns to the ordinary solver.

## What was specified and what we chose

* **Reported.** Table 3.1 gives 30 nodes, first lags 0.001 and 1 h, early slopes 1 and 20, pressure weight 1,000, smoothing 0.001, constraint weight 0.001, fixed rates and datums, and reciprocity. The oil case on p. 65 extends two log cycles, starts convergence at 17,000 h and raises interference smoothing to 0.01. The example uses buildup pressures.
* **Reconstructed.** We use 30 log-spaced nodes through 13,400 h plus a knot at 17,000 h and an endpoint at 1,340,000 h. Measured-range spacing is consistent with Fig. 3.37. A shared end for all gauges and the two extra knots are implementation choices. We use the [same synthetic data](three-wells.md) as v0.2. The original pressure samples, interval mask, fluid properties and source code were unavailable. Our 313 buildup readings are a subset of the same 1,156 observations. The mask assigns observations exactly at changes to the preceding period and excludes idle time before first production.
* **Scaling.** We use $W^p_i=1000/\sum_k(p_{0i}-p_i(t_k))^2$ over each gauge’s available readings. Fig. 3.36 suggests some scaling, but does not establish this formula. The public solver applies the weights it receives literally. Both script runs using an unscaled weight of 1,000 on raw psi errors exhausted 500 evaluations. [Diagnostics including these failures](../results/constrained_diagnostics.csv).
* **Optimization.** Starting derivative levels come from the observed pressure and the rate history’s response to a flat unit derivative. Each cross amplitude starts at one tenth of its scale. A trust-region solver uses numerical log bounds of ±70, relative cost tolerance $10^{-8}$ and up to 500 function evaluations. The thesis lists 50 iterations and a 0.01 convergence threshold without defining an equivalent stopping test. We observed 103 and 107 evaluations in the full and buildup fits. These are different optimizer conventions.
* **Scope.** The example was already available during development. This is a reproducible regression and physics check. A blinded validation would require unseen cases. We compared scaling and smoothing choices during development. The reported primary configuration uses the three published shape conditions and the oil-case smoothing factors. We made no change to the simulator, production schedule or validation horizon to improve the scores.

## Verification and limits

The 5% cutoff from the earlier suite is useful for comparison. The full-history fit clears it on pressure for five of six distinct pairs and derivative for four of six.

| Receiver–source pair | Isolated pressure error | Derivative error |
|---|---:|---:|
| 1–1 | 2.95% | 7.50% |
| 1–2 | 0.65% | 1.82% |
| 1–3 | 20.68% | 8.88% |
| 2–2 | 0.49% | 1.91% |
| 2–3 | 2.42% | 2.92% |
| 3–3 | 1.70% | 4.38% |

The full [score table](../results/constrained_holdout.csv), [curves](../results/constrained_curves.csv) and [diagnostics](../results/constrained_diagnostics.csv) separate training quality, recovery and solver failures. Numerical stopping points can vary with the linear algebra backend.

Run `uv run --locked pytest -q`. [Analytic tests](../tests/test_constraints.py) compare directional finite differences of the entire profiled residual with the Jacobian, including active hinges, gaps and priors. [Independent integration tests](../tests/test_constrained_api.py) rebuild the objective, integrate individual rate pulses and solve the linear subproblem separately. [Benchmark tests](../tests/test_constrained_benchmark.py) recover a known tank response to numerical precision and check the original well 1–3 case against loose regression limits. Those limits detect code regressions. They are separate from the 5% scientific comparison.
