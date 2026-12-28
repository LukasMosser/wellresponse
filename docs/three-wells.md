# A three-well test with independently known responses

This page preserves the original v0.2 benchmark. See the [constrained solver comparison](constrained.md) for the same experiment with separate grids and shape penalties.

**The joint fit can hide a missing connection.** The bounded 24-node fit matched 1,156 noiseless pressure readings with 0.0388 psi RMS error. When well 1 produced alone, the same fit predicted almost no drawdown at well 3. The simulated drawdown at the end was about 91 psi. The normalized RMS prediction error for that pair was 99.79%.

![Simultaneous pressure residuals and the missing response at well 3](three-wells-holdout.png)

## Reproduction

```sh
uv run --locked python examples/imperial_three_wells.py
uv run --locked python examples/three_well_recovery.py
uv run --locked pytest -q tests/test_rectangle.py
```

[Combined rate schedule](../results/three_wells_schedule.csv) · [Synthetic pressures](../results/three_wells_pressure.csv) · [Unit steps](../results/three_wells_step.csv) · [Derivatives](../results/three_wells_derivative.csv) · [Fit and holdout scores](../results/three_wells_holdout.csv) · [Bounded joint fit](../results/three_wells_fitted.csv) · [One source at a time](../results/three_wells_isolated.csv)

The [open Imperial thesis by Kambiz Razminia](https://doi.org/10.25560/97021) gives the geometry and measured quantities for the synthetic example in section 3.2.1. We inferred rate changes from Fig. 3.32, rounded to whole hours and STB/day. See [the source table, paper search and independent cosine calculation](multiwell-literature.md). All pressures here are newly simulated. The sampling grid, viscosity and formation volume factor are our assumptions. No source plot, simulator input deck or original pressure measurements are included.

## Forward experiment

The [script](../examples/imperial_three_wells.py) shifts the lower left corner to $(0,0)$. The rectangle measures 35,000 by 2,500 ft. The wells are at $(29000,2000)$, $(19000,1300)$ and $(1000,600)$ ft, with skin 2, 0 and 5. All three have radius 0.354 ft and storage 0.01 reservoir bbl/psi. The homogeneous formation has $k=200$ mD, thickness 100 ft, porosity 0.20 and total compressibility $10^{-5}$ psi$^{-1}$. Initial pressure is 5,000 psia. Assume $\mu=1$ cP and $B=1$ reservoir bbl/STB. These are consistent with the plotted slopes to plotting precision.

For time in hours and rate in STB/day, take $\alpha=0.0002637k/(\phi\mu c_t)=26370$ ft²/h and $A=141.2\mu B/(kh)=0.00706$ psi per STB/day. Matching the initial storage slope $B/(24C)$ gives $C_D=24 C A\alpha/(B r_w^2)=356.55$.

[ClosedRectangle](../src/wellresponse/forward/rectangle.py) models a plane with four impermeable walls. Reflect a source $(x_s,y_s)$ into $(2mL_x\pm x_s, 2nL_y\pm y_s)$ for every integer pair $m,n$. At a given receiver, a source or reflected image at nonzero distance $r$ contributes

$$
U(t)=\tfrac12 A E_1\left(\frac{r^2}{4\alpha t}\right),\qquad
D(t)=\tfrac12 A \exp\left(-\frac{r^2}{4\alpha t}\right).
$$

The code groups lags into bands with a factor of four in time and drops images with $r^2/(4\alpha t_\mathrm{max})>42$ within each band. For a self response only, replace the zero-distance term by [the finite-radius solution with storage and skin](forward.md) at $t_D=\alpha t/r_w^2$. This approximation omits feedback of remote wells and reflected signals on sandface rates. It is suitable for testing a geometry where storage transients are short compared with interference travel times. For persistent storage, close spacing or time-varying properties, a coupled well model would be needed.

The superposition uses the union of 16 rate periods. We sample 24 logarithmically spaced readings per period with a first lag of 0.001 h, plus the initial time and each well’s final time. After the last reading of each gauge the exported pressure column contains NaN. The independent source responses extend to $10^5$ h for checking late behavior. The inverse comparison ends at 13,400 h.

**Two checks on the forward calculation.** A separate Neumann cosine expansion in the [tests](../tests/test_rectangle.py) agrees with the interference derivatives to $10^{-12}$ absolute at 500, 1,500, 7,000, 10,000 and 100,000 h. All six responses converge to the closed-system material-balance derivative $Bt/(24V_p c_t)$ within 0.01% at 100,000 h. At 7,000 h the image sum gives $D_{12}=0.09823$ and $D_{22}=0.09480$ psi per STB/day. The interference derivative exceeds one self derivative by 3.62%. The independent expansion confirms the crossing. A hard cap $D_{12}\le\min(D_{11},D_{22})$ would remove this feature.

## Inverse experiment

We kept rates and datums fixed, fitted all gauges jointly and shared each reciprocal pair. The [recovery script](../examples/three_well_recovery.py) uses the existing solver with one common grid from 0.001 to 13,400 h, a curvature coefficient of 1 and a cross-well startup power of 2. It uses no prior knowledge of the rectangle or the validation curves. This differs from the extended grids, separate early-time choices and constrained fit described in the thesis.

**Exploratory choices.** A 30-node bounded fit with smoothness 0.01 reached 450 evaluations. Unbounded 30-node trials at 0.01 and 1 also reached the limit. The two runs below used 24 nodes, relative cost tolerance $10^{-7}$ and the same evaluation budget. Both returned estimates. The bounded fit used derivative limits $10^{-12}$ and 10 psi per STB/day. The unbounded fit kept the solver’s positive parameterization. Both reported a large scaled gradient. The bounded solution hit a limit and was ill-conditioned, despite numerical rank 144/144. The unbounded solution had pressure rank 117/144 and training RMS 0.0356 psi. Results near these stopping conditions can vary by numerical backend.

Each test restarts from equilibrium, with one producer at 1,000 STB/day and every other rate zero. Evaluate on 201 log-spaced times within the training horizon. Take one representative per reciprocal pair. The pressure error uses RMS true drawdown as its denominator. The derivative error uses RMS true derivative over the complete lag range. No validation pressure or derivative enters either fit.

| Pair | Bounded pressure error | Bounded derivative error | Unbounded pressure error | Unbounded derivative error |
|---|---:|---:|---:|---:|
| 1–1 | 9.23% | 29.95% | 9.60% | 32.58% |
| 1–2 | 15.09% | 30.32% | 14.31% | 28.33% |
| 1–3 | 99.79% | 99.90% | 100.00% | 100.00% |
| 2–2 | 8.04% | 35.77% | 7.61% | 33.99% |
| 2–3 | 22.03% | 31.05% | 20.74% | 29.80% |
| 3–3 | 1.76% | 10.50% | 2.03% | 11.64% |

The combined data alone let the fit trade one well’s response against another. The fit also has numerical convergence warnings. This experiment cannot separate those causes. It supplies a regression case for testing multiple initializations, new production schedules and soft late-time constraints. It does not measure the performance of the full constrained Imperial algorithm.
