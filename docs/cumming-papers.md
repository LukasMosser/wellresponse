# What the two Cumming papers establish

The [full iteration comparison](fig336.md) revisits the earlier endpoint estimates below. It tests the optional slope limits, alternative future grids and counting reciprocal constraints twice.

**The revised 1–3 fit predicts 1 psi after 2,637 h.** Integrating the solid derivative attributed to wells 1 and 3 in Razminia’s Fig. 3.37 gives about 2,649 h. The discrepancy is −13 h (−0.48%). This is a synthetic isolated test with a 1,000 STB/day step at well 1 and well 3 shut in, starting at equilibrium. The published experiment contains overlapping production.

The new fit improves the arrival time and the early curve. At late times it overpredicts drawdown. It also assigns only 3.58% of final cost to pressure versus about 81% in Fig. 3.36. **Matching the arrival time does not establish an exact reconstruction of the Imperial implementation.**

![Signed drawdown errors and final pressure shares](cumming-papers.png)

[19 comparisons](../results/paper_fits.csv) · [All six pairs](../results/paper_pairs.csv) · [Initial and fitted knots](../results/paper_knots.csv) · [Accepted updates](../results/paper_trace.csv) · [Synthetic CLI case](../examples/cases/cumming-papers.json)

## What changed after reading the full texts

| Question | Evidence | Decision in this implementation |
|---|---|---|
| What does the optimizer start from? | [SPE 166458-PA](https://doi.org/10.2118/166458-PA), p. 458, right column | Flat main log derivatives, line-source interference, observed rates and the specified datum or largest observed pressure. The paper omits the levels and diffusion times. |
| How is pressure weighted? | 2014, p. 459, Eqs. 11–14, and p. 460 | Divide the pressure multiplier by the squared norm of the initial-to-target mismatch gap. A common scalar over the concatenated observations is the basic form. Blocks or individual measurements can have additional weights. |
| What is curvature? | [SPE 195271-MS](https://doi.org/10.2118/195271-MS), pp. 3–6, Eqs. 3, 6, 9 and text following Eq. 11 | Penalize changes between adjacent log-log slopes. Eq. 6 sums over ordered pairs. We include the startup segment of Fig. 1. Neither article gives a complete numerical rule converting each user curvature multiplier into its effective coefficient. |
| How do inequalities enter? | 2019, pp. 6–8, Eqs. 10–15 | Squared positive violations. One multiplier standardized using the mean squared tolerance across the entire set of rows. Equation 13 is numbered twice. The weight is on p. 7 and self-slope bounds on p. 8. |
| How do responses converge? | 2019, pp. 9–10, Eqs. 16–19 | Compare late slopes with 1 or the final slope of well 1. Compare terminal log derivatives against well 1. These separate comparisons replace the earlier common-intercept fit in the revised case. |
| Which crossings count? | 2019, p. 11, Eqs. 20–22 | The implemented restriction is stricter than the original physical condition. Each interference curve should lie below both corresponding self curves. Our older two soft inequalities already implement this. |
| Which optimizer? | 2014, pp. 458–459 and 2019, p. 3 | The papers discuss Gauss–Newton and variable projection. We keep SciPy bounded trust-region least squares, an analytic Jacobian and QR projection of any adjustable linear parameters. The exact damping, stopping test and update history are unavailable. |

**Two different experiments.** The two articles share a 2,000 h example with 904 readings, cross knots beginning at 10 h and, in 2019, 1.5 decades of future extrapolation. We created a [separate forward and inverse check](cumming-example1.md) for that geometry. The [Imperial thesis](https://doi.org/10.25560/97021) uses different wells, pressures and schedules. For its oil case we retain the p. 34 defaults and p. 65 overrides, including a 1 h first interference knot, initial slope 20, 17,000 h late cutoff and two decades of extrapolation. The public package contains no copies of the supplied papers.

## The numerical conventions

### Initial curves and pressure normalization

Let $U_{ij}$ denote unit-rate drawdown, $D_{ij}=dU_{ij}/d\ln t$ and $z_{ij}=\ln D_{ij}$. The [implementation](../src/wellresponse/solver.py) uses the earlier [least-squares estimate](cumming.md#pressure-weighting-and-starting-point) for each self plateau $c_i$. The remaining initial knots sample the line-source form

$$
z_{ij}(t)=\ln A_{ij}-B_{ij}/t.
$$

Our default $A_{ij}=\sqrt{c_i c_j}/2$ transfers the earlier cross amplitude. We choose $B_{ij}=b_0 t_1$ to match the tangent of the specified startup power law at the first knot. Here this is 20 h. These two parameter choices are assumptions. They are exposed through `line_source_level` and `line_source_time`. The actual forward operator integrates the same log-linear interpolant used during fitting, including at initialization. Very small starting levels are clipped at the log floor with a warning.

For $r^0$ equal to the modeled minus observed **drawdown** at initialization, the code uses

$$
\phi=\frac{\phi_0}{\sum_{i,k\ \mathrm{used}}(r^0_{ik}-r^*_{ik})^2}.
$$

The authors suggest a typical pressure target of 1–5 psi per sample. We use a signed +1 psi target, test −1 and +5, and freeze the denominator before fitting rates, datums or responses. The paper leaves the signed target convention open. In the benchmark the observed rates and 5,000 psia datum stay fixed. Only the selected 1,117 readings enter the sum. The squared gap is 71,507,222 psi². The initial pressure term is 1,006, close to the approximately 984 read from Fig. 3.36. Much of that agreement is automatic when the target is small compared to the initial errors.

The previous [per-gauge drawdown normalization](thesis-pressure.md) remains a useful control. It is not Eq. 14. The current denominator is sensitive to initial amplitudes. Switching only the seed under a fixed pressure weight changes the arrival by seconds. Recomputing Eq. 14 on a flat cross seed changes the arrival by about 24 h. That comparison changes the objective too.

### Curvature and constraint costs

For consecutive segments, define $\beta_k=(z_{k+1}-z_k)/(\ln t_{k+1}-\ln t_k)$. We use the residual $\beta_k-\beta_{k-1}$, including the transition from 1 for self and 20 for interference. At log spacing $h$ the interior row is $[1,-2,1]/h$. The published explanation supports slope differences. The earlier literal angle penalty suppresses changes in steep slopes.

For the main `scaled` run we **froze the empirical v0.5 coefficients** before this comparison. They are 0.00011 per self curve and 0.000012 per distinct reciprocal pair. The CLI receives half the latter because Eq. 6 counts both directions. These are [estimates from an earlier comparison](cumming.md#curvature-and-its-scale), not values reported by the authors. The `frobenius` and `raw` controls use the thesis multipliers 0.001 and 0.01 directly with two different operator normalizations. They yield materially different curves.

The [constraint implementation](../src/wellresponse/constraints.py) evaluates

$$
R_c = \gamma \sum_a [A_a z-b_a]_+^2,\qquad
\gamma=\frac{\gamma_0}{(n_s\,0.01^2+n_v\,0.1^2)/(n_s+n_v)}.
$$

Count the slope rows $n_s$ and value rows $n_v$ before checking which inequalities are active. The two tolerances set the common weight. They do not turn off small violations. Each late equality has two opposing inequalities. We use the zero-width limit for the unspecified relaxation and also test `late_epsilon=0.001`. We include intervals beginning at the cutoff because it coincides with an inserted knot. The crossing grid is the union of each pair's knots over the overlapping range. These discretization choices affect both the penalty and the row count.

In the thesis run, 291 slope rows include 279 one-sided bounds plus 12 late rows. There are 303 value rows, including 10 terminal rows. For $\gamma_0=0.001$ this gives $\gamma=0.194175$. The 2019 paper describes the slope bounds as optional. Table 3.1 in the thesis explicitly enables crossing and late convergence without a separate switch for the slope limits. We therefore show both treatments.

## Controlled reruns on the digitized buildups

The first five rows add one change at a time. Subsequent rows vary one assumption relative to `scaled`. The relative Euclidean errors use 201 log-spaced lags from 400 to 13,200 h against the published **solid** curve. The 1–3 assignment is inferred from the [plot order and geometry](thesis-curves.md). The dashed model curve would give 2,589 h. The solver sees no target times or deconvolved response ordinates. The choice of empirical weights was retrospective, so this is a calibration check.

| Run | 1 psi (h) | Drawdown error | Derivative error |
|---|---:|---:|---:|
| Earlier v0.5 calculation | 2,738 | 1.42% | 1.89% |
| Add line-source initialization | 2,738 | 1.42% | 1.89% |
| Add 2014 pressure normalization | 2,733 | 1.25% | 1.79% |
| Add separate terminal value and slope conditions | 3,453 | 34.43% | 23.23% |
| **Add 2019 constraint scaling** (`scaled`) | **2,637** | **5.58%** | **4.84%** |
| Reference slope in place of unit slope | 2,770 | 1.82% | 3.32% |
| Remove optional finite-segment slope bounds | 2,657 | 4.03% | 3.88% |
| Relax late equalities by 0.001 | 2,666 | 3.80% | 3.97% |
| Reduce constraint multiplier tenfold | 2,721 | 0.89% | 2.03% |
| Printed curvature weights, Frobenius scaling | 3,827 | 41.53% | 26.57% |
| Printed curvature weights, unscaled slopes | 4,022 | 55.54% | 43.81% |

The revised curve reaches 0.1, 1 and 10 psi at 1,611, 2,637 and 4,970 h. The reference gives 1,597, 2,649 and 5,059 h. The derivative reaches 0.001 psi per STB/day at 1,855 h versus 1,859 h. At 13,200 h the refit reaches 100.51 psi versus 95.59 psi. At 1,000 h the drawdown error improves from −31% to −13.5%. The RMS log derivative error falls from 0.121 to 0.060 decades. The late excess matters more in linear norms.

## Why the original program is still unidentified

1. **Pressure scale at a common response.** Reintegrating the thesis curves on our [reconstructed sample mask](../results/thesis_pressure.csv) gives a gauge SSE near 409 psi². To yield the displayed pressure cost of 0.00269 at $\phi_0=1000$, a pooled Eq. 14 would require a squared gap of about 152 million psi², or 369 psi RMS. Our seed gives 253 psi RMS. This is a separate discrepancy from the final reconvolution error. The original starting amplitudes, sample mask or weights may differ.
2. **One visible slope is already informative.** The [well 3 self trace](../results/thesis_curves_knots.csv) has a fitted slope of −1.146 near 0.05–0.09 h. If this is one penalized segment, its cost alone is approximately $0.194175(0.14586)^2=0.00413$. The [entire plotted shape cost](../results/cumming_start.csv) is about 0.0000184. Even the plotted total is only about 0.00331. The discrepancy exceeds pixel uncertainty. Applying the lower bound exactly as in this reconstruction is inconsistent with those graphical estimates. This does not identify which bounds, row scalings or reporting convention the thesis code actually used.
3. **The optimization trajectory differs.** Our scaled fit has 139 accepted updates and 170 function evaluations. At update 50 it predicts 298 h. The thesis lists 50 iterations and a threshold of 0.01. The two solvers have no established common definition of an iteration. Our final pressure RMS is 0.0441 psi, pressure sensitivity rank 139 of 192 and pressure cost 0.0000304. Neither a small pressure error nor a small arrival error identifies all 192 parameters.
4. **Known truth remains a harder test.** With independently simulated buildup pressures, the same settings predict 2,609 h versus 2,632 h for the forward model. Relative errors over 0.001–13,400 h are 13.90% in drawdown and 13.63% in derivative. Using the full synthetic record gives 2,395 h and errors of 13.30% and 8.95%. Both fail the 5% pairwise criteria. Do not treat the revised case as a general default.

The most decisive further evidence would be the original initial knot values, the active inequality rows, the effective curvature multipliers and one evaluation of each objective component at that starting vector. This would separate normalization and model setup from optimizer behavior.

## Reproduce

For synthetic cases use the source or ZIP root and choose new output directories.

~~~sh
uv run --locked wr run examples/cases/cumming-papers.json -o paper-study
uv run --locked wr run examples/cases/cumming-example1.json -o example1
uv run --locked pytest -q
~~~

For the [Imperial thesis](https://doi.org/10.25560/97021), install the [PDF dependencies](thesis-pressure.md#reproduce-the-measurements) and Poppler. Matplotlib is needed for plotting. The two SPE papers are required for reading only. The thesis PDF is required for the digitized run and for scoring against the original figure.

~~~sh
pdf=literature/Razminia-K-2021-PhD-Thesis.pdf
python examples/prepare_thesis_case.py --papers "$pdf" local-input
python -m wellresponse run local-input/case.json -o local-results
python examples/cumming_papers.py --pdf "$pdf"
python examples/plot_cumming_papers.py
~~~

The [case builder](../examples/prepare_thesis_case.py) reads pressure and timing figures. The [study](../examples/cumming_papers.py) compares outputs against the isolated derivative after fitting. [Independent quadrature](../tests/test_cumming_papers.py) checks the exported crossings and [finite differences](../tests/test_cumming_constraints.py) check the constraint Jacobians. The [CLI guide](run.md) describes the new controls. Raw digitized inputs stay local.
