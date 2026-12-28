# Why the fitted well 1–3 interference arrives early

This page diagnoses the v0.3 baseline and v0.4 controls. The [follow-up reconstruction](cumming.md) tests separate curvature scales, pair-specific grids and initial derivative amplitudes against the thesis curves.

**The fit gets the sum of drawdowns right while misallocating it among wells.** At well 3, a small increase in inferred interference from well 1 can be offset by changes in well 3's own response. The late-time condition forces these wells to share depletion eventually. Smoothness strongly influences how early the fit begins that transition. The published plots help identify the pressure scaling and reveal a mismatch in smoothing. They leave several numerical conventions open.

![Arrival times and the cancellation of drawdown errors at well 3](arrival.png)

## Define an arrival we can measure

Consider a new test from equilibrium. Only well 1 produces, at 1,000 STB/day. We report the first time that drawdown at well 3 reaches 1 psi. Diffusion has no sharp arrival front. The threshold is a diagnostic. The [independent synthetic model](three-wells.md) supplies the answer and never enters the parameter estimation.

| Drawdown threshold | Simulator | Constrained, all observations | Constrained, buildups |
|---|---:|---:|---:|
| 0.1 psi | 1,672 h | 601 h | 330 h |
| 1 psi | 2,632 h | 1,412 h | 852 h |
| 10 psi | 5,053 h | 3,809 h | 2,668 h |

We solved for the thresholds on the continuous response. The [earlier report](constrained.md) gave 2,819 and 1,462 h using the first saved sample above 1 psi on a 201-point grid. The refined difference is 1,219 h, about 46% early. Sampling the **true derivative** on the fitted interference grid, clipping tiny values at the default floor and integrating the interpolant gives 2,649 h. This control isolates the grid's ability to represent the onset. Its error of +18 h is small and has the opposite sign.

[Figure 3.37 of Razminia’s thesis](https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=69) plots derivatives. Integrating the paths assigned to wells 1–3 gives approximately 2,589 h for the dashed model and 2,649 h for the solid constrained fit. The plotted fit is slightly late. The figure has no pair legend, so the assignment uses geometry, curve order and the independent forward test. The separate [curve analysis](thesis-curves.md) also compares the derivative directly. The agreement between the gridding control and the plotted fit at 2,649 h is coincidental.

## Follow the error through the forward equation

For gauge 3 write $p_3=p_{03}-(d_{31}+d_{32}+d_{33})$, where each drawdown is the superposition of all rate jumps at its source. Define $e_{3j}=\hat d_{3j}-d_{3j}$. With fixed datum, observed minus predicted pressure equals their sum. The pressure objective squares this **sum**, so opposite errors can cancel.

At 2,000 h, the isolated experiment would show **0.272 psi** at well 3. Our full fit predicts **2.349 psi**. Return now to the original simultaneous production schedule. The rates differ from the isolated test. The component errors at that same time are

| Contribution at gauge 3 | Fitted minus simulated drawdown |
|---|---:|
| From well 1 | +1.471 psi |
| From well 2 | +0.165 psi |
| From well 3 | −1.608 psi |
| **Sum using full precision** | **+0.027 psi** |

Replacing just the first term with its exact value would make that residual **−1.443 psi**. Improving one response in isolation can therefore worsen the joint fit until the others change too. Across all 383 well 3 readings, the RMS error of well 1's contribution is 5.625 psi and RMS of the sum is only 0.134 psi. The [calculation](../examples/arrival_diagnosis.py) independently simulates each source and checks that the sum equals the solver residual. Inspect the [full history](../results/arrival_components_full.csv) or [buildup rows](../results/arrival_components_buildups.csv).

The pressure sensitivity matrix has rank 163 out of 192 for the main fit. Some columns correspond to late extrapolation by design. Rank alone cannot locate the timing error. The source-by-source test shows the compensation directly.

## What the thesis figures actually constrain

The [thesis](https://doi.org/10.25560/97021) supplies the three shape rules on p. 29, default weights in Table 3.1 and changes for this oil case on p. 65. The appendix describes angles between lines on p. 199. Equation A.43 counts ordered pairs. Equation A.44 leaves the constraint function $\psi$ symbolic.

**Pressure normalization.** For observed readings $k$ at gauge $i$, the best supported of the tested conventions is

$$
J_p=a\phi\sum_i\frac{\sum_k(\hat p_{ik}-p_{ik})^2}{\sum_k(p_{0i}-p_{ik})^2},
\qquad \phi=1000 .
$$

The inferred shares of the pressure term in Fig. 3.36 are 61.5%, 12.3% and 26.2%. The per-gauge denominators predict 60.8%, 12.8% and 26.3%. Pooling them predicts 58.7%, 12.9% and 28.4%. Fig. 3.33 provides a second comparison. The [pressure analysis](thesis-pressure.md) estimates $a$ near 0.51 and 0.54 for the two three-well plots. The three single-well plots give factors near 3.9–4.7 on the primary sample selection. A global factor of ½ on all costs cancels in minimization. Halving pressure alone changes the trade-off and makes the baseline arrival earlier. We preserve $a=1$ in the benchmark. Set `normalization` to `drawdown` and `pressure_weight` to 500 to test the other reading.

**Shape penalties.** We square positive violations of the self slope limits ±1, the lower interference slope limit 0 and excess log interference over either associated self curve. We also penalize deviations from a common late line after estimating its intercept. The [equations and code mapping](constrained.md) give the exact comparison knots. For the recovered thesis curve 3–3 the minimum inferred slope is about −1.146. Its contribution with $\gamma=0.001$ is approximately $0.001(0.146)^2=2.13\times10^{-5}$. The chart suggests about $2\times10^{-5}$ for the combined shape term. This supports the scale of a squared slope violation. The other violations are too small or too poorly observed to identify their formula.

**Curvature.** Fig. 3.36 suggests a total smoothing term near 0.0006. Scoring the visible parts of Fig. 3.37 under the angle implementation, omitting hidden cross intervals, gives roughly 0.00485 with ordered pairs. Even a global half leaves 0.00242. The mismatch matters more than the remaining uncertainty in the pressure multiplier. A second option, `normalized_slope`, divides slope changes by the Frobenius norm of the difference matrix for that curve. With equally spaced slope increments through unseen early intervals, its estimated cost is about 0.00051. This is a conditional estimate. The hidden continuation is unknown and other normalizations could fit. See the [candidate costs](../results/thesis_curves_penalties.csv).

The angle change uses $\arctan b_k-\arctan b_{k-1}$. At a slope of 20 the local sensitivity is $1/401$, so changes in steep slopes cost little. Slope differences retain sensitivity there. An equal-increment continuation from the thesis startup slope back through the unobserved early segments implies $\ln D(1\,\mathrm h)$ near −96, below the original numerical floor of −70. That motivates testing the lower bound and the smoothing rule together.

## Change one assumption at a time

Each entry below uses the same simulator and rate history. The baseline uses 1,156 selected pressure values or its subset of 313 buildup readings. The two rightmost columns show errors over the 201 isolated lags, using the **full-history fit**, each divided by the norm of the corresponding simulator curve.

| Change from the baseline | 1 psi, full (h) | 1 psi, buildups (h) | Pressure error | Derivative error |
|---|---:|---:|---:|---:|
| None | 1,412 | 852 | 20.68% | 8.88% |
| Halve pressure weight | 1,340 | 789 | 23.20% | 9.56% |
| Lower log floor to −160 | 1,413 | 852 | 20.67% | 8.88% |
| Normalized slope changes | 1,590 | 1,136 | 29.77% | 13.31% |
| Normalized slope changes and −160 floor | 2,966 | 3,847 | 8.19% | 4.87% |
| Same two changes and halve pressure weight | 3,080 | 3,871 | 12.56% | 6.42% |
| Remove common late line | Never during test | Never during test | ≈100% | ≈100% |

Removing just the slope limits shifts the full-fit time by 0.5 h. Removing crossing penalties shifts it by 17 h. Reducing cross smoothing tenfold gives 1,617 h. The late line supplies information essential to recovering any appreciable signal from this pair. It also assumes a connected closed group. A recovery under that assumption cannot demonstrate previously unknown connectivity.

The alternative misses the full-history 5% pressure target and has a 36.75% pressure error on the buildup fit. Its arrival also changes from 2,966 to 1,119 h when SciPy's relative cost tolerance is relaxed from $10^{-8}$ to 0.01. The thesis gives a 0.01 stopping threshold without enough information to equate it with SciPy's `ftol`. These sensitivities are reasons to keep the angle implementation as the baseline and label the alternative experimental.

## Check the thesis data separately

Four additional [refits of 1,117 digitized buildup readings](thesis-refit.md) gave 743–804 h with angle smoothing or 3,840–3,888 h with normalized slope changes and the lower floor. All achieved pressure RMS below 0.18 psi. Even the apparently close objective of 0.00310 compared with the figure's 0.00331 hides a striking disagreement. Pressure accounts for about **6%** of the reconstructed fit cost versus **81%** of the plotted cost.

The [40-run sensitivity table](../results/arrival_sensitivity.csv) and [four digitized refits](../results/thesis_refit.csv) establish which choices matter. They do not identify the original optimizer. The best further check would be an evaluation of pressure, curvature and constraint residuals at **one known set of derivative knots**, with original sample masks and the unplotted tail. That would separate cost conventions from initialization and stopping effects.

## Reproduce

~~~sh
uv run --locked wr run examples/cases/three-wells.json -o comparison
uv run --locked python examples/arrival_diagnosis.py
uv run --locked --extra plots python examples/plot_arrival.py
~~~

The first command uses saved CSVs and exports fits, individual pressure contributions, penalty residuals and isolated predictions. The second regenerates the independent simulation in memory and computes continuous crossing times. It takes longer because it executes all 40 fits. The plot also uses the bundled [figure measurements](../results/thesis_curves.csv). To repeat the PDF extraction, follow the [curve](thesis-curves.md), [pressure](thesis-pressure.md) and [refit](thesis-refit.md) instructions with the original PDF. The package does not include it.
