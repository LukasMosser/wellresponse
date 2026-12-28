# Reconstructing the well 1 to well 3 response

**Historical comparison, version 0.5.** The [full-paper follow-up](cumming-papers.md) supersedes the assumptions here about flat interference starts, drawdown weighting and constraint scaling. These earlier runs remain reproducible.

**The new fit reaches 1 psi after 2,738 h. Integrating the published fitted derivative gives about 2,649 h.** This closes most of the timing gap from our [804 h angle-based reconstruction](thesis-refit.md). The key differences are the definition and relative weights of the curvature terms together with a lower numerical floor for the derivative. Starting amplitudes change how quickly the solver gets there.

This is a retrospective reconstruction of one published curve. The Cumming software, its exact normalization, initial knot values and stopping test remain unverified. The case and its plots were available throughout development. The fit takes only the three pressure histories, rate changes, 5,000 psia datum and numerical settings. It contains no penalty on matching a reference curve or time of arrival.

![Fitted derivative against the published landmarks and sensitivity of the 1 psi time](cumming.png)

## What the sources establish

| Source | What we could verify |
|---|---|
| Cumming, Wooff, Whittle and Gringarten, [SPE 166458-MS (2013)](https://durham-repository.worktribe.com/output/1156282/multiple-well-deconvolution) and [SPE 166458-PA (2014)](https://durham-repository.worktribe.com/output/1446064/multiwell-deconvolution) | The journal abstract identifies the von Schroeter et al. single-well method as its basis. It discusses synthetic validation and uncertainty due to nonuniqueness. |
| Cumming, Jaffrezic, Whittle and Gringarten, [SPE 195271-MS (2019)](https://durham-repository.worktribe.com/output/1142090/constrained-least-squares-multiwell-deconvolution) | The abstract describes derivative shape constraints and reservoir knowledge applied to examples of up to nine wells. |
| Jaffrezic, Razminia, Cumming and Gringarten, [SPE 195516-MS (2019)](https://durham-repository.worktribe.com/output/1142765/field-applications-of-constrained-multiwell-deconvolution) | The companion paper concerns field applications. Its public record provides no reproducible starting vector for the synthetic case. |
| Von Schroeter, Hollaender and Gringarten, [SPE 71574-MS (2001)](https://doi.org/10.2118/71574-MS), p. 7, Eqs. 51–58, and [SPE 77688-MS (2002)](https://doi.org/10.2118/77688-MS), pp. 5–6, Eqs. 24–30 | These full single-well papers give a least-squares initial plateau and the steps from turning angles to a normalized linear operator. The later paper reuses the earlier initialization. |
| [Razminia (2021), Imperial PhD](https://doi.org/10.25560/97021) | Printed pp. 25–29, 34, 62–70, 199–203 give the objective, shape rules, default settings, oil-case overrides and plotted outcomes. The precise multiwell constraint vector in A.44 remains symbolic. |

Only abstracts of SPE 166458 and 195271 were available during this first comparison. Both full papers were subsequently supplied and reviewed for v0.6. See the [source inventory](multiwell-literature.md). Table 3.1 references the project code. The start of the first log segment at slope 20 specifies an extrapolation law, leaving every initial amplitude unknown.

## Curvature and its scale

Let $x_k=\ln t_k$, $z_k=\ln(dU/d\ln t)_k$ and $b_k=(z_{k+1}-z_k)/(x_{k+1}-x_k)$. The startup slope $b_0$ is 1 for self responses and 20 for interference. There are two materially different ways of interpreting curvature.

1. A literal turning angle uses $\arctan b_k-\arctan b_{k-1}$. In the limit of a steep slope, even substantial slope changes correspond to small angles.
2. The single-well paper SPE 77688 approximates the sine of the turn and simplifies the segment lengths. Its Eqs. 27–29 give a vector of **slope changes**

$$
Dz-k=(b_1-b_0,\ b_2-b_1,\ \ldots,\ b_{N-1}-b_{N-2})^\top.
$$

For equal log spacing $h$, interior rows are $[1,-2,1]/h$. Use actual interval widths on a nonuniform grid. Eq. 30 divides both $D$ and $k$ by the Frobenius norm of $D$. Consequently, the coefficient of an unnormalized squared jump is $\lambda/\|D\|_F^2$. Normalizing only the matrix would also change the startup target.

The [single-well figure measurements](cumming-calibration.md) give effective multipliers **0.1066, 0.1061 and 0.1125** on the squared slope-change sums relative to the printed $\lambda=0.001$. Their relative stability, including the large initial turn in Fig. 3.6, supports retaining the first row. We transfer the rounded scale 0.11 to the three self curves as one hypothesis.

For interference we retain the scale suggested by the single-well Frobenius convention on the actual interference grid. With 30 measured-range nodes from 1 to 13,371 h and two tail nodes, $2(0.01)/\|D\|_F^2\approx1.18\times10^{-5}$. The factor two counts the ordered pairs in Eq. A.43. We use a fixed rounded $1.2\times10^{-5}$ per distinct cross response. The [implementation](../src/wellresponse/constraints.py) doubles each configured cross coefficient, so the [case file](../examples/cases/cumming.json) specifies `interference_smoothness=0.000006` and `smoothness=0.00011` with `curvature="slope_change"`. There is no second normalization.

**This mixed scaling is a modeling choice.** The [unconstrained figure cross-check](../examples/cumming_weights.py) decomposes the final bar of Fig. 3.33 and fits the slopes in Fig. 3.34. About six pixel rows belong to interference. Assigning five to seven rows and increasing the interference weight tenfold as on p. 65 gives effective cross coefficients of 1.30–1.82 × 10⁻⁵. These assume minimum squared turns through the invisible early intervals, so they are conditional upper estimates. The self coefficient from this bar is only about 2.3 × 10⁻⁵. The single-well transfer is clearly uncertain. [Numerical estimates](../results/cumming_weights.csv).

## Pressure weighting and starting point

Each gauge contributes $\phi\sum r^2/\sum(p_0-p)^2$ on its own used readings. This best explains the relative pressure shares among the alternatives in the [pressure audit](thesis-pressure.md). We keep $\phi=1000$. The displayed three-well pressure terms suggest an additional multiplier near ½, but the plots cannot tell whether that factor applies to all terms. Scaling the entire objective leaves its minimizer unchanged. We tested a pressure-only half separately.

For the starting derivative, Eq. 58 of SPE 71574 fits one positive constant per self curve. With first lag $t_1$, let $X_i(t)=\sum_m\Delta q_{im}\ln\max(1,(t-s_m)/t_1)$. This drops the short storage integral **only in the seed regression**. Then

$$
c_i=\frac{X_i^\top(p_{0i}-p_i)}{X_i^\top X_i}.
$$

The reconstructed data give 0.04018, 0.02901 and 0.03716 psi per STB/day. For the cross curves we try $c_{ij}=\sqrt{c_i c_j}/2$. This extension predicts initial pressure shares 52.0%, 21.2% and 26.7% versus the figure's 50.7%, 21.9% and 27.4%. At $\phi=500$ the initial pressure cost is about 950 versus 984 in the figure. At 1,000 it is 1,901. Other terms disagree at startup. The amplitudes cannot be uniquely inferred. [Starting-value checks](../results/cumming_seeds.csv).

The [first and last visible costs](../results/cumming_start.csv) in Fig. 3.36 give a second check. The first plotted point may already include an optimizer update. The blue trace is read as the curvature cost.

| Term | First plotted | Our start | Last plotted | Our finish |
|---|---:|---:|---:|---:|
| Pressure | 984 | 1,901 | 0.00269 | 0.0000241 |
| Curvature | 0.00893 | 0.01473 | 0.000571 | 0.000813 |
| Shape constraints | 19.2 | 0.05875 | 0.0000184 | 0.00000295 |

Our flat start satisfies the slope limits and stays below both corresponding self responses. Its only shape cost is the variance about the common late line, multiplied by the number of late values and the shape weight. Its curvature cost is $3(0.00011)+3(0.000012)20^2$. A single overall multiplier cannot reconcile the three starting costs. The split of the red bars provides a weak check on initial levels, with no comparable agreement for the shape constraints.

We use SciPy's bounded trust-region least squares with analytic derivatives, a relative cost tolerance of $10^{-8}$ and up to 500 function evaluations. The thesis lists 50 iterations and convergence threshold 0.01. The two counts and thresholds have no established one-to-one correspondence. Changing the starting vector from the prior heuristic to the plateau reduced evaluations from 218 to 153 in this example.

For a shared pair use the larger of the two times from first nonzero source rate to last selected receiver reading. This explains the apparent 13,200, 13,300 and 13,371 h endpoints in the [knot measurements](../results/thesis_curves_knots.csv). The last two knots are at 17,000 h and 100 times the overall observation horizon. We retain the three [soft shape penalties](constrained.md) at weight 0.001.

## Why stopping changes the result

![Trajectories of the objective and 1 psi crossing from two starting guesses](cumming-iterations.png)

At accepted update 50, the plateau and previous initializations predict **703 and 408 h**. They finish after 125 and 187 accepted updates with 1 psi predictions just 15 seconds apart. During the plateau run the first log derivative of pair 1–3 moves from −3.95 at the start to −25.56 at update 50 and finally to −98.22. The objective has already fallen by nearly six orders of magnitude at update 50. A low objective can coexist with an interference curve that is still moving.

SPE 71574, printed p. 7, gives a single-well simulation stopping rule based on the **drop** in residual norm relative to the initial norm. If we apply a 1% threshold to the full weighted residual in these runs, it first triggers at updates 6 and 9. The corresponding arrivals are 197 h and 2.6 h. This is a retrospective diagnostic. Neither it nor 50 steps in SciPy establishes the stopping rule used in the thesis.

The [iteration script](../examples/cumming_iterations.py) records the initial point and every accepted point at which the solver requests the analytic Jacobian. The optional Python argument `fit_multiwell(..., on_iteration=callback)` calls `callback(log_derivative, terms)` with snapshots of all curves and objective terms. The [trace](../results/cumming_iterations.csv) excludes rejected trial points. Both fits use the same final stopping settings as the main experiment.

## How close is the reproduction?

We used the [1,117 reconstructed buildup pressures](thesis-refit.md) and held the rates and datum fixed. The engineering test applies an isolated 1,000 STB/day production step at well 1 from equilibrium and observes well 3. The original history contains simultaneous operations. These isolated steps are predictions, not observations.

| Quantity | Thesis solid | Refit | Difference |
|---|---:|---:|---:|
| Drawdown reaches 0.1 psi | 1,597 h | 1,673 h | +4.8% |
| Drawdown reaches 1 psi | 2,649 h | 2,738 h | +3.3% |
| Drawdown reaches 10 psi | 5,059 h | 5,154 h | +1.9% |
| Derivative reaches 0.001 psi per STB/day | 1,859 h | 1,929 h | +3.7% |
| Drawdown at 13,200 h | 95.59 psi | 95.76 psi | +0.18% |

On 201 log-spaced lags from 400 to 13,200 h, the relative Euclidean errors are **1.42% on integrated drawdown** and **1.89% on the derivative**. Large late values dominate these norms. At 1,000 h the derivative is 27% low. The RMS log derivative error is 0.121 decades. The plot has no pair legend and the original masks are unavailable. See the [curve extraction](thesis-curves.md) for pair assignment, clipping and integration. [Landmarks](../results/cumming_landmarks.csv) · [All fitted knots](../results/cumming_knots.csv)

| Change on the same digitized data | 1 psi (h) | Drawdown error | Derivative error |
|---|---:|---:|---:|
| Mixed scaling, log floor −160 | 2,738 | 1.42% | 1.89% |
| Previous starting values | 2,738 | 1.42% | 1.89% |
| Common history endpoint | 2,741 | 1.53% | 1.87% |
| Halve pressure weight | 2,791 | 3.19% | 2.60% |
| Raise log floor to −120 | 2,738 | 1.42% | 1.89% |
| Restore log floor −70 | 1,254 | 41.27% | 15.15% |
| Use angles with the same mixed weights | 1,073 | 40.33% | 14.02% |
| Lower self coefficient alone to 0.00002 | 3,129 | 17.85% | 9.98% |
| Cross coefficient from six pixels | 2,849 | 6.16% | 3.20% |
| Apply Frobenius scaling to all curves with the printed weights | 3,843 | 42.00% | 26.93% |
| Literal angle changes with the printed weights | 803 | 57.86% | 19.50% |
| Unnormalized slope changes with the printed weights | 8,296 | 95.66% | 92.58% |

**The choice of curvature matters even at fixed weights.** At a slope of 20, a small change in slope changes the angle by only about 1/401 as much, in radians. The squared penalty becomes very weak there. Replacing only the slope changes with angles reduces the joint pressure RMS from 0.0428 to 0.0313 psi, yet increases the error in isolated drawdown from 1.42% to 40.33%. Several self and interference responses can explain the simultaneous pressure histories.

**The numerical floor also matters.** The new fit starts the 1–3 curve at $\ln D(1\,\mathrm h)=-98.22$. The old −70 floor excludes this solution and the fitted first knot hits that bound. A slope penalty distributes the forced adjustment across subsequent knots. The −120 and −160 floors agree to within a minute at the 1 psi crossing. The old angle penalty by itself barely responded to lowering the floor.

The [full 22-run table](../results/cumming_fits.csv) includes the other tested scalings. For example, borrowing the single-well pressure multiplier gives an even closer 2,707 h. The multiwell plots provide little support for that pressure scale. We retain the reported 1,000 for the main comparison. An empty crossing time means the threshold was never reached within 13,200 h.

## Where the agreement ends

* Pressure accounts for **2.87%** of our objective versus about **81%** inferred from Fig. 3.36. The pressure sensitivity rank is 139 of 192. Our joint pressure RMS is 0.0428 psi. Matching a single interference curve does not identify the solver.
* The 1–2 and 2–3 integrated responses differ from their respective solid traces by 9.97% and 10.69% over each visible range. [All six pair comparisons](../results/cumming_pairs.csv).
* With **independently simulated** buildup data the same configuration gives 2,698 h, compared with 2,632 h for the known model. Over the full synthetic test grid (0.001 to 13,400 h) its errors against truth are 7.80% in drawdown and 10.27% in derivative. Using all synthetic pressures gives 2,416 h and errors of 11.47% and 7.53%. These miss the 5% criteria. Agreement with the published inverse solution and physical recovery are separate tests.
* We explored alternatives on this example, including pressure scaling, curvature scales and solver settings. The comparison is not blind. A definitive attribution requires the original formula or a trace of the initial knot vector and objective components on the exact sample mask.

## Reproduce the results

From the source or ZIP root, the synthetic benchmark needs only the core package.

~~~sh
uv run --locked wr run examples/cases/cumming.json -o slope-study
~~~

For the PDF experiments, use an environment with the package, the [PDF dependencies](thesis-pressure.md#reproduce-the-measurements), Matplotlib for the plot and Poppler's `pdftocairo` for reading the SVG paths. Use the unmodified [Imperial PDF](https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content). Its checksum is verified. Choose new folders for the case and the run.

~~~sh
pdf=literature/Razminia-K-2021-PhD-Thesis.pdf
python examples/prepare_thesis_case.py "$pdf" local-buildups
python -m wellresponse run local-buildups/case.json -o local-fit
python examples/cumming_calibration.py "$pdf"
python examples/cumming_weights.py "$pdf"
python examples/cumming_reproduction.py --pdf "$pdf"
python examples/cumming_iterations.py --pdf "$pdf"
python examples/plot_cumming.py
~~~

The [case builder](../examples/prepare_thesis_case.py) reads the pressure and timing pages only. The [comparison](../examples/cumming_reproduction.py) reads the derivative figure for scoring. Exported responses contain the initial and fitted derivatives on each pair's own grid. The [independent quadrature check](../tests/test_cumming_reproduction.py) runs on the saved results without the PDF. For switching semantics, prediction schedules and residual files see the [CLI reference](run.md).
