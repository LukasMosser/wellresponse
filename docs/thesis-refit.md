# Refitting the three-well buildups in Razminia’s thesis

These are the four baseline fits. The [follow-up study](cumming.md) tests the slope operator with different self and interference weights on the same reconstructed data.

**None of the four fits reproduced the timing of the published 1–3 response.** An isolated 1,000 STB/day step at well 1 would produce 1 psi of drawdown at well 3 after about **2,649 h** according to the recovered solid curve in [Fig. 3.37 of the thesis](https://doi.org/10.25560/97021). The four refits predict 743–804 h or 3,840–3,888 h. All four achieve pressure RMSE below 0.18 psi on the reconstructed inputs.

| Curvature | Minimum log derivative | Pressure weight | Time to 1 psi (h) | Difference (h) | Pressure RMSE (psi) | Weighted pressure term | Objective |
|---|---:|---:|---:|---:|---:|---:|---:|
| Angle | −70 | 1000 | 804 | −1846 | 0.121 | 1.99e−4 | 3.10e−3 |
| Angle | −70 | 500 | 743 | −1907 | 0.172 | 1.99e−4 | 2.96e−3 |
| Normalized slope changes | −160 | 1000 | 3840 | +1191 | 0.0239 | 7.42e−6 | 4.92e−4 |
| Normalized slope changes | −160 | 500 | 3888 | +1239 | 0.0266 | 4.62e−6 | 4.87e−4 |

The [pressure normalization audit](thesis-pressure.md) estimated the Fig. 3.36 weighted pressure term at about 0.00269 and the total at about 0.00331. The first angle fit comes close to that total while allocating about 6% to pressure, compared with approximately 81% in the chart. The agreement in totals masks a large difference in what the optimizer penalizes. Objectives with different weights or definitions of curvature cannot be used to rank these fits.

## Inputs and scoring

The [script](../examples/thesis_refit.py) reads pressure from Fig. 3.32 and uses the [inferred rate histories](multiwell-literature.md). It applies the same buildup selection as the primary pressure audit, including each shut-in instant. I used the time offsets shown in Figs. 3.38–3.40 as templates because the authors’ exact selection masks are unavailable. Rounded and overlapping coordinates require interpolation. The 450, 340 and 327 samples share 845 distinct times. Unobserved gauge entries remain missing. All rate changes remain active, including changes during other wells’ buildups.

The four calls to [the arrival diagnostic](../examples/arrival_diagnosis.py) keep rates and 5,000 psia initial pressure fixed. They use reciprocal responses, 30 log-spaced nodes through the last sampled time, initial lags of 0.001 and 1 h and continuation slopes of 1 and 20 for self and interference responses. A common horizon near 13,371 h differs slightly from the [pair-specific endpoints suggested by the thesis](thesis-curves.md). The late constraint begins at 17,000 h, with two additional nodes for the late line and its extension. Self and interference smoothness weights are 0.001 and 0.01. The shape penalty weight is 0.001.

Each pressure term sums squared errors divided by the corresponding well’s squared drawdown norm, then multiplies the sum by 1000 or 500. The script verifies this calculation independently. The lower bound and curvature definition change together between the two groups. No fitted 1–3 node ended at its lower bound. The four runs reached the objective-change stopping criterion. The pressure sensitivity ranks of 138–169 out of 192 parameters indicate unresolved directions even before accounting for measurement uncertainty.

The reference arrival integrates the visible solid 1–3 derivative from Fig. 3.37 after each fit. Its assignment to the pair is inferred. This measures agreement with a published inverse solution. The isolated step was never observed in these simultaneous histories, so **the comparison cannot establish the true arrival time**. Differences in the selected samples, continuation, penalty scaling, optimization and initialization remain possible explanations.

## Reproduce

Install the package from this checkout in an environment with the [PDF dependencies](thesis-pressure.md#reproduce-the-measurements), then supply the unmodified [Imperial PDF](https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content).

~~~sh
python examples/thesis_refit.py literature/Razminia-K-2021-PhD-Thesis.pdf
~~~

The [four-row diagnostic file](../results/thesis_refit.csv) includes individual objective terms, residual ranges, gauge RMSE, alternative thresholds, solver termination and warnings. The script exports no individual pressure measurements or figure paths.
