# Can a pressure history distinguish two communicating wells?

**With one independently calibrated rate per well and bounds on the derivative, the detector found 68 of 128 true links and raised two false alarms in 128 disconnected pairs.** It missed 60 real links. An inconclusive pressure response therefore provides weak evidence for isolation.

## Results

| Training setup | Detected / connected | False alarms / disconnected | Accuracy on classified pairs | Unresolved |
|---|---:|---:|---:|---:|
| Independent rates held at noisy readings | 21/128 (16.4%) | 2/128 (1.6%) | 57.4% | 0 |
| Proportional rates | — | — | — | 256 |
| Fresh independent rates held at noisy readings | 22/128 (17.2%) | 3/128 (2.3%) | 57.4% | 0 |
| Same fresh cases with calibration, adjustment and bounds | 68/128 (53.1%) | 2/128 (1.6%) | 75.8% | 0 |

The final row has approximate 95% intervals of **44.5–61.6%** for detection, **0.43–5.52%** for false alarms and **68.4–81.2%** for accuracy. Class rates use Wilson score intervals. Accuracy combines separate 97.5% Wilson bounds on sensitivity and specificity, weighted by the classified class sizes to allow for comparison of two strata. Neither class rate is defined when the design prevents classification.

The fresh sets differ in information and fitting choices. In 46 of the 128 connected pairs, only the calibrated approach detected the link. The original 22 detections were retained. A descriptive breakdown by **true cross-well pressure RMS** shows why weak interference remains difficult. This quantity is the RMS change in the noiseless test pressures induced by turning the cross response on. It is unavailable to a field interpreter.

| True cross-well contribution | Connected pairs | Fixed noisy rates detected | Calibrated approach detected |
|---|---:|---:|---:|
| Below 1 psi | 9 | 0 | 0 |
| 1 to below 5 psi | 70 | 4 | 27 |
| 5 to below 15 psi | 33 | 6 | 25 |
| At least 15 psi | 16 | 12 | 16 |

**A better pressure match during fitting can predict worse.** For the fresh connected pairs with noisy rates held fixed, adding interference lowered the median training RMSE from 1.24 to 0.89 psi, yet the median new-experiment RMSE rose from 3.62 to 10.32 psi. The calibrated fits gave median held-out errors of 2.99 psi without interference and 2.10 psi with it.

All 256 calibrated full fits reported a rank deficit in pressure sensitivity. Of these, 157 also reported a large scaled gradient and 68 reached a derivative bound. These warnings can overlap. The detector scores held-out pressure predictions even when individual response parameters are poorly constrained. Its classifications cannot establish a unique interference curve or convergence to a global optimum. In the proportional control, 214 full fits exhausted the 300-evaluation limit. The remaining 42 could return estimates but still lacked independent source histories.

## What counts as detection

The detector compares two inverse fits on the same two pressure gauges. The first allows only the two wells' own drawdowns. The second adds a shared, reciprocal interference response. Both predict a **separate experiment** starting at equilibrium, with a new rate history and new meter and pressure errors. Both use the original estimated pressure datums without refitting. The test rates are measured with error. No test pressure enters either fit.

The rule requires **at least 10% lower held-out pressure RMSE and a lower mean squared error in at least 8 of 12 held-out periods**. The score pools the two gauges. The period requirement limits the impact of any single extreme interval. The thresholds were fixed before the first benchmark run. They are engineering cutoffs without a nominal significance level. The known labels, noiseless test pressures and signal strengths are reserved for scoring.

If the two training rate histories are linearly dependent, the decision is **unresolved**. With rates related by a constant factor, each gauge measures one weighted sum of two responses. Neither a fitted positive interference curve nor smoothness can separate those components from the data alone. We still attempt both fits for diagnostic purposes and retain numerical failures. Failed fits also count as unresolved. A full-rank rate matrix is a necessary screen here and does not establish that every derivative node is identifiable.

## Physical and measurement assumptions

Each simulated pressure uses direct jump superposition of the analytic line-source step

$$
U(t) = (a/2) E_1(r^2/(4t)), \qquad t>0,
$$

with zero response at nonpositive time. The [forward generator](../src/wellresponse/forward) never calls the inverse kernel. The benchmark uses scaled time and radius, pressure in psi and a consistent rate unit. Choosing separate amplitudes for self and cross responses makes this a controlled transfer-function experiment. It does not specify a unique spatial permeability field.

- Both self responses have radii drawn uniformly from 0.15–0.25 and scales from 0.07–0.12. A connected pair shares one cross response with independent log-uniform draws of delay parameter $r^2/4$ from 1–32 and scale from 0.003–0.05. Disconnected pairs have exactly zero cross response. Initial gauge pressures are independently uniform on 2,950–3,050 psi.
- Twelve periods last eight time units each. At each gauge there are nine observations per period from 0.015 through 8 with logarithmic spacing. A producer and injector have uniform flow magnitudes of 250–950 and two nonoverlapping shut-ins each. The proportional control sets both true and measured injector rates to −0.8 times the producer rates. All test experiments use independently varied rates.
- Gaussian noise on each gauge has marginal standard deviation 0.2 psi and lag-one correlation 0.55 **by sample index**. Each nonzero rate level has independent Gaussian relative error with standard deviation 1.5%, except for the shared control errors and explicit calibration anchors. This is a chosen error model. Correlated residuals receive no whitening.
- Both fits estimate gauge datums, use 16 lag nodes from 0.015 through 96, a curvature penalty and early cross-well derivative power 2. The evaluation budget is 300 per fit with relative cost tolerance $10^{-6}$. The fixed-rate baseline treats all measured rates as exact and uses unit weights.
- After inspecting the first experiment we designed a second comparison on **fresh seeds**. On each new pair we replicate the baseline and also fit a calibrated model. The latter assumes an exact first flowing rate per meter, fixes shut-ins and adjusts the remaining rates. Its rate weights are inverse squared 1.5% of measured magnitudes. Pressure weight is 25, smoothness weight 4 and derivative limits are $10^{-9}$ to 0.12 in pressure per rate. The upper bound is twice the largest theoretical derivative in this family. This comparison changes several assumptions together. It cannot identify which one caused a change in performance.

## Reproduce

From the project root, run

```sh
uv run python examples/interference_benchmark.py --jobs 4
uv run python -m pytest -q tests/test_interference_benchmark.py
```

The [script](../examples/interference_benchmark.py) uses seed 842901 for the first independent schedules and their proportional controls. Seed 842902 supplies the paired replication and calibration runs. Each class and replicate has separate simulation, training and test random streams. Each design uses 128 connected and 128 disconnected pairs. Because the designs are paired there are 512 independently generated physical pairs across the two experiments. Use `--trials 2 --output /tmp/interference-smoke` for a short run without replacing the checked-in tables. Numerical optimizers can have different stopping points across platforms.

See the [trial records](../results/interference_trials.csv) for both fits' warnings, ranks, errors and decisions, and the [summary](../results/interference_summary.csv) for counts, coverage and intervals. The intervals characterize Monte Carlo sampling across pairs under this simulator. Individual timestamps are correlated and do not count as independent trials.
