# Recovering a known response and predicting a second test

**Knowing the first flowing rate changed the median new-test error from 1.866 to 0.075 psi.** The two fits had almost identical median pressure errors on their training records, about 0.192 psi. The new schedule and the recovered derivative expose ambiguity that a pressure match alone would miss.

## Results for 100 paired noise realizations

Each cell gives the median / 95th percentile of the error over the 100 runs. Lower is better. The second test starts from equilibrium and uses independently specified, exact rates. Its pressure range is 238.78 psi. No second-test pressures enter the fit.

| Treatment of flowing rates | Training RMSE, psi | New-test RMSE, psi | Interior derivative error, % | All-lag derivative error, % | Rate RMSE, STB/d |
|---|---:|---:|---:|---:|---:|
| Hold noisy readings fixed | 1.569 / 3.028 | 3.551 / 8.076 | 7.635 / 16.797 | 33.001 / 107.443 | 25.899 / 47.665 |
| Adjust all against readings | 0.192 / 0.204 | 1.866 / 6.337 | 1.628 / 5.201 | 2.101 / 5.552 | 9.715 / 34.079 |
| Fix first at truth, adjust others | 0.192 / 0.204 | 0.075 / 0.147 | 0.618 / 0.985 | 1.273 / 2.342 | 0.319 / 0.737 |
| Supply every true rate | 0.193 / 0.204 | 0.050 / 0.078 | 0.595 / 0.966 | 1.184 / 2.287 | 0 / 0 |

With the same noisy observations, adjusting rates improved interior derivative error in 100 of 100 runs and new-test error in 86 of 100. Fixing the first rate at its true value supplied additional information. This improved prediction relative to adjusting all rates in 98 runs. The last row gives a comparison with perfectly known rates. The extreme full-range errors of fixed noisy rates show why the reporting window matters.

The pressure sensitivity matrix excluded rate priors and smoothing. All 100 adjusted fits had rank 35 of 36. All 100 fits with the first rate anchored had rank 35 of 35. Full numerical rank here is a local check and does not imply uniqueness for arbitrary histories.

## A wrong answer that reproduces the pressures

The two [noiseless controls](../results/synthetic_controls.csv) used exactly the same training pressures. Both held the supplied rates fixed.

| Meter input | Training RMSE, psi | New-test RMSE, psi | Interior derivative error |
|---|---:|---:|---:|
| True rates | 0.00138 | 0.00159 | 0.0783% |
| Every rate 20% high | 0.00138 | 20.71734 | 16.6677% |

Multiplying every training rate by 1.2 and dividing the response by 1.2 leaves the pressure convolution invariant. Subtracting the constant ln(1.2) from every log derivative also preserves the curvature penalty. Therefore a common calibration error can pass a pressure-only check even with noiseless data. The effect becomes visible when the recovered response predicts pressure from a correctly calibrated schedule.

## How the experiment works

The reference generator uses one smooth analytic unit-rate drawdown. For a positive lag $u$ in hours, with pressure in psi and rate in STB/d,

$$
P(u)=0.04\ln(1+u/0.08)+0.03\ln(1+u/30),\qquad
d(u)=\frac{dP}{d\ln u}=0.04\frac{u}{u+0.08}+0.03\frac{u}{u+30}.
$$

Both functions are zero for nonpositive lags. This manufactured response has a storage-like onset, near-flat derivative and late upturn. Its logarithmic derivative is curved between the inversion knots. An independent forward calculation evaluates $p(t)=3000-\sum_j(q_j-q_{j-1})P(t-s_j)$ directly from the formula, with zero prior production. The generator never calls the package's interpolation, forward matrix or optimizer.

| Experiment | Starts, h | Rate levels, STB/d | End, h | Observations |
|---|---|---|---:|---:|
| Training | 0, 16, 24, 44, 63, 90, 102 | 600, 0, 800, 350, 0, 700, 0 | 144 | 288 |
| New schedule | 0, 9, 39, 70 | 450, 900, 0, 500 | 110 | 205 |

For each interval sample its start plus 40 training or 50 new-test lags spaced geometrically from 0.001 h to 99% of interval duration, inclusive. Append the end of the experiment. Pressure samples are instantaneous. The new schedule tests transfer to a fresh history within the fitted lag range. The same fitted initial pressure is used for prediction.

**Noise and weights.** Each seed from 71574 through 71673 starts a NumPy PCG64 generator. Draw independent normal pressure errors with standard deviation 0.20 psi, then one independent normal error of standard deviation 30 STB/d for each of the four flowing levels. Shut-ins and event times are exact. Pair all four fits on the same draws. Estimate initial pressure in every fit. Use 31 geometric nodes from 0.001 to 144 h, the package's default initialization, curvature penalty including the initial slope, and at most 300 function evaluations. The objective sums squared pressure residuals divided by $0.20^2$, squared rate corrections divided by $30^2$ for adjustable rates, and squared slope-jump residuals divided by $0.12^2$. These weights and the grid stay fixed across runs.

**Scoring.** Training RMSE uses the noisy pressures. New-test RMSE compares `FitResult.predict` with the exact analytic pressures, without refitting. Each observation has equal weight. Rate RMSE uses the four true nonzero levels, including the first when anchored. Derivative error is $100\sqrt{\mathrm{mean}[(\hat d/d-1)^2]}$ on an independent log-spaced evaluation grid, with 151 lags over 0.01–70 h for interior scoring and 201 lags over 0.001–144 h for full scoring. The interior range reduces endpoint influence. The reported percentiles summarize repeated simulated experiments and do not give confidence intervals for a field well.

## Reproduce

From the repository root, run the following command.

```sh
uv run --locked python examples/synthetic_recovery.py
```

With a local installation, `python examples/synthetic_recovery.py` is equivalent. For a quick check without replacing the full results, add `--runs 3 --out /tmp/welltest-smoke`. The recorded run used Python 3.12.13, NumPy 2.5.5 and SciPy 1.18.1. All 400 noisy fits and both controls completed. A failed optimization or nonfinite score stops execution with the affected method and seed.

- [Script](../examples/synthetic_recovery.py) and [summary](../results/synthetic_summary.csv)
- [Individual fits](../results/synthetic_runs.csv) including initial-pressure errors, rank, evaluation counts and warnings
- [Pointwise derivative curves](../results/synthetic_curves.csv) with truth and empirical 5th, 50th and 95th percentiles in psi per STB/d

The script checks the scale symmetry numerically and tests that the clean fit predicts within 0.01 psi and recovers the interior derivative within 0.5%. The biased control must exceed 15 psi new-test error. For the full 100-seed regression, the adjusted and anchored 95th-percentile limits are both 0.25 psi for training error, 10% and 4% for interior derivative error, and 10 and 0.35 psi for new-test error, respectively. These broad regression checks apply only to this example. They are not field acceptance limits.

The 100 seeds vary measurement errors only. They keep one response, one pair of schedules, exact timing, fixed storage behavior, a stationary linear system and uncorrelated errors. The results cannot establish performance on changing skin, timing offsets, correlated meter drift, additional wells or genuinely disconnected flow paths. Every prediction in this benchmark assumes accurate rates for the new experiment.
