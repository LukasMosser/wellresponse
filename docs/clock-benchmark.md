# How much do uncertain switch times matter?

After seeing the timing failures in the [forward benchmark](../examples/forward_benchmark.py), we ran an **exploratory** comparison on 20 fresh seeds (32001–32020) for each of ten reservoir families. Each case shares its underlying response, pressure readings, noisy rates and validation experiment across all three fits.

| Input | Median readings kept | Derivative passes | Prediction passes | Both pass | Median derivative error | Median prediction error |
|---|---:|---:|---:|---:|---:|---:|
| Correct switch times, meter noise | 218 | 197/200 | 197/200 | 197/200 | 0.690% | 0.068% |
| Perturbed switch times, same noise | 218 | 42/200 | 142/200 | 42/200 | 12.040% | 3.288% |
| Same perturbations, omit nearby readings | 101 | 200/200 | 200/200 | 200/200 | 1.177% | 0.161% |

For each switch after startup the generator independently perturbs the reported time by a uniform ±0.5 dimensionless time units. The last fit omits pressures from 0.5 units before through 10 units after each **reported** switch, including both endpoints. It keeps the first period, the final reading and the full reported rate history. All arms use the same solver, calibrated first flow rate and supplied noise scales. Only scoring uses the reference response and validation pressures.

A pass requires relative RMS error below 5% for the pressure derivative over log-spaced lags from 0.5 to half the test duration, or separately for pressure on a new schedule from equilibrium normalized by RMS drawdown. One unfiltered timing fit reached the evaluation limit (line source, seed 32011). It counts as a failure for both passes and is excluded from medians and continuous comparisons.

**Paired comparisons.** With timing errors, omission reduced both errors in all 199 evaluable pairs, with zero losses and one unscored pair. It gained 158 derivative passes and 58 prediction passes with none lost. Against the correctly timed reference, omission won 8 and lost 192 derivative comparisons, and won 12 and lost 188 prediction comparisons. The pass threshold hides that difference in precision.

A timing error matters most near a rapid pressure change. Omitting these readings costs over half the data here and can hide early wellbore storage. These cases preserve a correctly timed, well-sampled startup. The window leaves the timestamps unchanged and needs independent evaluation for different clock errors, shorter periods or sparse field histories.

Run `python examples/clock_benchmark.py --workers 3` after installing the project. Inspect [individual fits](../results/clock_trials.csv), [family summaries](../results/clock_summary.csv) and [paired counts](../results/clock_paired.csv).
