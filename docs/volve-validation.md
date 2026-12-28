# Volve pressure prediction with known daily volumes

This experiment asks two questions. Can the solver predict the next 93 days of recorded pressure given the actual rate schedule? With the same rates and independently generated pressures, can it recover the individual well responses?

**The seven-source model improved pressure predictions during the selected shutdowns but lost ground overall.** The synthetic experiment also produced a false connection despite a held-out pressure error below 0.4 bar. The field results do not establish which pairs communicate.

### Mean absolute error in bar

| Gauge or period | Persistence | Ridge, own | Ridge, seven | Positive derivative, own | Positive derivative, seven |
|---|---:|---:|---:|---:|---:|
| F-1 C | 45.72 | 4.34 | 6.02 | 5.39 | 18.77 |
| F-11 | 4.80 | 11.84 | 11.09 | 21.10 | 19.09 |
| F-14 | 4.88 | 1.46 | 1.12 | 1.42 | 0.72 |
| F-15 D | 24.02 | 22.78 | 23.43 | 18.00 | 12.19 |
| All 372 well-days | 19.86 | 10.11 | 10.41 | 11.48 | 12.69 |
| Four shutdowns, 60 well-days | 41.96 | 25.57 | 22.76 | 23.05 | 19.79 |

The shutdown improvement came from F-15 D. Its first shutdown MAE dropped from 47.28 to 7.70 bar with seven sources. At F-1 C both events worsened, the second from 3.97 to 27.28 bar. [Individual scores](../results/volve_scores.csv) include each event. [Pooled scores](../results/volve_summary.csv) give equal weight to each well-day, with bias defined as predicted minus measured pressure. Serial dependence and only four shutdowns limit generalization.

## Reproduce the comparison

Download the [Equinor workbook](https://github.com/equinor/ref-class-concept-select/blob/main/volve/production_data/Volve%20production%20data.xlsx) separately. Run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --extra field python examples/volve_validation.py "/path/to/Volve production data.xlsx"
```

The [script](../examples/volve_validation.py) checks the file against [Equinor's published SHA-256](https://github.com/equinor/ref-class-concept-select/blob/main/data/manifest.csv). It writes aggregate results only. Data owners are Equinor, ExxonMobil, Bayerngas and the Norwegian Petroleum Directorate. See the [data release](https://www.equinor.com/energy/volve-data-sharing) and [workbook terms](https://github.com/equinor/ref-class-concept-select/blob/main/volve/production_data/license.txt).

## Field protocol

- **History.** Start the seven rate series on 26 August 2014. Use the first 128 days to initialize the response. Fit pressures from 1 January 2015 to 3 January 2016 inclusive. Of 1,472 training well-days, 1,471 pass the [pressure screen](../volve/README.md). F-14 has a zero reading on 30 August 2015.
- **Holdout.** Predict 4 January to 5 April 2016 inclusive. The 93 evaluation days yield 372 pressure observations at F-1 C, F-11, F-14 and F-15 D. Use the same four shutdowns as the audit, totaling 60 well-days at two gauges. The event dates were inspected during the audit. This is a retrospective evaluation.
- **Inputs.** Treat oil plus water production as positive and injected water as negative. F-12, F-4 and F-5 contribute rate histories only. Spread each volume uniformly across its calendar day. Fit the day-average pressure by integrating the modeled response over that day. Reported hours do not determine when individual changes occurred.
- **Fit.** Each receiver uses either its own well or all seven wells. Each allowed source has a positive log-time pressure derivative at ten logarithmically spaced lags from 0.5 to 589 days. Fit one pressure offset per receiver. Hold rates fixed. Use a common curvature weight of 25 bar² chosen before evaluating either fit. No test pressures or test rates enter the nonlinear fit. During prediction, supply the complete recorded schedule. The script verifies that adding the test schedule leaves training predictions unchanged.
- **References.** Freeze the last training pressure or use a [ridge regression](../volve/baseline.py) with eight lag bands per source. The ridge penalty is selected using three validation periods within training. The models use the same recorded volumes. Predictions are conditional on those volumes, so they do not represent forecasts of future production.

### Why the bounds matter

Under the default numerical limits, the seven-source F-1 C fit exhausted 300 function evaluations. Raising the limit to 2,000 still left F-1 C, F-11 and F-15 D unfinished. Some response amplitudes grew implausibly large. I therefore set a common range of $10^{-12}$ to $0.1$ bar per (m³/day) for each active derivative using the scale of the training data. At 1,000 m³/day, the upper limit corresponds to 100 bar per unit of natural log time. The median pressure span across training gauges is 93.5 bar. The upper limit is an assumption that requires independent justification.

The reported runs use relative cost tolerance $10^{-7}$ and a maximum of 2,000 evaluations. [Fit diagnostics](../results/volve_fits.csv) include the penalized objective, pressure-only sensitivity rank, optimizer optimality measure and counts within 0.0001 log units of either bound. Cost termination alone gives no guarantee that a minimum is unique or stationary. Each end node lies at 589 days while the longest training lag is 496 days. Smoothing influences predictions near this limit.

| Seven-source fit | Function evaluations | Penalized objective | Upper limit hits out of 70 |
|---|---:|---:|---:|
| F-1 C | 304 | 7,737 | 6 |
| F-11 | 344 | 11,934 | 9 |
| F-14 | 113 | 4,433 | 2 |
| F-15 D | 470 | 9,051 | 9 |

All four fits reached the upper limit. The first-order optimality measure remained as high as 697 even though the objective stopped changing appreciably. Reducing the upper limit to 0.05 changed overall seven-source MAE to **7.99 bar**, while raising it to 0.20 gave **16.89 bar**. Own-well MAE stayed within 0.001 bar of its main result. These two sensitivity runs were specified alongside the main run. Selecting the best limit from these test scores would require a fresh holdout.

The model assumes zero earlier rates before the 128-day prehistory and independent gauge offsets. The early log-time slope targets are one for self and two for interference. No reciprocity is imposed. True downhole rates, fluid conversion and subdaily shut-in times are uncertain. Between Q1 2015 and Q1 2016 the produced water fraction rose from 53% to 80% at F-1 C and from 5% to 55% at F-15 D. A fixed response to surface liquid may change as fluid mobility and operating conditions evolve.

## Synthetic control

Use the same signed rate histories and a synthetic F-1 C gauge initially at 345 bar. For lag $t>0$ in days, prescribe an own-well unit step $G(t)=0.012\log(1+t/0.5)$. Two [line-source responses](https://water.usgs.gov/ogw/pubs/Theis-1935.pdf#page=3) have $G(t)=a E_1(\tau/t)$ with $(a,\tau)=(0.0025,8)$ for producer F-11 and $(0.0015,4)$ for injector F-4. The other four connections are zero. These are imposed test values and imply no claim about actual Volve connectivity.

For each rate change, compute a daily average from differences of an analytic antiderivative of $G$. For the logarithmic step this is $a[(t+\tau)\log(1+t/\tau)-t]$. For the line-source step it is $a[(t+\tau)E_1(\tau/t)-t\exp(-\tau/t)]$. Both vanish at zero. Sum the rate changes times these averages and subtract from initial pressure. This forward calculation is independent of the package's log-time grid and integration code. No random noise is added.

Compare a fit allowing all seven responses against one given the true active set. [Pressure scores](../results/volve_synthetic.csv) use the final 93 days. [Pairwise scores](../results/volve_pairs.csv) compare step responses and $dG/d\ln t$ in bar per unit daily rate at the seven grid nodes within 1–128 days. The reported peaks are maxima over those nodes. A structurally zero response requires a mask in this positive parameterization.

The unrestricted connection pattern yielded **0.382 bar MAE**. The fitted peak derivative for the disconnected F-12 was 0.00786, over three times the actual F-11 peak of 0.00234. Giving the solver the correct mask forced the four disconnected responses to zero but produced **0.532 bar MAE**. The extra responses in the first fit could compensate for errors in the fitted shapes. Even with noiseless observations and full local numerical rank, ranking these fits by pressure alone would favor an incorrect connection pattern.
