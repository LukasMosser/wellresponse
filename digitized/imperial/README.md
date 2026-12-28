# Imperial single-well benchmark

**Start with the [273 pressures](2002_pressure.csv), [15 rate periods](2008_table1.csv) and [numerical replay](replay.py).** Every quantity here is dimensionless. Use `time_inferred` and `p_red_5pct` from the first file and only `start`, `end` and `q_measured` from the second. Keep both estimated rate columns, the derivative figures and the clean model out of the fit.

![Published outputs and numerical replay](replay.png)

## What the three papers contribute

1. [SPE 71574-MS, 2001, pp. 7–9](https://doi.org/10.2118/71574-MS) provides the underlying model and an earlier algorithm. The well has dimensionless storage 100, skin 5 and a sealing fault 300 wellbore radii away. Figure 1 and Eq. 59 give the model derivative and 21 log-spaced nodes. Its red pressures differ from the later experiment.
2. [SPE 77688-MS, 2002, Fig. 4, p. 7](https://doi.org/10.2118/77688-MS) provides the essential pressure input. The red **pressure** symbols are the 5% series. Red **rates** have 10% error. Together they correspond to the **purple** result in Fig. 3 and data set 5 of Table 1 on p. 9. The solid line is used. Following one colour through both figures would select the wrong result.
3. [SPE 102575-PA, 2008, pp. 230–231](https://blasingame.engr.tamu.edu/0_TAB_Public/TAB_Publications/SPE_102575_PA_%28Cinar%29_Comparative_Study_of_Deconvolution.pdf#page=6) identifies the source as the 2004 example. Its Table 1 prints measured rates and two sets of estimates. I transcribed all three columns. The third interval start is printed as “20,0000”. I used 20,000, the preceding end, consistent with both rate figures. The measured values are as printed, including 0.8479673. The journal omits this case's raw pressure history. Its Fig. 1 shows response estimates.

**Reasons to link the 2002 plot to the journal case.** All 15 periods line up, the eight nonzero rate levels in [the earlier rate drawing](2002_rates.csv) differ from Table 1 by at most 0.00006481, and the [solid purple derivative](2002_nodes.csv) differs by at most 0.42% from the [21 grey journal symbols](2008_fig1.csv). The measured pressures and rate table then reproduce the output of a new inversion. This is strong evidence for the same example. It leaves uncertainty in the original floating-point samples and exact acquisition times.

## How the times were recovered

The scripts read vector paths in the PDF content streams. Each pressure point is a zero-length stroke drawn with a round cap. The coordinates are transformed using least-squares straight lines through the labelled major ticks. The original stream values and calibrated times remain in the CSV. The printed decimal places preserve the transform, not the measurement precision.

At the start of each of the 15 periods a very similar sequence of time offsets recurs. In [the lag data](2002_lag_clusters.csv), all 15 first offsets lie between 2.78 and 5.18. The next 15 lie between 12.66 and 15.68. I tested three timing assumptions.

- **plot** uses the unmodified calibrated x coordinates.
- **edge** moves samples within two time units of a switch or the final endpoint onto that boundary.
- **repeat** uses that boundary rule to assign the period, counting a point exactly at the switch in the period just ending. Subtract each period's start from the original plotted time. Sort offsets and split clusters at gaps larger than four units. Round each cluster median to the nearest integer and add the period start back. This gives 20 distinct offsets from 4 through 20,000. No pressure or published rate estimates determine these offsets. The largest change from any plotted time is 1.818 units. All 273 observations remain strictly ordered.

These choices were investigated with the results visible. They are reproducible assumptions for a retrospective comparison. The two-unit rule is not an instrument specification. The green pressures in the 2001 and 2002 drawings agree within 0.00048 RMS when paired by index.

The journal's Fig. 1 is raster. The extractor fits discs to grey ink near 21 manually seeded centres, masking darker overprinted lines. Their horizontal locations agree with the expected grid to within 0.46 pixel. A one-pixel vertical shift corresponds to about 1.37% in the derivative. This scale explains why the vector plot is the stronger numerical reference. The unit pressure column comes from integrating the grey dots as in Eq. 13. The last column records a graphical check against nearby dark ink, which can include overlapping curves. It provides no independent pressure measurements.

## Numerical replay

For fixed log derivative values z, analytically integrate each log-linear segment to obtain unit-rate pressure drop P. Below the first node, use P(t) = exp(z₁)t/t₁ for positive elapsed time, with P zero at nonpositive lags. Subtract shifted step responses at each interval's start and end to build the matrix C. At every nonlinear trial, solve the conditional linear least-squares problem for the eight nonzero rates. Keep the seven shut-ins at zero. Minimize

    ||60 − p − C(z)q||² + 44.8676 ||q − q_measured||² + 1.21351 ||Dz − k||²

using 21 log-spaced times from 2 through 200,000. The first residual in Dz − k is the first slope minus one. The others are successive changes of slope. The solver uses SciPy's trust-region algorithm with centred numerical derivatives of the profiled residual. The default constant starting derivative is 0.5. Starting at 0.1 and 1.5 gave the same rates and log derivatives within 0.00001. The last run in the [summary](replay_summary.csv) replaces only the printed curvature weight by 424.868 / 350.06331.

| Times | Pressure RMS | Largest rate difference from Onur | Largest rate difference from von Schroeter | RMS relative derivative difference vs 2002 | Maximum |
|---|---:|---:|---:|---:|---:|
| Plot | 1.01156 | 0.000904 | 0.000846 | 1.83% | 6.82% |
| Edge | 1.01232 | 0.000979 | 0.001001 | 0.94% | 3.01% |
| Repeat | 1.01118 | 0.000023 | 0.0000832 | 0.272% | 0.875% |

[All rate comparisons](replay_rates.csv) · [All node comparisons](replay_nodes.csv) · [Pressure residuals](replay_pressure.csv)

**What this demonstrates.** The pressure RMS hardly changes across the three assumptions. The early derivative does. An implementation can reproduce the published estimate and miss the physical model. At 200,000 the replay gives 0.40431 and the published estimate is 0.40423. The underlying model in SPE 71574 gives about 0.82435. Use the comparison to detect implementation errors. Use independent simulations, different rate sequences and known kernels to measure physical recovery. This exercise used the published results during development and cannot serve as a blind test.

## Separate 2001 model and inverse test

[Rates](2001_rates.csv) · [Pressure markers](2001_pressure.csv) · [Model and output nodes](2001_nodes.csv) · [Replay](replay_2001.csv)

- The two Fig. 1 files are blue line vertices for [unit pressure](2001_fig1_step.csv) and its [logarithmic derivative](2001_fig1_derivative.csv). Superposing the unit curve using nominal rate changes with initial pressure 60 matches the 478 [clean Fig. 3 line vertices](2001_fig3_black.csv) to 0.00844 pressure RMS. Line vertices are drawing coordinates, distinct from the three sets of 273 simulated measurements.
- The same red observations appear in Figs. 2 and 3 at different vertical scales. Their maximum absolute discrepancy after independent calibration is 0.00128 or less. The schedule uses nominal round boundaries checked against both drawings. The 2001 switch midpoints differ by at most 15.01. The raw x times and the 10 times snapped to a nearby boundary are recorded.
- I inferred the **black nominal rates** as the fixed inputs and the priors for this experiment. Convolving the left Fig. 4 red nodes and fitting only an intercept gives 0.00602 RMS against the [dashed Fig. 2 curve](2001_fig2_fixed.csv) with those rates. Using the red rate levels gives 0.662 RMS. This directly tests the interpretation of the colours. The orange trace in the right panel is retained by colour without assigning a separate noise model.
- The 2001 fit uses first slopes normalized by the Frobenius norm of the slope matrix, free initial pressure, ν = 44.87 and λ = 424.8. For red pressure, rate adjustment reduces the residual RMS from 0.5234 to 0.1367. The replay differs by 0.00953 RMS from the [solid Fig. 2 curve](2001_fig2_adjusted.csv). Both this mode and the later one use the same forward integration. They are separate inverse problems.

## Reproduction

From the project root, run the numerical replay using the included CSVs, NumPy and SciPy. Omit `--plot` to skip Matplotlib. Keep the directory layout so the solver can import the forward operator from [verify_deconvolution.py](../../verify_deconvolution.py).

```sh
python3 -B digitized/imperial/replay.py --plot
```

To extract the source data again, run these first. The extractor checks the SHA-256 of each input before indexing its content stream. Supply the corresponding editions. The Table 1 transcription is built into the script. A re-rendered PDF or a different edition requires rechecking the coordinates.

```sh
python3 -B digitized/imperial/extract.py /path/to/71574-MS.pdf /path/to/102575-PA.pdf
python3 -B digitized/imperial/companion.py /path/to/77688-MS.pdf
```

Extraction used pypdf 6.21.4, Pillow 13.0.0 and NumPy. Numerical replay used NumPy 2.5.5 and SciPy 1.18.1. The figures use Matplotlib 3.11.2. Minor numerical differences across linear algebra libraries are expected.
