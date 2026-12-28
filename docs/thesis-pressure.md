# How the thesis scales pressure errors

**Update after reading SPE 166458-PA.** The [published Eq. 14](cumming-papers.md) uses the starting pressure residual and a target. The per-gauge formula below was a candidate inferred from plots. It remains useful for comparison.

**The two three-well plots are consistent with normalizing each well by the energy of its measured drawdown and multiplying the sum by 500.** The plotted pressure terms are 0.00155 and 0.00269. Reintegrating the published derivatives gives 0.00153 and 0.00248 with that rule. Both differences are smaller than moving the red objective trace one pixel vertically. Three single-well plots give substantially different factors. The figures support an empirical check on this particular example. The precise software convention remains unresolved.

## Evidence

Kambiz Razminia’s [Imperial thesis](https://doi.org/10.25560/97021) gives pressure weight $\phi=1000$ in Table 3.1 (printed p. 34). Equations (2.3)–(2.5) on pp. 25–29 multiply a squared norm by $\phi$. The discussion on p. 36 identifies the red curve as the weighted pressure term on a base-10 log scale and the stacked bar as fractional contributions. The text leaves the internal scaling of those plots unclear.

Let $d_i=p_{0,i}-p_i$ be the measured drawdown at the selected times of well $i$, and $r_i=\hat p_i-p_i$ its reconvolved pressure error. I tested three interpretations of that squared norm, keeping the reported weight fixed.

$$
R=\phi\sum_i\|r_i\|^2,\qquad
G=\phi\frac{\sum_i\|r_i\|^2}{\sum_i\|d_i\|^2},\qquad
S=\phi\sum_i\frac{\|r_i\|^2}{\|d_i\|^2}.
$$

Here $R$ uses pressure errors in psi, $G$ combines all samples before normalizing and $S$ normalizes each well independently. The last column estimates the extra factor $a$ in $aS$ using the plotted endpoint. The half-sum was considered after seeing the plots.

| Thesis figure | Plotted pressure term | Raw $R$ | Pooled $G$ | Per-well $S$ | $S/2$ | Implied $a$ |
|---|---:|---:|---:|---:|---:|---:|
| 3.4 · single, first node 0.001 h | 4.74e−6 | 44.5 | 1.22e−6 | 1.22e−6 | 6.08e−7 | 3.90 |
| 3.6 · single, 0.01 h | 0.00980 | 76,349 | 0.00208 | 0.00208 | 0.00104 | 4.70 |
| 3.7 · single, 0.00001 h | 1.14e−5 | 93.1 | 2.54e−6 | 2.54e−6 | 1.27e−6 | 4.49 |
| 3.33 · three, unconstrained | 0.00155 | 251,156 | 0.000999 | 0.00305 | 0.00153 | 0.508 |
| 3.36 · three, constrained | 0.00269 | 409,008 | 0.00163 | 0.00496 | 0.00248 | 0.543 |

In Fig. 3.36, the well-level RMS drawdowns are approximately 420, 494 and 521 psi. The corresponding RMS residuals are 0.730, 0.394 and 0.596 psi. Combining the three ranges gives −1.12 to −0.17 psi, close to the thesis’s rounded −1.2 to 0 psi on p. 68. The inferred pressure fractions of the **whole objective** are 92.1% for Fig. 3.33 and 81.3% for Fig. 3.36. Dividing the plotted red term by those fractions gives total objectives of roughly 0.00168 and 0.00331. These totals inherit the red-trace measurement error.

The relative contribution of **each well to the pressure term** tests the denominator separately from any global factor. The three red shades are read bottom to top in well order, an inferred ordering.

| Figure | Plotted shares for wells 1 / 2 / 3 | Per-well normalization | Pooled normalization |
|---|---|---|---|
| 3.33 | 62.6 / 11.5 / 25.9% | 62.1 / 12.3 / 25.6% | 60.0 / 12.4 / 27.7% |
| 3.36 | 61.5 / 12.3 / 26.2% | 60.8 / 12.8 / 26.3% | 58.7 / 12.9 / 28.4% |

The per-well split is closer in both cases, within about one percentage point for every well. The pooled split differs by up to 2.8 points. A single pixel corresponds to about 0.7–0.8 points of the red bars. Sampling and color quantization can affect this comparison.

## How the measurements were made

1. I read the pressure histories from vector paths in Figs. 3.3 and 3.32. Both use 5,000 psia initial pressure. The [inferred step schedules](multiwell-literature.md) supply all source histories. Only shut-in pressures enter this comparison.
2. The recovered derivatives are the solid response curves in Figs. 3.5, 3.8, 3.34 and 3.37. I integrated each piece in log time and superposed all signed jumps. Figure 3.37 corresponds to the higher interference smoothness of Fig. 3.36. I excluded Fig. 3.35 because it lacks a separate matching vector plot. Before the first self node I used unit slope. Where the plotted interference derivative clips below $10^{-7}$, a local log slope of 7 approximates the invisible tail. At the clipping point this contributes approximately $10^{-7}/7$ in pressure per unit rate. For lags just beyond the last path vertex I continued its final slope.
3. Early acquisition times overlap at the resolution of the linear time axis. For the first 30 h after each shut-in I assigned $0,0.001,\ldots,0.020$ h, then multiplied successive times by 1.05, checking the inferred times against the plotted coordinates. The primary selection uses the plotted lag sequence for each well from Figs. 3.38–3.40 as a template for its other buildups, truncating at the shut-in duration and adding the switching instant. For the single well I reused well 1’s template. This produces 450, 340 and 327 samples for wells 1–3. The original selection masks remain unknown.
4. I calibrated the raster objective panel against its y-axis ticks. The red trace location is the weighted center of excess red over green in a narrow window at the last iteration. I counted the red pixels in the last stacked bar, excluding orange constraint pixels. A vertical shift of one pixel changes the inferred pressure term by a factor of 1.08–1.14, depending on the figure. This measures reading resolution only.

Three alternative selections drop the switching instant, keep every other point after the first 0.010 h, or use all plotted pressure vertices. Across all four selections the inferred multiplier is 0.495–0.510 for Fig. 3.33 and 0.541–0.553 for Fig. 3.36. The single-well results depend more on the early samples. For example, Fig. 3.6 gives 4.70–10.70. In Fig. 3.4 the reconstructed RMS error is only 0.010 psi, so even small coordinate errors matter.

**What remains open.** The half-factor could reflect a reporting convention, hidden weighting or sample selection. A global factor applied consistently to every objective term leaves a minimizer unchanged. A pressure-only factor changes the trade-off with smoothing and physical constraints. Matching the displayed pressure term does not establish how the solver weighted its other residuals. Original input masks and at least one evaluation of the authors’ objective at known parameters would resolve this much more directly.

## Reproduce the measurements

Use the original [Imperial PDF](https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content). The [script](../examples/thesis_pressure.py) checks its SHA-256 because its calibration depends on the exact document. Printed page numbers are one less than PDF page numbers. The commands below use Python 3.12 and the package versions tested here. They assume the file is in the local literature directory. The script also accepts a different PDF path and an optional output directory.

~~~sh
python -m pip install numpy==2.3.5 pdfplumber==0.11.9 pypdf==6.21.4 Pillow==13.0.0
python examples/thesis_pressure.py literature/Razminia-K-2021-PhD-Thesis.pdf
~~~

The [case results](../results/thesis_pressure.csv) include all four sampling choices and the [well results](../results/thesis_pressure_wells.csv) contain the primary selection. The CSVs retain extra digits for reproducibility. They contain only aggregate measurements.
