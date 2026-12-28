# What the plotted interference curves say

In [Razminia’s thesis, Fig. 3.37, printed p. 68][plot], the inferred wells 1–3 constrained response reaches a meaningful interference level **slightly later** than the dashed reservoir model. The [local reconstruction](constrained.md) reaches the same level much earlier. The discrepancy survives two ways of measuring arrival.

## First crossing times

The first comparison uses a directly plotted quantity, $D=dU/d\ln t$, where $U$ is the unit-rate pressure drop. The second asks when an isolated production step of 1,000 STB/d would cause 1 psi drawdown. This is a hypothetical test computed from the curves. The threshold is an engineering choice and does not define a sharp physical onset of diffusion.

| Wells | Quantity | Thesis model, dashed | Thesis constrained, solid | Local simulator | Local full fit | Local buildup fit |
|---|---|---:|---:|---:|---:|---:|
| 1–2 | $D=0.001$ psi/(STB/d) | 340 h | 338 h | 349 h | 340 h | 346 h |
| 1–3 | $D=0.001$ psi/(STB/d) | 1,828 h | 1,859 h | 1,854 h | 966 h | 586 h |
| 2–3 | $D=0.001$ psi/(STB/d) | 848 h | 898 h | 869 h | 811 h | 464 h |
| 1–2 | 1 psi | 510 h | 500 h | 520 h | 499 h | 504 h |
| 1–3 | 1 psi | 2,589 h | 2,649 h | 2,632 h | 1,413 h | 852 h |
| 2–3 | 1 psi | 1,240 h | 1,297 h | 1,252 h | 1,174 h | 671 h |

For 1–3 the plotted 1 psi time differs from the plotted model by about +2.3%. The full and buildup fits differ from the local simulator by about −46% and −68% respectively. At 1,000 h the plotted solid and dashed derivatives are about $4.7\times10^{-5}$ and $2.6\times10^{-5}$ psi/(STB/d). The full fit gives $1.09\times10^{-3}$ and the buildup fit $3.10\times10^{-3}$. These are substantial early errors even though at 7,000 h the full fit and simulator are much closer at 0.061 and 0.058. The thesis itself describes weak sensitivity to small early interference on [p. 65][oil].

## How the numbers were read

Run `.venv/bin/python examples/thesis_curves.py` from the checkout with Poppler's `pdftocairo` on the path. The script uses the [Imperial PDF][pdf] in `literature/Razminia-K-2021-PhD-Thesis.pdf` or a file supplied with `--pdf`. It verifies the [SHA-256](multiwell-literature.md) before reading PDF page 69. It also reads the existing [local results](../results/constrained_curves.csv). The script runs offline without repeating the deconvolution. The grid diagnostic below uses a separate linear spline fit.

* **Styles are explicit.** The caption identifies solid lines as deconvolved derivatives and dashed lines as model responses. The script distinguishes them by SVG dash attributes and calibrates the common path coordinates against nine major lines on each log axis. Grid line residuals must stay below 0.0001 decade. That check concerns axis calibration only.
* **Pair labels are inferred.** The plot has no legend. The red, blue and green self curves have the peak order of wells 1, 2 and 3 in [Fig. 3.36][iterations]. The olive, crimson and magenta cross curves match the early-to-late order of the 1–2, 2–3 and 1–3 traces there, the distance ordering in Fig. 3.31, and the independent simulated arrivals. The PDF draws the six groups in upper-triangular order. The 1–2 dashed trace has two paths. A log-linear bridge joins the gap around 128–141 h. The other eleven traces each have one path.
* **Pressure requires integration.** For each visible segment with log slope $b$, use $D(t)=D_i(t/t_i)^b$. Its unit pressure increment is $D_i[(t/t_i)^b-1]/b$, or $D_i\ln(t/t_i)$ for $b=0$. We start at zero accumulated drawdown at the first visible point near $D=10^{-7}$. Allowing 0.001 psi to have accumulated below the plot changes each inferred crossing by less than 0.7 h. This sensitivity check does not bound all plotting or modeling errors. Independent numerical quadrature at the six crossing times reproduced 1 psi to within $10^{-12}$ psi.
* **Local estimates use the 201 saved samples.** We interpolate log derivative or log positive pressure drop against log time. The independent [arrival diagnosis](../examples/arrival_diagnosis.py) solves continuously and can differ by about an hour. The thesis used buildups. Our local schedule, data and mask were reconstructed separately. The comparisons use the baseline runs throughout.

The [landmark table](../results/thesis_curves.csv) preserves extra digits for reproducibility. Precision of the stored paths does not establish accuracy of the original simulator or its pressure samples.

## Grid and hidden slopes

The [grid diagnostic](../results/thesis_curves_knots.csv) projects each solid path onto straight segments in log-log coordinates. We assume 30 log-spaced knots from 0.001 h for self curves or 1 h for interference, through a fitted endpoint between 13,000 and 13,700 h. We add knots at 17,000 and 1,340,000 h. The graph ends near 100,000 h, so the actual final knot cannot be inferred. Minimizing unweighted RMS error at path vertices gives apparent endpoints near 13,370 h for 1–1 and 1–3, 13,300 h for 1–2 and 2–3, and 13,200 h for 2–2 and 3–3. Errors span 0.000055–0.000117 decade. Placing all 30 knots uniformly through 1,340,000 h instead gives 0.0025–0.0060 decade. The two extra knots are a reconstruction. Several choices of unseen knots could give the same plot.

For 1–3, the first 18 finite intervals lie entirely below the plot. The first three visible slopes are about 7.07, 6.44 and 5.82. If the hidden slopes decrease in equal steps from the reported startup slope of 20, back-integration gives $\ln D(1\,\mathrm h)\approx-96$. For 1–2 and 2–3 the same calculation gives approximately −70 and −85. These are **assumed continuations**. They motivate testing numerical floors and curvature choices together. They do not establish the actual early values.

## What can be inferred about weighting

[Table 3.1][defaults] gives $\phi=1000$, $\gamma=0.001$ and $\lambda=0.001$. [The oil example][oil] increases the interference $\lambda$ to 0.01. [Appendix A, Eq. A.30][angles] describes smoothing through angles between adjacent lines. [Eqs. A.43–A.44][objective] sum over ordered pairs and add a weighted shape term. The text leaves the implementation of that term and numerical normalizations unspecified.

We can check orders of magnitude against the raster in [Fig. 3.36][iterations]. In the 923 × 776 embedded image the middle graph has zero near pixel row 456.5 and about 17.55 pixels per decade. Its final red pressure trace near row 501–502 implies a contribution around 0.0028. The orange constraint trace near row 539 implies about 0.000020. Of the final stacked bar's roughly 150 pixels, about 122 are pressure and 26–27 are combined curvature, implying combined curvature around **0.0006**. These are approximate visual readings. A single pixel changes a log-axis estimate by about 14%. The traces cannot identify a unique scaling. In particular, a pressure term $(1000/2)\sum_i\frac{\mathrm{SSE}_i}{\sum_k(\Delta p_{ik})^2}$ with the denominator taken separately for each well could reflect a global half factor or pressure-specific scaling.

The [candidate costs](../results/thesis_curves_penalties.csv) apply the reported weights to the fitted solid curves. All rows below count cross curves twice. The final two columns show the sum and its value if a global factor of one half applies.

| Squared changes | Missing cross slopes | Self | Cross | Combined | Half combined |
|---|---|---:|---:|---:|---:|
| Angle in radians | Omit | 0.002129 | 0.002718 | 0.004847 | 0.002423 |
| Angle in radians | Equal slope increments | 0.002129 | 0.002758 | 0.004888 | 0.002444 |
| Slope | Equal slope increments | 0.003177 | 0.853037 | 0.856214 | 0.428107 |
| Normalized slope | Equal slope increments | 0.0000051 | 0.0005024 | 0.0005075 | 0.0002537 |

For segment slopes $b_k$, the angle calculation uses $\arctan b_k-\arctan b_{k-1}$. The normalized slope calculation divides slope changes by the Frobenius norm of the operator mapping log ordinates to slope changes on the complete natural-log grid, including the first slope row. Equal increments minimize the sum of squared slope changes between two fixed slopes. This makes the last row a conditional minimum under that grid, endpoint and startup model. Its unhalved value is close to the plotted order of magnitude. Even omitting hidden cross segments and halving the cost of the angle formula gives a larger value. This points to a difference in scaling or curvature definition. It does not identify which formula the original software used.

For a separate shape check, the inferred minimum 3–3 slope is about −1.146. Its squared excess below −1 contributes about $2.13\times10^{-5}$ with $\gamma=0.001$. The visible cross and extrapolated common-line terms under [our conventions](constrained.md) add roughly $6\times10^{-8}$. This is consistent in scale with the orange line. Crossing tests omit hidden intervals and the common-line test depends on the assumed last knot. The chart alone cannot validate the component penalties.

[pdf]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content
[plot]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=69
[oil]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=66
[iterations]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=68
[defaults]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=35
[angles]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=200
[objective]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=204
