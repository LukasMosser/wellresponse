# What the convergence plots tell us about the solver

**A penalty on changes of log slope, including the first change from unit slope, gives the most consistent scale across the three single-well experiments.** The implied multipliers span 0.106–0.113. The plots alone cannot establish the original penalty formula, its software normalization or the initial response curves.

These are measurements of [Razminia’s Imperial thesis](https://doi.org/10.25560/97021), specifically Table 3.1 (printed p. 34), the explanation of the diagnostic panels (p. 36), Figs. 3.4–3.8 (pp. 37–41), Figs. 3.33, 3.35 and 3.36 (pp. 64–67), and Eq. (A.30) on p. 199. The [calculation](../examples/cumming_calibration.py) operates independently of the package’s inverse solver.

## Comparing curvature definitions

For each single-well case I fitted 30 equally spaced log-time nodes to the published **recovered derivative** in Fig. 3.5 or 3.8. The first lag is specified. For each trial end lag between 13,000 and 13,700 h, linear least squares gives the node heights. Minimizing the RMS discrepancy in log space gives endpoints between 13,370.58 and 13,370.84 h. The largest RMS discrepancy is $1.23\times10^{-5}$ in $\log_{10}D$. This tests how well the grid represents the drawing. It does not measure accuracy against the reservoir model.

Let $b$ be the successive log-log slopes with the prescribed storage slope 1 prepended. For each candidate penalty $K$, the reported multiplier is $a=B/(0.001K)$, where $B$ is the final blue cost read from the panel and 0.001 is the stated smoothing weight. A common normalization should give similar values of $a$ when changing the first lag.

| Figure | First lag (h) | Blue cost | Slope | Omit first | Angle | Frobenius |
|---|---:|---:|---:|---:|---:|---:|
| 3.4 | 0.001 | 1.09e−4 | 0.1066 | 0.1101 | 0.1515 | 56.6 |
| 3.6 | 0.01 | 1.15e−3 | 0.1061 | 0.2276 | 0.1889 | 76.2 |
| 3.7 | 0.00001 | 1.44e−4 | 0.1125 | 0.1125 | 0.1591 | 36.4 |

- **Slope** sums $(b_{k+1}-b_k)^2$. **Omit first** removes the first summand. In Fig. 3.6 the first fitted segment slopes down at −1.405. Its transition from +1 accounts for 5.78 of the 10.83 total squared slope changes. Omitting it more than doubles the required multiplier.
- **Angle** uses the same sum after applying arctangent in radians to each slope. The thesis describes angles verbally. It gives no explicit stencil in Eq. (A.30).
- **Frobenius** divides the slope sum by the squared Frobenius norm of the slope-change operator on the 30 natural-log time nodes, including the first row. The operator convention follows the [single-well comparison, Eq. 8](https://doi.org/10.2118/102575-PA).

The [fitted diagnostics](../results/cumming_calibration.csv) contain the raw sums and multipliers. Reading the blue line one pixel higher or lower changes its inferred cost by a factor of 1.08–1.14. This and unknown internal scaling limit the distinction between angle and slope penalties. The single-well factors provide no direct calibration of interference smoothing.

## What can be inferred at startup

| Figure | First pressure term | First pressure split by well | First constraint term | Last pressure term |
|---|---:|---|---:|---:|
| 3.33 · unconstrained | 975 | 51.0 / 21.5 / 27.5% | — | 0.00155 |
| 3.35 · constrained | 969 | 49.7 / 23.1 / 27.2% | 18.9 | 0.00535 |
| 3.36 · increased interference smoothing | 984 | 50.7 / 21.9 / 27.4% | 19.2 | 0.00269 |

The initial pressure terms agree with 1,000 within plot precision, including all three single-well runs. The first red bars also show nearly identical shares across the three multiwell runs. With equal weights on each well’s squared residual divided by its own drawdown energy, an exactly zero initial predicted drawdown would contribute equal thirds. The displayed shares conflict with that particular combination. Other choices of starting curves and weights could explain them.

The [2001 single-well method, Eqs. 51–58](https://doi.org/10.2118/71574-MS) supplies one plausible starting model with a constant derivative after the first node. A flat profile gives a squared slope-change sum of 1. Applying the final single-well scale above would predict an initial cost near $1.1\times10^{-4}$. The first blue points in Figs. 3.4 and 3.7 are closer to $3.5$–$3.7\times10^{-5}$. Possible explanations include an already updated first plotted iterate or a different initialization or normalization. The thesis specifies continuation slopes and a convergence threshold. I found no complete initial node vector, update rule or definition of the stopping statistic for this experiment.

## Reproduce the measurements

Use the [original Imperial PDF](https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content), SciPy and the [PDF dependencies](thesis-pressure.md#reproduce-the-measurements).

~~~sh
python examples/cumming_calibration.py literature/Razminia-K-2021-PhD-Thesis.pdf
~~~

The [endpoint readings](../results/cumming_start.csv) use the calibrated vertical tick positions and the center of each color trace near the first and last bars. The three red shades are assigned in well order from bottom to top. The pressure shares sum to one within the red portion. The separate pressure fraction refers to the whole objective. The blue column measures the visible curvature trace. The multiwell charts do not resolve its main and interference components as distinct lines. Blank costs indicate an absent or clipped trace. No individual curve vertices are exported.
