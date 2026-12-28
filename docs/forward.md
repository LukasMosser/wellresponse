# Independent pressure simulation and synthetic recovery

**Question.** Can the inverse code recover a unit-rate derivative and predict another multirate experiment when the pressure generator uses different mathematics? The generator in [`forward/`](../src/wellresponse/forward) uses analytical diffusion solutions, Laplace inversion and conservative radial finite volumes. It never calls the solver’s log-linear kernel, integration, penalties or Jacobians. The two codes share the physical assumptions of causal linear superposition, stationary properties and piecewise-constant production.

[Executed Imperial notebook](../examples/imperial-forward.ipynb) · [2,000 individual fits](../results/forward_trials.csv) · [Grouped results](../results/forward_summary.csv) · [Timing follow-up](clock-benchmark.md) · [Three wells](three-wells.md)

## Generating an experiment

```python
import numpy as np
from wellresponse.forward import RadialWell, simulate, make_case

# Times, pressure, rates and response parameters are dimensionless.
t = np.geomspace(0.01, 10000, 250)
well = RadialWell(storage=2, skin=4)
p = simulate(t, [0, 1000, 2500], [1, 0, 1.5], well, p0=300)
unit_pressure = well.step(t)
D = well.derivative(t)

case = make_case("dual_porosity", "meter_noise", seed=22001)
case.export("dual-22001")  # use a fresh folder
```

The input files are `pressure.csv` and `rates.csv`. Validation times and rates define a new experiment starting at equilibrium. Keep `answers/` separate until scoring. It includes the true derivative and step, true schedule, training and validation pressures without noise, physical parameters and seed. The inverse benchmark also receives the nominal meter scales and knows the calibration policy. To hand a case to a blind tester, pass these scales and that policy separately without revealing model parameters. The export refuses to overwrite an existing directory.

For multiple gauges, use a rate matrix with one column per source on the union of all change times. Carry forward unchanged levels. Supply one response per receiver and source, using `None` for a known disconnected pair. A negative rate corresponds to injection. The pressure convention is

$$
p_i(t)=p_{0i}-\sum_j\sum_m (q_{mj}-q_{m-1,j})\,U_{ij}(t-s_m),\quad q_{-1,j}=0.
$$

All responses vanish for nonpositive lags. A jump at a switch therefore contributes only after that switch. For positive time $D=t\,dU/dt$. When skin is positive with zero storage, a step at zero can produce an instantaneous pressure jump. The regular derivative alone misses this jump. The ten-family suite avoids that combination.

## Back to the Imperial notebooks

The reference revision is `5cff16e0287aeeb0f1017d9228ce6cb048fea3a4` of Lukas Mosser’s notebooks. This is a new Python implementation that retains the equations, parameter pairs and sample grids.

- [Assignment 2](https://github.com/LukasMosser/ipython-notebooks/blob/5cff16e0287aeeb0f1017d9228ce6cb048fea3a4/ICL_FIPM_a_c_gringarten/Flow%20in%20Porous%20Media%20Assignement%202%20-%20Numerical%20Inversion%20Gaver-Stehfest%20Algorithm.ipynb) inverts $K_0(\sqrt{s})/s$ at 31 lags $t_D/r_D^2=0.01$ to $10^4$. Against the exact exponential integral, maximum absolute errors for Stehfest orders 4, 10 and 18 were 0.0208, $8.10\times10^{-5}$ and $6.22\times10^{-6}$. Fixed Talbot order 22 gave $8.80\times10^{-13}$. [Numerical results](../results/imperial_assignment2.csv).
- [Assignment 3](https://github.com/LukasMosser/ipython-notebooks/blob/5cff16e0287aeeb0f1017d9228ce6cb048fea3a4/ICL_FIPM_a_c_gringarten/Flow%20in%20Porous%20Media%20Assignement%203%20-%20Gringarten%20and%20Agarwal%20et.%20al.%20Type%20Curves.ipynb) uses $(C_D,S)$ of $(6620,0.2)$, $(662,1.4)$, $(66.2,2.5)$, $(0.662,4.8)$ and $(6.62\times10^{-6},10.6)$ at 31 lags $t_D/C_D=0.1$ to $10^4$. The maximum absolute finite-radius pressure difference between order-10 Stehfest and Talbot was 0.00518 across 155 samples. We also reproduce the log approximation with $A=C_D e^{2S}=10^4$ and $Z=\ln[2/(1.781\sqrt{s/A})]$ on this scaled time axis. It requires positive impedance at the real inversion nodes. The approximation can differ markedly from a finite-radius solution at small storage. [Numerical results](../results/imperial_assignment3.csv).
- **External curve check.** With $C_D=100$, $S=5$ and a sealing fault 300 well radii away, the simulator agrees with the 21 [digitized model nodes](../digitized/imperial/2001_nodes.csv) from [SPE 71574-MS, Fig. 1](https://doi.org/10.2118/71574-MS) to 0.185% RMS and 0.708% maximum pointwise relative derivative error. This uses published parameters and a small-well image approximation. The comparison is limited by plotting resolution. The [separate reconstruction](../digitized/imperial/README.md) examines the inversion and the inferred pressure times.

Stehfest weights are accumulated as rational numbers and then converted to double precision. The alternating sum remains susceptible to cancellation. The default [fixed Talbot contour](https://doi.org/10.1002/nme.995) uses 22 complex samples with $r=2N/5$, following the [summation convention](https://www.columbia.edu/~ww2040/UnifiedDraft.pdf#page=18). Inverting $s\bar U(s)$ and multiplying by time gives the ordinary log derivative away from jumps. The educational log approximation instead differentiates its finite Stehfest sum directly. Neither inversion rule is a general accuracy guarantee for arbitrary transforms.

## Physics and sampled parameters

Parameters are dimensionless except for separately documented field-unit examples. Ranges marked log use independent log-uniform draws. Other ranges are uniform.

| Family | Response and variation |
|---|---|
| `line_source` | Observation radius 0.5–1.5 log. For $x=r^2/(4t)$, $U=E_1(x)/2$ and $D=\exp(-x)/2$. See [Theis](https://water.usgs.gov/ogw/pubs/Theis-1935.pdf#page=3). |
| `finite_radius` | Unit-radius well, no skin or storage. Schedules vary. |
| `storage_skin` | $C_D$ 0.15–8 log, $S$ 0.3–6. |
| `sealing_fault` | Add the line-source image at $2d$, $d$ 6–26 log. The late plateau doubles. A fixed-pressure plane uses the opposite sign and is available separately. |
| `parallel_faults` | Two sealing planes at distances 4–16 and 7–24 log. Sum the reflected lattice out to negligible Gaussian tails. The late log derivative has a half slope. |
| `closed`, `constant_pressure` | Circular reservoir of radius 18–60 log with zero outer flux or fixed pressure. $C_D$ 0.2–3 log, $S$ 0.3–3, 112 radial intervals. [Finite-volume equations and tests](radial.md). |
| `dual_porosity` | Warren–Root pseudosteady exchange, $\omega$ 0.02–0.15 log, $\lambda$ 0.001–0.008 log, $C_D=0.05$, $S=0.25$. [Transfer convention](https://earthsciences.stanford.edu/ERE/pdf/pereports/MS/Bourgeois92.pdf#page=24). |
| `uniform_fracture` | Center of a uniformly producing segment with half-length $a$ 1–5 log. Average the line source over $0<r<a$ to obtain $U=E_1(a^2/4t)/2+\sqrt{\pi t}\,\mathrm{erf}(a/(2\sqrt t))/a$. [Uniform-flux background](https://blasingame.engr.tamu.edu/z_zCourse_Archive/P620_19C/P620_19C_Reading_Portfolio_%28Refs%29/08_SPE_004051_%28Gringarten_Ramey_Raghavan%29.pdf#page=5). |
| `bilinear_fracture` | Reduced finite-conductivity model, $F$ 0.25–3 log. Each Cartesian wing has one-dimensional matrix leakoff, $p''=a^2p$, $a^2=2\sqrt{s}/F$, $-p'(0)=\pi/F$ for unit transformed flux and a sealed tip at 1. Then $\bar U=\pi/(sFa\tanh a)$. Quarter slope gives way to half slope. This simplified model omits late pseudoradial flow. [Flow regime background](https://es.stanford.edu/ERE/research/geoth/publications/techreports/SGP-TR-135.pdf#page=38). |

For a radial well with time scaled by total storage, let $u=\sqrt{s f(s)}$. A homogeneous reservoir has $f=1$. For pseudosteady transfer the matrix pressure relative to fracture pressure is $\lambda/[\lambda+(1-\omega)s]$. Weighting each continuum by its storage gives

$$
f(s)=\omega+\frac{(1-\omega)\lambda}{\lambda+(1-\omega)s},\quad
Z=\frac{K_0(u)}{uK_1(u)}+S,\quad
\bar U(s)=\frac{Z}{s(1+C_DsZ)}.
$$

The decaying radial solution is proportional to $K_0(ur)$. Its unit-radius flux gives the denominator $uK_1(u)$. The implementation cancels a common exponential using scaled Bessel functions. With the optional fault, add $K_0(2du)$ to $Z$ before applying storage feedback. This is the approximation used in the 2001 check.

For **all 80 circular cases** we repeated the simulation at 224 intervals. Relative RMS discrepancies against the finer mesh for the full derivative and training drawdown were at most 0.0122% and 0.0070% in the closed set, and 0.0355% and 0.0102% with fixed pressure. [Additional checks](../tests/test_forward.py) cover the line-source inverse, limiting slopes, spatial quadrature for a fracture, log-derivative finite differences, agreement of radial diffusion and Laplace solutions, causality, signed rates and disconnected links.

## Scoring the 2,000 fits

[Run the script](../examples/forward_benchmark.py) with `uv run --locked python examples/forward_benchmark.py --workers 3`. For a smoke test append `--seeds 1 --out results/smoke`. The default run uses seeds 22001–22040 in each family. Separate random streams govern physics, schedules, meter errors and stress. Each family and seed combination defines one case shared across five conditions.

Training uses nine periods and 218 observations including 24 logarithmically spaced samples per period, from 0.01 to 98% of period duration. The new schedule has six periods and 128 observations from a separate equilibrium start. Durations are random and rescaled to the same horizon $T$ of 4,500–9,500. Both experiments share a pressure datum drawn from 240–370 and flowing rates drawn independently from 0.65–2.2 interspersed with shut-ins.

* **Clean** fixes the true rates and adds no noise.
* **Meters** adds independent Gaussian pressure errors with standard deviation 0.1% of RMS training drawdown and rate errors with standard deviation 2% of RMS flowing rate. The first flowing level and shut-ins are exact.
* **Gaps** adds to the meter condition 25% random deletion and a contiguous gap of length $0.1T$. The first and last observations remain.
* **Timing** adds to the meter condition independent uniform shifts of ±0.5 on reported switch times after startup. The errors can be 50 times the earliest post-event lag.
* **Drift** adds to the meter condition a linear pressure drift ending at plus or minus ten pressure standard deviations.

All fits estimate the datum and use 31 log-spaced nodes from 0.01 to $T$. The non-clean rate weight is $(\sigma_p/\sigma_q)^2$, with the first rate fixed. The curvature weight is $(\sigma_p/0.35)^2$ and the clean experiment uses 5% of that pressure scale before squaring. The simulator supplies nominal noise scales computed from the underlying signals, even for the clean case. This favorable calibration assumption matters when comparing with the field. The solver gets no reservoir parameters, model class, true derivative, validation pressure or corrected change times.

For each metric, a pass means **less than 5%** normalized RMS error. The derivative metric is $\|\hat D-D\|_2/\|D\|_2$ over the points of a 181-point log grid in $[0.5,T/2]$. The results also include a full-grid error over $[0.01,T]$. Pressure is scored on the new noiseless schedule as $\|\hat p-p\|_2/\|p_0-p\|_2$ with no refit. These ratios emphasize high-amplitude features. The cutoff is an engineering choice. It does not bound every point or prove uniqueness.

| Condition | Derivative passes | Median / p95 derivative error | Pressure passes | Median / p95 pressure error | Failed solves |
|---|---:|---:|---:|---:|---:|
| Clean | 400/400 | 0.088 / 0.534% | 400/400 | 0.006 / 0.026% | 0 |
| Meters | 396/400 | 0.719 / 1.018% | 396/400 | 0.068 / 0.150% | 0 |
| Gaps | 398/400 | 0.834 / 1.204% | 398/400 | 0.085 / 0.199% | 1 |
| Timing | 74/400 | 13.665 / 76.606% | 266/400 | 3.257 / 11.741% | 4 |
| Drift | 396/400 | 1.289 / 1.898% | 396/400 | 0.576 / 0.748% | 0 |

![Two cutoffs applied to the same 2,000 fits](forward-benchmarks.png)

**Keep the failures visible.** The five fits that exhausted 150 evaluations count against both pass rates. Percentiles use returned fits only. All four misses under meter noise alone were bilinear fracture cases, seeds 22013, 22026, 22033 and 22036. Their derivative errors were 179–464% despite the solver returning results. The gap experiment happened to avoid some extreme errors. It does not establish that deleting random data improves recovery.

Timing errors were more pervasive. **193 of 400** shifted cases predicted the new pressure within the cutoff and failed the derivative criterion. This is why the two tests are reported separately. The [fresh-seed timing experiment](clock-benchmark.md) evaluates one possible mitigation. The [connected versus disconnected experiment](interference-benchmark.md) tests a different claim about interference detection.

### Paired automatic smoothing run

Add `--auto-smoothing` to rerun the same cases with [local GCV](../README.md#choosing-the-smoothing-weight). Only the curvature weight changes. The noise scales still determine the meter prior in the four noisy scenarios. The 150-evaluation budget applies to each candidate and to the final refit separately.

Join the [automatic trials](../results/forward_auto_trials.csv) to the [calibrated trials](../results/forward_trials.csv) on `family`, `scenario` and `seed`. The [summary](../results/forward_auto_summary.csv) gives separate pass counts. The README counts a joint pass only when both flags are one on the same row.

The automatic table stores the chosen weight, GCV score, effective degrees of freedom and weighted pressure cost. `smoothing_endpoint` marks either extreme of the attempted range (341 cases). The solver also warns if failed candidates left the winner at the edge of the usable range (19 additional cases). `smoothing_failed` counts excluded candidates. The final fit has its own `status` and `nfev`.
