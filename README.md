# WellResponse

[![CI](https://github.com/LukasMosser/wellresponse/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LukasMosser/wellresponse/actions/workflows/ci.yml) · [Releases](https://github.com/LukasMosser/wellresponse/releases) · [Report an issue](https://github.com/LukasMosser/wellresponse/issues/new/choose) · [Contributing](CONTRIBUTING.md)

WellResponse estimates a well’s unit-rate pressure response from a changing production or injection history, then predicts pressure under a new schedule. This [MIT-licensed](LICENSE) Python library can also **fit several wells jointly and adjust uncertain rates**. A correction to a source’s rate is shared by every gauge that sees that source.

Import **`wellresponse`** in Python or use **`wr`** on the command line. From the source tree, run the bundled Imperial example with [uv](#run-locally).

```sh
uv run --locked wr run examples/cases/imperial.json -o imperial-fit
```

Open `imperial-fit/summary.json` for the results of both fits. To fit your own data, see the [two-CSV guide](docs/cli.md) or the [JSON case format](docs/run.md).

[Scientific basis](#scientific-basis) · [Choose smoothing](#choosing-the-smoothing-weight) · [Open solver benchmark](#open-solver-benchmark) · [Software comparison](#comparison-with-other-software) · [Run a case](#run-a-case) · [Install](#run-locally) · [Python example](#python-example) · [Validation](#what-the-tests-establish)

## Scientific basis

**Forward model.** Let $U_{ij}(u)$ be the pressure drop at gauge $i$ after well $j$ starts producing at unit rate, with $U_{ij}(u)=0$ for $u\leq 0$. For a linear, time-invariant reservoir, each rate change $\Delta q_{jm}$ at time $s_m$ adds a shifted copy of this response.

$$
\widehat p_i(t)=p_{0,i}-\sum_j\sum_m \Delta q_{jm}\,U_{ij}(t-s_m).
$$

**Deconvolution.** Given pressures and rate histories, estimate the unknown responses. For each active pair, the [solver](src/wellresponse/solver.py) represents $z=\ln(dU/d\ln u)$ by straight segments in $\ln u$. This keeps the derivative positive and lets us [integrate each segment analytically](docs/method.md). The objective combines weighted squared pressure errors, optional rate and initial-pressure errors, a smoothness penalty and optional [Cumming-style penalties](docs/cumming-papers.md) on derivative slopes, crossings and late convergence.

**Optimization and validation.** For each trial response, QR variable projection solves for adjustable rate levels and initial pressures. Bounded trust-region least squares updates the response knots using an analytic Jacobian. In a [joint inversion](docs/multiwell-literature.md), different interference signals can cancel at a gauge. We therefore test fitted curves on new rate schedules and compare individual well pairs against an [independent forward simulator](docs/forward.md).

## What is implemented in 0.9

| Task | Implementation | Where to start |
|---|---|---|
| Single-well multirate deconvolution | `fit` implements nonlinear total least squares in the [von Schroeter, Hollaender and Gringarten](https://doi.org/10.2118/71574-MS) method family. Choose slope or curvature smoothing and optionally estimate initial pressure and nonzero rates. | [Equations](docs/method.md) · [Notebook](examples/wellresponse.ipynb) · [CSV command](docs/cli.md) |
| Joint multiwell deconvolution | `fit_multiwell` estimates each well’s own response and the effects of other wells together. It supports passive gauges, known disconnected pairs, optional reciprocity, missing pressure samples and interval averages. | [Producer and injector](examples/two_wells.py) |
| Constrained multiwell deconvolution | Use `fit_multiwell` with `reciprocal=True` and `MultiwellConstraints` to choose separate grids and smoothing for self and interference responses. Soft penalties control slopes, crossings and optional late convergence. This mode needs a fully connected group with one gauge per source in matching order. | [Cumming equations and assumptions](docs/cumming-papers.md) · [Three-well example](docs/constrained.md) |
| Simulation and validation | `forward.simulate` and `forward.make_case` generate independent pressure histories. The examples test new rate schedules and isolate one source at a time. | [Forward models](docs/forward.md) · [Interference tests](docs/interference-benchmark.md) |

The [Gauss–Newton iterator](src/wellresponse/gauss_newton.py) is a separate diagnostic tool used in the [damping experiments](docs/gauss-newton.md). The fit functions and CLI use the trust-region solver described above.

## Choosing the smoothing weight

For an ordinary single-well or joint fit, try **`smoothness="auto"`** when the aim is to predict pressure. The [two-CSV CLI](docs/cli.md) accepts `--smoothness auto` and [JSON runs](docs/run.md) accept `"smoothness": "auto"`. Omitting the option keeps the original weight of 1. Constrained multiwell fits still require separate numerical weights for self responses, interference and shape penalties.

~~~python
import numpy as np
from wellresponse import fit
from wellresponse.forward import make_case

case = make_case("dual_porosity", "meter_noise", seed=31001)
grid = np.geomspace(0.001, case.t[-1], 31)
# Isolate pressure noise by keeping the simulated rates and datum fixed.
model = fit(case.t[1:], case.pressure[1:], case.true_starts, case.true_rates,
            grid, p0=case.p0, smoothness="auto")
print(model.smoothness, model.warnings)
for trial in model.smoothing_path:
    print(trial.smoothness, trial.effective_df, trial.score, trial.error)
~~~

**Why 1 oversmooths these cases.** On a grid with log spacing $h$, the curvature penalty is $\lambda[(\Delta z_0/h-1)^2+\sum_k(\Delta^2 z_k)^2/h^2]$. The first term favors wellbore storage and the rest penalize changes of slope. Matching the interior coefficient of 0.01 in [the open comparison](#open-solver-benchmark) requires $\lambda=0.01h^2$, about 0.00278. The default therefore penalizes the same curvature **349–382 times more strongly**. Pressure units matter too. Multiplying pressure by ten multiplies unweighted squared pressure errors by 100 and leaves slope changes unchanged.

On the 50 noisy fixed-datum cases, changing only that weight from aligned to default reduced median squared roughness from 1.10 to 0.237 and raised the training pressure RMS from 0.00540 to 0.0211. The bias persists on clean data. The largest losses occur where the response bends sharply, particularly near a constant-pressure boundary or a dual-porosity transition. A smoother response can still help on individual histories.

**How automatic selection works.** Each candidate fits the observed history. [Generalized cross-validation](https://doi.org/10.1080/00401706.1979.10489751) (GCV) balances weighted pressure error against the effective number of fitted parameters. The selector uses neither the simulator’s derivative nor the second schedule. It selects one shared weight for `curvature` or `slope`. Meter and datum priors remain user inputs.

![Pressure prediction errors by reservoir family and automatic curvature weights at three noise levels](docs/smoothing.png)

In a [separate noise study](results/smoothing_noise.csv), 30 new histories each received the same error pattern at three amplitudes. As noise rose from 0.01% to 0.1% to 1% of RMS drawdown, the median selected weight rose from $2.65\times10^{-6}$ to $8.88\times10^{-4}$ to $0.0872$. It increased at both steps in 28 of 30 histories. Median pressure errors on the new schedules were 0.00541%, 0.0330% and 0.238%, respectively. These synthetic results assume correctly timed rates.

<details>
<summary>GCV formula, search range and diagnostics</summary>

For $n$ observed pressures, we minimize the following score over candidate weights.

$$
\mathrm{GCV}(\lambda)=\frac{\mathrm{RSS}_p/n}{(1-d_\lambda/n)^2},
\qquad d_\lambda=\mathrm{tr}\left[J_p (J^\top J)^+ J_p^\top\right].
$$

$J_p$ contains direct, weighted pressure sensitivities to response nodes, adjustable rates and free datums. $J$ appends prior and penalty rows. Bound-active parameter columns are removed. Only pressure readings contribute to $n$ and the residual sum of squares $\mathrm{RSS}_p$. The [implementation](src/wellresponse/smoothing.py) computes the trace with a thin SVD. The [tests](tests/test_smoothing.py) independently assemble the full influence matrix on a small problem.

We center each gauge at its weighted mean, sum the weighted squared deviations and divide by the squared Frobenius norm of the unweighted penalty matrix. We try nine multiples of this scale from $10^{-8}$ through 1 by decades, then test adjacent half-decades inside that range. Each candidate and the final refit use the same initialization. Allow for 11–12 solves. The final `nfev` counts only the refit.

This is a local linear approximation to a nonlinear fit. It assumes pressure errors are effectively independent after weighting. We exclude failed solves and candidates with less than one residual degree of freedom. At least two coarse candidates must be usable. Inspect endpoint warnings and the score curve in `smoothing_path` or `diagnostics.json`. Drift, wrong switch times and poorly separated sources can mislead the selector. Validate individual interference curves separately.

Run `uv run --locked --extra plots python examples/smoothing_study.py` to regenerate the noise study and figure. The study uses seeds 41001–41003 per family and the fixed-rate protocol below.

</details>

## Comparison with other software

**Rate correction** lets uncertain meter readings move during the fit. **Joint multiwell deconvolution** estimates how each source affects each receiver. Combining several shut-ins from one well gives a single response. Multiwell simulation predicts pressures from responses specified in advance.

### Open implementations

| Software | How it fits a response | Rate errors and interference |
|---|---|---|
| **WellResponse 0.9** · [MIT](LICENSE) | Analytic integration of a positive derivative, with linear interpolation in log–log coordinates. The single-well fit includes a wellbore-storage continuation before the first knot. | Rates are fixed by default. Finite rate weights allow nonzero levels to move. Shut-ins stay fixed. Joint fits can share reciprocal responses and impose shape constraints. |
| [welltest-pta 0.1.0](https://welltest-pta.readthedocs.io/en/latest/deconvolution.html) · [MIT](https://github.com/geoharkat/welltest-pta/blob/5aac57d9cab42c047900285d98751066a181eb1a/LICENSE) | [Levenberg–Marquardt fit](https://github.com/geoharkat/welltest-pta/blob/5aac57d9cab42c047900285d98751066a181eb1a/src/welltest_pta/analysis/deconvolution.py#L329-L396) of a log derivative and optional initial pressure with second-difference smoothing. | Rate jumps are fixed. Multiple flow periods yield one well response. |
| [Hamdani’s Well Test Workbench](https://github.com/miroine/well_test_interpretation_app) · [MIT](https://github.com/miroine/well_test_interpretation_app/blob/8d03ed37ac1347dfa5364654ff67c17740c97d10/LICENSE) | The [Python engine](https://github.com/miroine/well_test_interpretation_app/blob/8d03ed37ac1347dfa5364654ff67c17740c97d10/engine/deconv.py#L14-L156) offers a linear nonnegative derivative fit and a nonlinear log-derivative fit with a free early pressure offset. | Both routines use a supplied rate schedule and fit a single response. |
| [WeTeDe 1.0](https://doi.org/10.5880/GFZ.3.4.2021.001) · [GPL-3.0 or later](https://b2find.eudat.eu/dataset/28ddf18b-ee45-50cc-8965-d2aa8b260e54) | The [published geothermal application](https://adgeo.copernicus.org/articles/56/107/2021/) uses variable projection with singular value decomposition. We checked the paper and license record. The code download required sign-in. | The authors sum the two abstraction histories and omit rate estimation at daily resolution. The fit gives one water-level response. |

The review found several open implementations related to the Imperial single-well method. We could not verify another open solver that combines **rate corrections shared across gauges, reciprocal interference curves and Cumming-style shape penalties**.

### Open solver benchmark

We ran **50 synthetic single-well cases** from ten reservoir families through WellResponse, welltest-pta and both Workbench routines. Each received the same fixed rates, switch times and pressure samples. We then changed the rate schedule and predicted a second test without refitting. This tests single-well deconvolution with known rates. Rate correction and multiwell interference are outside the comparison.

Each cell gives the **median relative error** over 50 cases. Lower is better. Pressure errors refer to the new schedule after fitting clean or noisy pressures. Both derivative columns use noisy data. We fixed initial pressure $p_0$ except in the third pressure column. The noise standard deviation was 0.1% of RMS drawdown.

| Solver | Smoothing | Pressure, clean | Pressure, noisy | Noisy, fitted $p_0$ | Derivative, 30 bins | Derivative, 180 bins |
|---|---|---:|---:|---:|---:|---:|
| WellResponse | aligned | 0.0151% | 0.0417% | 0.0448% | 0.273% | 0.395% |
| welltest-pta | aligned | 0.0768% | 0.0837% | 0.0912% | 1.2% | 4.99% |
| Workbench nonlinear | aligned | 0.0146% | 0.0409% | 0.045% | 0.271% | 0.395% |
| Workbench linear | default | 0.067% | 0.0702% | 0.0769% | 0.902% | 4.92% |
| WellResponse | default | 0.234% | 0.236% | 0.285% | 1.33% | 1.31% |
| Workbench nonlinear | default | 0.0137% | 0.0405% | 0.0449% | 0.273% | 0.407% |
| WellResponse | auto | 0.00282% | 0.0346% | 0.034% | 0.312% | 0.53% |

**Automatic smoothing reduced median pressure error from 0.236% to 0.0346%** on the noisy fixed-datum cases. It beat the default on 48/50 histories and aligned smoothing on 40/50. The external routines retain their original settings. With aligned smoothing, our prediction error and nonlinear Workbench’s were close (0.0417% and 0.0409%).

**Pressure and derivative accuracy can favor different weights.** On the fine grid, automatic smoothing raised median derivative error from 0.395% with aligned smoothing to 0.530%, while lowering the 95th percentile from 1.09% to 0.843%. If identifying flow regimes is the goal, inspect derivative stability across plausible weights.

**Derivative resolution matters too.** On the finer grid, welltest-pta and linear Workbench showed larger errors. Both reconstruct pressure linearly within each log-time interval, giving a constant derivative there. Averaging over the original intervals hides some of that difference. Our solver and nonlinear Workbench integrate the log-linear representation analytically and agree closely on both grids with aligned smoothing.

All [1,050 final fits](results/open_comparison.csv) returned finite scores. Of [1,615 GCV candidates](results/open_comparison_gcv.csv), six reached the evaluation limit. The selected weight lay at the edge of the successful search range in 36/150 automatic runs, including 31 clean cases.

Every WellResponse fit flagged a rank-deficient pressure Jacobian, so smoothing helps determine some knots. Nonlinear Workbench emitted overflow warnings during 85 of 300 fits and does not report convergence status. The [WeTeDe code download](https://git.gfz.de/mkuehn/wetede) required sign-in, so its comparison is limited to the published method.

<details>
<summary>Test design, limitations and reproduction commands</summary>

- The [generator](src/wellresponse/forward/cases.py) produced five dimensionless cases per family (seeds 31001–31005). Each fit gets the same 217 positive-time pressures and nine-period rate history. Only pressures are perturbed, using Gaussian noise. The new six-period schedule starts from equilibrium and has 127 positive-time readings.
- Pressure error is $100\|\widehat p-p\|_2/\|p_0-p\|_2$ on the new schedule. For the derivative we compare $\Delta U/\Delta\ln u$ with the simulator over whole intervals inside $[0.5,T/2]$, using the same relative norm. The 30 intervals are the common fitting grid from 0.001 to test duration $T$. The 180 intervals span 0.01 to $T$ and also test interpolation within fitted segments. These are two views of the same fits.
- **Aligned** sets the coefficient of $\sum_k(\Delta^2 z_k)^2$ to $\nu=0.01$ relative to unweighted pressure error. With log spacing $h$ and $n=217$ readings, use `smoothness` $=\nu h^2$ here, [`nu`](https://github.com/geoharkat/welltest-pta/blob/5aac57d9cab42c047900285d98751066a181eb1a/src/welltest_pta/analysis/deconvolution.py#L350-L383) $=\nu$ in welltest-pta (also its default), and [`lam`](https://github.com/miroine/well_test_interpretation_app/blob/8d03ed37ac1347dfa5364654ff67c17740c97d10/engine/deconv.py#L106-L156) $=\sqrt{\nu/n}/0.0125$ in nonlinear Workbench. Our first-slope penalty remains active. Workbench fits a free early offset. Linear Workbench smooths the derivative directly. **Default** means only the smoothing control stays at its default (1 here, 0.5 in Workbench). Initial guesses, early-time behavior and stopping rules differ.
- The [comparison script](examples/compare_open.py) reproduces each solver’s fitted pressures from its response to within $10^{-8}$ before scoring. The first knot precedes the first positive observation at 0.01. The typical pressure sensitivity ranks were 28 of 31 with fixed initial pressure and 29 of 32 when estimating it. Three automatic fits had lower ranks. The published CSV records warnings and solver status for every fit. We used Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.2.

Print the table from the bundled CSV with `uv run --locked python examples/compare_open.py --summary-only`. To rerun the fits from the source root, use these revisions in fresh directories. Only the numerical modules are loaded. No third-party code is bundled.

~~~sh
git clone https://github.com/geoharkat/welltest-pta.git ../welltest-pta
git -C ../welltest-pta checkout --detach 5aac57d9cab42c047900285d98751066a181eb1a
git clone https://github.com/miroine/well_test_interpretation_app.git ../workbench
git -C ../workbench checkout --detach 8d03ed37ac1347dfa5364654ff67c17740c97d10
uv run --locked --extra field python examples/compare_open.py \
  --pta ../welltest-pta --workbench ../workbench --out results/open_rerun.csv
~~~

</details>

### Commercial and restricted-license tools

| Software | Documented capabilities | How they compare |
|---|---|---|
| [KAPPA Saphir](https://www.kappaeng.com/software/saphir) | Fits buildups with a common initial pressure or a reference buildup. Also supports [multiwell deconvolution in Saphir 5](https://www.kappaeng.com/documents/flip/dda560/) (v5.60, §3.D.7). | The closest documented multiwell match in this review. The [v5.50.01 manual, pp. 96–98](https://blasingame.engr.tamu.edu/z_zCourse_Archive/P613_23A/P613_Reference/%5B2022%5D_PTA_Kappa_DDA_Book_%5B20221110_v5.50.01%5D_%28Houze_etal%29_%28pdf%29.pdf#page=96) describes rate and pressure errors, reciprocity, separate self and interference curvature terms and late convergence. |
| [S&P Global WellTest 2024.1](https://www.ihsenergy.ca/support/documentation_ca/WellTest/content/html_files/analysis_types/deconvolution_analysis.htm) | The [objective](https://www.ihsenergy.ca/support/documentation_ca/WellTest/content/html_files/reference_materials/deconvolution_theory.htm) combines pressure error, optional rate adjustment and curvature. | Direct overlap with the single-well fit. The cited workflow does not establish joint interference inversion. |
| [WTS PIE](https://welltestsolutions.com/pieinfo/pie_versions.htm) | Ultra includes von Schroeter/Levitan deconvolution with gas-depletion corrections. The free Reader omits deconvolution. | Multiwell simulation in Full is a forward calculation. This library assumes linear, time-invariant superposition and does not implement PIE’s gas-depletion treatment. |
| [Subterranea ConvEx](https://www.subterranea.tech/reading-materials) and [PolyGon XPress](https://www.polykod.com/polygon/) | Both describe multiwell deconvolution. | The public descriptions do not establish identical penalties, rate adjustment or optimizer behavior. |
| [PetroLaplace](https://github.com/pablo-eav/petrolaplace/blob/02c600119439125997c55b37155901873927857d/README.md) | Direct Toeplitz–Tikhonov deconvolution. | A different inverse formulation with [separate academic and commercial terms](https://github.com/pablo-eav/petrolaplace/blob/02c600119439125997c55b37155901873927857d/LICENSE). |
| [utpgetools](https://github.com/bRunquist/utpgetools-package/blob/712d284922d21bac15b931aec3abef330f5527b9/README.md#license) | [Bounded linear least squares](https://github.com/bRunquist/utpgetools-package/blob/712d284922d21bac15b931aec3abef330f5527b9/utpgetools/well_testing.py#L1765-L1805) with smoothing. | The source is visible under a custom academic license. This routine fits nonnegative response values directly. |
| [GraphSolve](https://github.com/DataInsightsAI/graphsolve-sdk/blob/main/docs/reference/tools/well_test.md#welltest_deconvolve) | A hosted von Schroeter operation for multirate histories. | The [public SDK](https://github.com/DataInsightsAI/graphsolve-sdk#getting-an-api-key) calls a commercial API. Only the client code was available for inspection. |

[Imperial’s adoption history](https://impact.ref.ac.uk/casestudies/CaseStudy.aspx?Id=42155) also records the method in Weatherford PanSystem and Fekete FAST. It does not specify what current builds expose.

**Evidence and limits.** This December 2026 review uses source code, publications and vendor documentation. The numerical comparison above covers only the named open routines. We did not benchmark commercial software. This package does not implement separate Levitan or Ilk solvers. The [original Imperial starting vectors, curvature normalization and optimizer settings](docs/gauss-newton.md) remain unresolved.

## Run a case

From the [installed source tree or unpacked ZIP](#run-locally), choose a fresh output folder for each case.

```sh
uv run --locked wr run examples/cases/cumming-papers.json -o paper-study
uv run --locked wr run examples/cases/cumming-example1.json -o example1
uv run --locked wr run examples/cases/cumming.json -o slope-study
uv run --locked wr run examples/cases/three-wells.json -o comparison
uv run --locked wr run examples/cases/imperial.json -o imperial
uv run --locked wr run examples/cases/forward.json -o simulation
```

Start with `paper-study/summary.json` for independently simulated inputs. To use the original PDF, see [replaying the digitized buildups](docs/cumming-papers.md#reproduce). The separate [2,000 h test](docs/cumming-example1.md) uses Example 1 of the papers. The [slope study](docs/cumming.md) uses `slope-study`. The [executed notebook](examples/constrained-multiwell.ipynb) walks through the earlier baseline.

Successful inverse jobs in [`wr run`](docs/run.md) export response curves, pressure and rate histories, drawdown by source, penalty residuals, singular values and an optional independent prediction. Each case directory includes a replayable case and copies of the input files. [Forward jobs](docs/forward-cli.md) generate synthetic histories for testing.

## Recovering interference from well 1 at well 3

In the [three-well simulation](docs/three-wells.md), switching on the [shape penalties at fixed grids and smoothing](docs/constrained.md) reduced the isolated 1–3 drawdown error from 99.55% to 20.68% and the derivative error from 98.94% to 8.88%. The simulated signal arrives later than the estimate. Removing the common late line loses this response. That condition assumes connectivity, so use independent evidence before inferring a connection.

The [arrival analysis](docs/arrival.md) compares 40 synthetic refits with [four refits of reconstructed thesis buildups](docs/thesis-refit.md). When well 1 produces alone at 1,000 STB/day the full-history baseline predicts 1 psi at well 3 about 1,219 hours early. Read the [pressure normalization evidence](docs/thesis-pressure.md), [derivative and penalty analysis](docs/thesis-curves.md) and [implementation guide](docs/constrained.md) for the assumptions.

![Timing comparison and the cancellation of pressure errors at gauge 3](docs/arrival.png)

## Generate independent tests

The [forward models](docs/forward.md) build on [Lukas Mosser’s Imperial assignments](examples/imperial-forward.ipynb). They generate unit responses by analytical diffusion, Laplace inversion or [radial finite volumes](docs/radial.md). Multirate and multiwell pressure simulations sum signed rate jumps directly. The generator is independent of the inverse discretization.

```python
from wellresponse.forward import make_case

case = make_case("sealing_fault", "clock", seed=22001)
case.export("fault-22001")  # use a new folder, answers are kept separate
```

The [2,000 single-well fits](results/forward_summary.csv) cover 400 simulations across ten reservoir families, each under five measurement conditions. Both relative RMS errors were below 5% for 400/400 clean and 396/400 meter-noise cases, scored on the [interior derivative window and a new pressure schedule](docs/forward.md#scoring-the-2000-fits). The meter-noise tests use calibrated noise scales and a known first flowing rate and fixed zero rates during shut-ins. Perturbing switch times by up to 0.5 time units reduced derivative passes to 74/400. In a [separate timing study](docs/clock-benchmark.md), omitting readings near uncertain switches helped when the initial drawdown was accurately timed.

![Pass counts by reservoir family, measurement condition and evaluation criterion](docs/forward-benchmarks.png)

### Stress tests with automatic smoothing

We reran [the calibrated baseline](results/forward_trials.csv) and [automatic selection](results/forward_auto_trials.csv) on identical cases. Both fits estimate initial pressure. The baseline uses the simulator’s noise scale to set smoothness. Both runs use the same calibrated meter weights on non-clean cases. A pass requires **both** the new-schedule pressure error and the interior derivative error to be below 5%. Each row contains 400 cases. Failed fits count as misses.

| Measurement condition | Calibrated passes | Automatic passes |
|---|---:|---:|
| Clean | 400 | 400 |
| Pressure and rate noise | 396 | 400 |
| Noise and missing readings | 398 | 400 |
| Noise and pressure drift | 396 | 400 |
| Noise and switch-time errors | 73 | 93 |

All 2,000 automatic fits returned results. Of 21,620 candidate fits, 375 were excluded. The selected weight was at the edge of the successful range in 360 fits. **Switch timing remains the main failure mode.** Automatic smoothing brought median derivative error down from 13.7% to 12.0% in that group. For correctly timed meter noise, median derivative error rose slightly from 0.719% to 0.752%. See the [automatic summary](results/forward_auto_summary.csv) for each metric and family.

**Multiwell caution.** In a [three-well reconstruction](docs/three-wells.md) based on an Imperial thesis, a 0.039 psi joint pressure RMSE concealed nearly 100% prediction error from well 1 to well 3 when tested separately. In [paired interference trials](docs/interference-benchmark.md) the calibrated approach detected 68/128 connected pairs and flagged 2/128 disconnected pairs. Rank and optimizer warnings remain. See the [multiwell paper search and constraint equations](docs/multiwell-literature.md).

After installing, run these commands from the project root to regenerate the benchmark tables. For a short single-well run add `--seeds 1 --out results/smoke` to the first command.

```sh
uv run --locked python examples/forward_benchmark.py --workers 3
uv run --locked python examples/forward_benchmark.py --workers 3 --auto-smoothing
uv run --locked python examples/clock_benchmark.py --workers 3
uv run --locked python examples/interference_benchmark.py --jobs 3
uv run --locked python examples/imperial_three_wells.py
uv run --locked python examples/three_well_recovery.py
uv run --locked python examples/constrained_three_wells.py
```

## Published single-well reconstruction

![Reconstructed observations and comparison of fixed and adjustable rates](docs/imperial-comparison.png)

## Run locally

From the project root, use Python 3.10 or later. The numerical package depends on NumPy and SciPy. These commands install it in a local environment and run the test suite and a two-well experiment.

```sh
uv sync --locked --all-extras
uv run --locked wr --version
uv run --locked pytest -q
uv run --locked python examples/two_wells.py
```

With pip, use `python -m pip install -e ".[field,plots]" pytest` in a virtual environment. Open the notebook in a Python kernel with these dependencies. Run `wr --help` for single-well fits and `wr run --help` for case files. You can also invoke the CLI with `python -m wellresponse`.

**Upgrading from welltest-deconv.** Reinstall from this checkout, change Python imports from `welltest_deconv` to `wellresponse` and replace the old command with `wr`. CSV inputs and JSON case files work unchanged. New run summaries use `versions.wellresponse`. The 0.9 benchmark tables use the new project name and retain the original scores.

For a direct CSV fit, choose a fresh output directory.

```sh
wr digitized/imperial/2002_pressure.csv digitized/imperial/2008_table1.csv \
  --time-col time_inferred --pressure-col p_red_5pct --rate-col q_measured \
  --p0 60 --first-lag 2 --nodes 21 --initial 0.5 \
  --rate-weight 44.8676 --smoothness 1.21351 --output my-fit
```

Use `uv run --locked wr` in place of `wr` if the local environment is not active. The command writes `pressure.csv`, `rates.csv`, `response.csv` and `diagnostics.json`. The final interval in the input persists until the last sample. Keep earlier flow periods even when fitting selected buildups.

## Python example

```python
import numpy as np
from wellresponse import fit

def table(name):
    return np.genfromtxt(f"digitized/imperial/{name}.csv", names=True, delimiter=",")

p = table("2002_pressure")
q = table("2008_table1")
model = fit(
    p["time_inferred"], p["p_red_5pct"], q["start"], q["q_measured"],
    np.geomspace(2, 200_000, 21), p0=60, rate_weight=44.8676,
    smoothness=1.21351, initial=0.5,
)
print(model.terms, model.warnings)
print(model.rates)
print(np.max(abs(model.rates - q["q_onur"])))  # about 0.000023
prediction = model.predict([100, 1000, 3000], starts=[0, 500], rates=[1, 0])
```

- Positive rates produce, negative rates inject. All series use a shared time origin and consistent units. `grid` contains positive **elapsed lags**, covering the largest prediction lag. The solver refuses late extrapolation.
- Default rates are fixed. A positive finite `rate_weight` lets measured nonzero levels move. Give one weight per interval and use `np.inf` for independently calibrated rates. The model always fixes measured zeros. Omit `p0` to fit it. Weights multiply squared residuals. Inverse variances give the usual noise scaling.
- `model.derivative` estimates $dP/d\ln t$. `model.unit_pressure` is the integrated unit-rate drop at the same nodes. Residuals equal observed minus predicted pressure. A new schedule passed to `predict` replaces the complete history. Supply both past and future rates to continue an ongoing test.
- The default `penalty="curvature"` follows the later Imperial formulation as described by [Onur et al., SPE 102575-PA](https://doi.org/10.2118/102575-PA). The alternative `penalty="slope"` follows the original [SPE 71574-MS](https://doi.org/10.2118/71574-MS) normalized first-slope penalty. The printed benchmark settings are specific to their data.

## Multiwell extension

`fit_multiwell` accepts a pressure matrix with one column per gauge and a rate matrix with one column per source. Each source uses the same interval starts. Missing pressures can be NaN. Missing rates require an explicit history model. Use `receiver_sources` to assign each gauge to a source, or -1 for a passive gauge. A boolean `connected` matrix can fix absent links to zero. Choose `reciprocal=True` only when units, rate definitions and physics justify a common response between two directions.

```python
from wellresponse import fit_multiwell

# pressures.shape == (len(times), 2), rate_levels.shape == (len(starts), 2)
joint = fit_multiwell(times, pressures, starts, rate_levels, lag_grid,
                      receiver_sources=[0, 1], reciprocal=True,
                      rate_weight=weights, smoothness=0.003)
interference = joint.derivative[0, 1]  # source 1 acting on gauge 0
```

[Run the complete example](examples/two_wells.py). In ordinary mode the early cross-well derivative grows quadratically with lag. The [constrained mode](docs/constrained.md) implements the three shape conditions described in Razminia’s thesis, with a default early interference power of 20. See the [shared pressure model](docs/method.md) for details on rate corrections and datums.

![Known and recovered pair responses](docs/two-well-recovery.png)

## What the tests establish

**Numerical verification.** The [public constrained solver](tests/test_constrained_benchmark.py) recovers all 18 derivative knots in a uniform-depletion test with a known answer. The [diagnostic Gauss–Newton tests](tests/test_gn_validation.py) recover all 48 parameters of a separate noiseless problem with independent rate patterns. Both are deliberately identifiable cases.

**Physical prediction.** In the [independent three-well check](docs/gn-validation.md), three Gauss–Newton variants and SciPy agree on the terminal objective to within $10^{-12}$. All predict 1 psi at well 3 after about 3,200 h of production from well 1. The simulator gives 2,632 h. Training pressure RMS is 0.0198 psi, compared with 1.795 psi on 840 withheld readings. The shared objective still permits a **569 h timing error**.

**Agreement with published work.** A [different fit to digitized thesis buildups](docs/cumming-papers.md) predicts 2,637 h against about 2,649 h inferred from the published fitted curve. The [42 digitized states of Figure 3.36](docs/fig336.md) reveal larger discrepancies. Several [Gauss–Newton variants](docs/gauss-newton.md) reproduce the initial 47% curvature drop, but the longest simultaneous match of all three costs within one chart pixel lasts only through update 2. For that sequence, keeping the damping matrix fixed and varying only the damping strength leaves the third full step’s pressure cost above 190. The figure gives about 100.

![Pressure, curvature and constraint trajectories for two Gauss–Newton replays](docs/gn.png)

| Experiment | Result | What remains uncertain |
|---|---|---|
| [Imperial reconstruction](digitized/imperial/README.md) | Largest difference from Onur's eight fitted flowing rates was 0.000023. | Times are inferred from a repeated plotting pattern. Pressure sensitivity rank is 26 of 29. |
| [100 synthetic trials](docs/synthetic-recovery.md) | Independently fixing the first rate reduced median prediction RMS on another schedule from 1.866 to 0.075 psi. | All trials use the same generating response and schedules. |
| [Two gauges](examples/two_wells.py) | A joint fit predicted a new synthetic schedule with 0.0367 bar RMS. | Long-lag interference remains biased even with a good pressure prediction. |
| [Volve field comparison](docs/volve-validation.md) | With the observed rates supplied, single-source and seven-source MAE were 11.48 and 12.69 bar over 93 days, 23.05 and 19.79 bar during four shutdowns. | The four gauges were fitted separately. All seven-source fits reached the imposed derivative limit. A disconnected source appeared active in the synthetic control. |

For the 100-seed run use `uv run --locked python examples/synthetic_recovery.py`. For the field experiment, supply the unmodified [Equinor workbook](https://github.com/equinor/ref-class-concept-select/blob/main/volve/production_data/Volve%20production%20data.xlsx) separately and run `uv run --locked --extra field python examples/volve_validation.py "/path/to/Volve production data.xlsx"`. The experiment uses daily volume proxies and interval-average pressures. These scripts regenerate their corresponding CSV files in `results/`.

![Volve holdout results and bound sensitivity](docs/volve-holdout.png)

## Scope and provenance

See the [automation guide](docs/automation.md) for CI, issue triage and release checks. Use [private reporting](SECURITY.md) for security concerns. Share synthetic data when reporting numerical discrepancies.

The core solver, commands, examples and tests are original code under the [MIT license](LICENSE). The numerical reconstruction is included for research and comparison. Source papers, plotted data and third-party field data retain their respective terms. The packaged software contains no external PDF or Volve workbook. Consult source terms before redistributing benchmark or field material. No commercial software is required.

The numerical code has a dense nonlinear solve and is intended for moderate problem sizes. Select rate intervals and nodes deliberately. Check fitted rates, singular values, bound hits and sensitivity to tuning. Neither local rank nor optimizer success proves reservoir connectivity.
