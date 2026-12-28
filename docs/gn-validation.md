# How well does our Gauss–Newton implementation work?

**The numerical checks pass. The physical recovery remains imperfect.** On the same synthetic data and objective, three Gauss–Newton strategies and SciPy’s trust-region solver agree to within 0.11 h on the 1 psi arrival. All four are about **569 h late**. A solver can minimize the specified objective accurately while the regularized curves misrepresent a weak interference signal.

![Drawdown and signed errors for a single source in the synthetic three-well reservoir](gn-validation.png)

[Run the experiment](../examples/gn_validation.py) · [Scores](../results/gn_validation.csv) · [All 1–3 curves](../results/gn_holdout.csv) · [Positive control and trajectory checks](../tests/test_gn_validation.py) · [Comparison with Figure 3.36](gauss-newton.md)

## Independent checks

| Check | What it tests | Result on this installation |
|---|---|---|
| Manufactured responses with analytic integrals | Recover all 48 log derivative parameters for six responses with three linearly independent rate patterns | Both backtracking and diagonal damping agree with the known parameters to absolute tolerance $10^{-8}$. The Jacobian has rank 48. |
| Differentiate the residual | Compare analytic derivatives to directional finite differences including active hinges away from kinks, unequal grids and missing readings | [Unequal grid tests](../tests/test_fig336.py) pass at relative tolerance $10^{-6}$ and absolute tolerance $3\times10^{-8}$. |
| Check each step formula | Compare augmented QR with hand-computed linear cases and a separate SVD calculation, including rejected trials | [Solver tests](../tests/test_gauss_newton.py) and [replay tests](../tests/test_gn_replay.py) pass. |
| Recompute predictions independently | Integrate the fitted log derivatives with 24-point Gauss–Legendre quadrature per interval, then sum dense signed rate jumps without the inverse solver's sparse maps | Largest discrepancy from the analytic residual over the fitted readings and six recorded states was below $2\times10^{-12}$ psi. |
| Check the forward simulator | Compare the reflected image solution with a separated cosine expansion on the same rectangle | [All six pairs](../tests/test_rectangle.py) pass at five late lags. The test allows a small correction for the self-well model. |
| Compare optimizers | Independently minimize the same residual with SciPy trust-region least squares | The four terminal objectives differ by less than $10^{-12}$. They share the residual and Jacobian, checked separately above. |

The manufactured test deliberately supplies enough independent excitations and uses no smoothing or shape penalties. It checks indexing, superposition, log derivatives and the nonlinear update when the answer is identifiable. The reservoir test below challenges the complete regularized reconstruction with a different forward model.

## The synthetic well 1 to well 3 test

We generated new pressures with the [closed-rectangle simulator](three-wells.md) and the same well geometry and operating schedule as the earlier benchmark. We used the [fixed six-curve objective](gauss-newton.md#reconstructing-the-starting-point), including the 5 h starting delay. No curve, objective ordinate or arrival time from the published solution was supplied to the fit. We previously explored parameter choices on the thesis example. Performance on unrelated fields remains an open question.

* **Training** uses 313 own-well buildup pressures and all known rate switches. The 5,000 psia datum is fixed.
* **Withheld measurements** are 840 positive-time observations from the same joint run excluded by the buildup mask. These measure interpolation to other operating periods.
* **Independent prediction** uses a new schedule with only well 1 producing at 1,000 STB/day. The model predicts drawdown and its log-time derivative at well 3. We report $100\|\hat u-u\|_2/\|u\|_2$ on 201 logarithmic lags from 400 to 13,200 h. We solve for the first 1 psi crossing continuously. The simulator gives 2,631.52 h. The approximately 2,649 h inferred from the thesis is a different reference.

| Method and stopping point | Updates | Training RMS, psi | Withheld RMS, psi | 1–3 drawdown error | 1–3 derivative error | 1 psi, h |
|---|---:|---:|---:|---:|---:|---:|
| Structured damping at 50 | 50 | 0.0654 | 5.425 | 113.35% | 46.23% | 1,100 |
| Frozen increments at 50 | 50 | 0.0191 | 1.388 | 5.00% | 4.62% | 2,133 |
| Ordinary Gauss–Newton with halving | 37 | 0.0198 | 1.795 | 15.73% | 8.20% | 3,200 |
| Structured damping continued | 361 | 0.0198 | 1.795 | 15.73% | 8.20% | 3,200 |
| Frozen increments continued | 131 | 0.0198 | 1.795 | 15.73% | 8.20% | 3,200 |
| SciPy bounded trust region | 165 | 0.0198 | 1.795 | 15.73% | 8.20% | 3,200 |

In this solver check only, the Gauss–Newton runs continue beyond the 50-update comparison budget if necessary. At termination no allowed trial gives strict descent and $\|J^T r\|_\infty$ is below $10^{-10}$ for each. SciPy stops on its function tolerance with $\|J^Tr\|_\infty$ about $2\times10^{-7}$. Its count is the number of Jacobian evaluations after initialization. The shared terminal objective is about 0.00054436519. These are numerical stationarity and consistency checks, without a guarantee of global optimality or uniqueness.

**Why report both checkpoints?** With structured damping, stopping at 50 gives an arrival about 1,532 h early. Continuing changes the sign of that error. With frozen increments, the 50-step result actually has better drawdown error on this one schedule than the converged fit, yet still predicts arrival about 499 h early. Selecting an iteration using the known holdout answer would bias the benchmark. A fixed iteration limit cannot substitute for a convergence check.

The remaining discrepancy belongs to this inverse setup, including its sampling, grid, regularization and constraints. These checks do not isolate a single cause. The synthetic result applies to the diagnostic six-curve experiment. The [existing CLI solver](cumming-papers.md) uses a different grid and defaults. No default was changed to make the figure agree.

## Reproduce without PDFs

From the source root with the locked dependencies available, run

~~~sh
uv run --locked python examples/gn_validation.py
uv run --locked --extra plots python examples/plot_gn_validation.py
uv run --locked pytest -q
~~~

The first command regenerates the reservoir simulation, refits the four solvers and writes both CSVs. The tests use a small live positive control and verify the distributed curves and statistics. They do not run the longer four-solver experiment automatically. Linear algebra libraries and precision can affect iteration counts near convergence.
