# Can Gauss–Newton reproduce Figure 3.36?

For the numerical checks and the independent three-well prediction errors, see [validation against known solutions](gn-validation.md). This page compares the algorithm with a published optimization trace.

**We can reproduce the first curvature drop in several ways. None of 20 replays reproduces the trajectory.** The closest sequence of consecutive matches comprises the initial point and two updates. Matching means all three weighted costs are within one vertical pixel at the corresponding state. The pressure contributions by well already differ at the beginning.

![Three cost histories and maximum error at the first four states](gn.png)

[Scores](../results/gn_scores.csv) · [Each state against the figure](../results/gn_comparison.csv) · [All accepted updates](../results/gn_trace.csv) · [Initialization and scalar bounds](../results/gn_starts.csv) · [Damping sweep](../results/gn_damping.csv) · [Continuous bounds](../results/gn_bounds.csv) · [Figure 3.35 check](../results/gn_fig335.csv)

## What the papers establish

* [Cumming et al., SPE 166458-PA](https://doi.org/10.2118/166458-PA), pp. 458–459, discuss Gauss–Newton and variable projection. They start main derivatives flat and interference derivatives as line sources. Observed rates and specified or maximum observed initial pressures supply the linear starting values. Eq. 14 scales the pressure block using its initial mismatch and the target.
* [Cumming et al., SPE 195271-MS](https://doi.org/10.2118/195271-MS), p. 3, relate those solvers to analytic derivatives. Pages 6–11 describe the penalties. Page 13 describes the reduction and subsequent plateau in the error plots. Neither article specifies the complete initial response vector, damping matrix, trial rule, rejected steps, or numerical stopping statistic for this thesis run.
* [Razminia (2021)](https://doi.org/10.25560/97021), Table 3.1 on p. 34, sets a maximum of 50 iterations and a threshold of 0.01. The oil case on pp. 65–68 uses a 17,000 h cutoff and two decades of future extrapolation. It changes the interference smoothness input from 0.001 in Fig. 3.35 to 0.01 in Fig. 3.36. Rates and the initial pressure stay fixed. There is no free linear rate or datum block to eliminate by variable projection in this test.
* [von Schroeter et al., SPE 71574-MS](https://doi.org/10.2118/71574-MS), p. 7, Eqs. 51–58, motivate the single-well plateau and a test on the reduction in residual norm. [Onur et al., SPE 102575-PA](https://doi.org/10.2118/102575-PA), p. 228, describe SVD and LINMIN in **their own** single-well implementation. These are useful controls. No source connects that specific line search to this multiwell run.

All damping schedules here are reconstruction hypotheses. We explored choices after seeing the figure. The `ratio` case explicitly uses the measured first curvature ratio. No subsequent plotted cost, individual derivative or arrival time enters the updates. The [earlier 22 bounded trust-region replays](fig336.md) remain separate, and the package’s default solver and CLI are unchanged.

## Reconstructing the starting point

The fixed data are 1,117 reconstructed buildup pressures, the three rate histories and a 5,000 psia datum. There are 258 log derivative values over six reciprocal responses. The [grid and residual builder](../examples/fig336_continued.py) uses 30 geometric history nodes per pair starting at 0.001 h for self and 1 h for cross responses. It continues each log spacing into the future, inserting 17,000 h and the common terminal lag of 100 times the longest history. This particular extension is inferred.

For gauge $i$, form a template $h_i$ by convolving rate changes at that well with $\max(0,\ln(t/0.001))$ at positive lags. For observed drawdown $y_i$, take $c_i=h_i^T y_i/(h_i^T h_i)$. This gives 0.04018, 0.02901 and 0.03716 psi per STB/day. The initial log derivatives at the knots are

$$
z_{ii}(t)=\ln c_i,\qquad
z_{ij}(t)=\ln\!\left(A\sqrt{c_i c_j}\right)-B/t.
$$

The baseline uses $A=0.5$, $B=5$ h. The power-law continuations before the first node have slopes 1 and 20. We use the same log-linear interpolation and pressure integral at startup and thereafter. With initial modeled minus observed drawdown $e_0$, the fixed scalar pressure cost weight is $1000/\|e_0-\mathbf{1}\|^2$. The signed 1 psi target is an assumption. Changing the starting curve also recomputes this weight. The `energy` controls instead use $500/\|y_i\|^2$ for each gauge.

Write $F=P+K+C$ for the weighted pressure, curvature and constraint sums of squares. As in [the previous study](fig336.md#curvature-normalization), $K$ sums squared changes of log-log slope, including the first jump. The working coefficients per distinct response are $1.5\times10^{-5}$ for self and $1.2\times10^{-5}$ for interference. We count each cross pair once for crossings and twice for late unit slope and endpoint equalities. We omit ordinary slope bounds. The tolerance-based multiplier is 0.15225. The exact normalization and the original active rows remain unknown.

**The first blue point does not determine the delay.** Constant shifts of $z$ cancel out of every slope. With a common $B$, the curvature residual is affine in $B$, so its squared norm is quadratic. [Solving that quadratic](../examples/gn_initialization.py) at the nominal measured $K_0$ gives **4.99 and 35.37 h** at these coefficients. The tangent choice $B=20$ h gives only 0.00206 against 0.00908 observed. These are conditional results. Altering the grid or curvature operator moves both roots.

## The actual update

Stack the weighted residuals $r=(r_P,r_K,r_C)$ and their Jacobians $J=(J_P,J_K,J_C)$ vertically. At a positive-part hinge we use the row if violated, zero otherwise. A signed equality has the same squared cost as its two opposing hinges. The [diagnostic solver](../src/wellresponse/gauss_newton.py) uses pivoted QR on the augmented least-squares problem

$$
d_\mu=\arg\min_d\left\|r+Jd\right\|^2+\mu\left\|Ld\right\|^2,\qquad
z_{\rm trial}=z+\alpha d_\mu.
$$

The extra rows have zero right-hand side. We accept only a strict decrease of the **original nonlinear** $F$ after recomputing the violations. Thus damping can change the direction without increasing the curvature or constraint coefficient in the reported cost. The trace records the accepted fraction, damping, trial count, step norm and actual reduction divided by the undamped linear model's predicted reduction. State zero is the start. There are no box constraints in these diagnostics.

* **Scalar search** uses $\mu=0$. `halving` starts at 1 and halves down to 1/1024. `reuse` starts the next search at twice the last accepted fraction capped at 1, inspired by [R’s step acceptance code](https://github.com/wch/r-source/blob/trunk/src/library/stats/src/nls.c#L184-L236) and [iteration controls](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/nls.control.html). `line` tests the full step and bounded scalar minimization on $[0,1]$. These controls reproduce selected behaviors only.
* **Damped steps** use $\alpha=1$. `identity` takes $L=I$. `diagonal` uses the column norms of the entire Jacobian on the diagonal. Both start at $\mu=1$. `diag100` starts at 100. Unless specified otherwise a failed trial multiplies $\mu$ by 10 and resolves, while acceptance divides it by 3 for the next iteration. We allow up to 20 trials per damped step.
* **Structured damping** stacks $\operatorname{diag}(\|J_{P,:,j}\|_2)$, $J_K$ and $J_C$ as rows of $L$. This retains coupling between adjacent knots in the penalties. Starting at $\mu=100$ keeps the costly late deviations almost unchanged while pressure and roughness fall. In this run, the first $C$ is 17.46 from late slopes, 0.635 from endpoint differences and zero from crossings. This describes the replay only.
* **Damping on increments** uses a block matrix $D$ mapping each curve to successive differences and its terminal value. The pressure rows of $L$ become $\operatorname{diag}(\|(J_P D^{-1})_{:,j}\|_2)D$. We keep the two penalty Jacobians as above, freeze the whole initial $L$, start at 256 and divide by 8 on acceptance. The true $J$ continues to change. The first three damping strengths are 256, 32 and 4. This is an experimental choice. [All variants](../examples/fig336_gn.py) include refreshing $L$, altering the decrease factor and changing the grid and initialization.

## Matching the first step

The [digitized lines](../results/fig336_measured.csv) give $K_1/K_0\simeq0.52775$. The change of about −47% is a graphical estimate. A pixel corresponds to a factor of 1.140. Extra digits below distinguish the numerical experiments and do not indicate the precision of the original plot.

| First accepted update | $P_1$ | $K_1$ | $C_1$ | Change in $K$ |
|---|---:|---:|---:|---:|
| Figure 3.36 | 600.2 | 0.004791 | 19.25 | −47.22% |
| Halving, fraction 0.25 | 714.7 | 0.006600 | 10.38 | −27.20% |
| Scalar minimization, fraction 0.268 | 713.3 | 0.006451 | 9.89 | −28.84% |
| Scalar minimization, $A=0.8$, $B=35$ h, fraction 0.337 | 658.4 | 0.004611 | 7.90 | −47.25% |
| Structured, $\mu=100$ | 622.6 | 0.004684 | 18.10 | −48.33% |
| Structured, $\mu=96.544$ fitted to the ratio | 616.5 | 0.004785 | 18.08 | −47.22% |
| Frozen increments, $\mu=256$ | 682.2 | 0.004495 | 17.99 | −50.42% |

The initial baseline costs are $(1005.4,0.009066,18.46)$ versus $(1014.5,0.009079,19.19)$. The calibrated run matches a **ratio**, so its absolute blue value still differs slightly. Another root at $\mu=254.36$ produces the same fractional drop but $P_1=779.6$. The data do not uniquely determine the damping strength even after choosing the metric.

### Why an ordinary line search fails

At fixed $z$ and undamped direction $d$, $K(z+\alpha d)=\|r_K+\alpha J_Kd\|^2$ exactly. A necessary condition for a one-pixel match is $K\le0.0047913\times1.140$. Its roots bound the allowed interval. On that interval $C$ is convex because squared affine equalities and squared positive parts are convex. Its maximum is at an endpoint, even if the set of violated constraints changes.

For the baseline, the interval is approximately $[0.401,1.546]$. The constraint cost cannot exceed **13.75** anywhere in it, or **6.63** if $\alpha\le1$. The chart needs **at least 16.89**. With $A=0.8$ and $B=35$ h the maximum over the corresponding interval is 11.01. Both exact delay roots at $A=0.5$ also fail. This excludes any scalar search on these particular directions, including overshooting. A zero exclusion flag in [the table](../results/gn_starts.csv) means the bound is inconclusive.

### Why tuning one more damping strength fails

The [sweep](../examples/gn_profiles.py) factors $L=QR$ and $JR^{-1}=U\Sigma V^T$ and checks the resulting direction against a direct augmented QR solve. For full column rank the steps can be written as

$$
d_\mu=Mw(\mu),\quad M=-R^{-1}V\operatorname{diag}(\sigma_i u_i^T r),\quad
w_i(\mu)=1/(\sigma_i^2+\mu).
$$

Each $w_i$ decreases on $[0,\infty)$. Over a damping interval, use the endpoints to bound every component of $w$. Multiplication by $M$ maps the midpoint, and multiplication by $|M|$ bounds the radius. Apply this to the linear curvature residuals too. For pressure, integrating the lower and upper log derivatives bounds the unit responses because the interpolated derivative increases with every knot. Absolute rate jumps propagate the radii through superposition, including shut-ins. Squared distances from zero to the resulting residual intervals give a lower bound on $P$.

The [interval check](../examples/gn_bounds.py) recursively splits until every interval is excluded. It uses ordinary double precision, without outward rounding. The [638 recorded intervals](../results/gn_bounds.csv) cover all nonnegative damping values separately for each fixed state and metric.

| Fixed state and full-step rule | Intervals | What fails |
|---|---:|---|
| Initial, identity | 25 | Cannot fit $P_1$ and $K_1$ together within two pixels |
| Initial, full Jacobian column norms | 33 | Same |
| After structured $\mu=96.544$ | 37 | Cannot fit $P_2$ and $K_2$ together within two pixels |
| After structured $\mu=100$ | 38 | Same |
| After frozen increments 256 and 32 | 505 | $P_3$ stays above 190. The two-pixel upper limit is about 130 |

The last result strengthens a 183-value sweep whose lowest sampled $P_3$ was 196.18. Each bound fixes the preceding accepted states. It leaves other starts, other damping matrices, joint changes to earlier steps, and combinations of damping with a fractional step open.

## The full trajectory and independent checks

* At update 2 the ratio-calibrated case gives $P=333.8$ against 333.3, but $K=0.01590$ against 0.003802, about **4.18 times too high**. Frozen increments still match all three costs there. At update 3 they give $P=219.1$ against 100.35. At states 4–5 the plotted pressure falls from 66.2 to 0.933 while constraints rise from 0.573 to 3.19. The increment case instead has $P=172.5$ then 144.2 and $C=24.5$ then 29.5.
* At state 41 the increment case has $(P,K,C)=(0.000127,0.000960,0.000000349)$ against $(0.00266,0.000575,0.0000201)$. Pressure contributes 11.7% of its sum, versus about 82% in the drawing. Its isolated 1–3 response reaches 1 psi at 2,504 h for 1,000 STB/day, compared with [about 2,649 h from the solid derivative](thesis-curves.md). The physical prediction is a separate check.
* The longest one-pixel match is **3 of 42 states** including the initial point. The [comparison](../examples/gn_compare.py) also lets each plotted state choose any accepted update, even out of order. The best result within two pixels is 5 of 42. Allowing a common fraction between adjacent updates in log cost raises this optimistic count to 7. Short runs have blank direct predictions after they stop. No fitted time shift or scale is used.
* Assuming the pressure shades denote gauges 1–3 in order, gauge 1’s share within the red band goes 50.3%, 54.3%, 50.0%. Frozen increments give 46.0%, 42.7%, 36.9%. The per-gauge energy control with $A=0.7$ starts near 50.8% and falls to 47.5%. This is evidence to check the input weights and initial amplitudes before pursuing more damping schedules. The individual shades have no explicit labels.
* In Fig. 3.35 the first two blue values read about 0.00110 and 0.00182, an increase of 66%. Assuming the tenfold reduction in the input multiplier scales the effective interference coefficient linearly, the structured run increases by 317% and frozen increments by 7.6%. Their initial 0.000947 already falls 1.18 pixels below the first point. This checks the combined normalization, start and step rule. Only the first two states were measured for this panel.
* With $v_k=\sqrt{F_k}$ the 2001 simulated-example test $(v_{k-1}-v_k)/v_0<0.01$ would first stop at state 8 on the measured history. Dividing by $v_{k-1}$ instead first triggers at 13. Neither gives 41. Small late differences are sensitive to digitization. We retain up to 50 accepted steps or stop when the specified trials cannot reduce the objective.

The most informative missing data are the six initial log derivative vectors, pressure weights by gauge and the first proposed and accepted increments. With those, compare residuals at the same point, then compare step directions and fractions separately. Fitting more multipliers to the same three aggregate lines cannot uniquely identify the original optimizer.

## Reproduce the checks

The distributed scalar tables suffice for scoring and plotting. From the source root run

~~~sh
uv sync --locked --all-extras
uv run --locked python examples/gn_compare.py
uv run --locked --extra plots python examples/plot_gn.py
uv run --locked pytest -q
~~~

For a fresh extraction use the [original Imperial thesis](https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content) and [PDF dependencies](thesis-pressure.md#reproduce-the-measurements). In an environment with the package and those dependencies installed, run

~~~sh
pdf=path/to/Razminia-K-2021-PhD-Thesis.pdf
python examples/fig336_measure.py --pdf "$pdf"
python examples/fig336_gn.py --pdf "$pdf"
python examples/gn_initialization.py --pdf "$pdf"
python examples/gn_profiles.py --pdf "$pdf"
python examples/gn_bounds.py --pdf "$pdf"
python examples/gn_compare.py
python examples/plot_gn.py
~~~

For `fig336_gn.py`, `gn_initialization.py` and `gn_bounds.py`, `--inputs DIR` can replace `--pdf` when DIR contains the digitized `pressure.csv` and `rates.csv` from the [thesis CLI case](cumming-papers.md#reproduce). The PDF and raw inputs are excluded from this release. The experiments read the fixed reference in `results/fig336_measured.csv`. When using a separate `--out` folder for scoring, place that file alongside `gn_fig335.csv` and `gn_trace.csv` there.

The [solver tests](../tests/test_gauss_newton.py) cover acceptance, damping and failure handling. [Replay tests](../tests/test_gn_replay.py) check the quadratic roots, signed pressure bounds, complete interval coverage, all cost sums, scores and transfer cases. On the same Python 3.12, NumPy 2.5.5 and SciPy 1.18.1 installation the extracted and saved input paths give identical traces. Different linear algebra builds can change late accepted steps.
