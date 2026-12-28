# Solver conventions and validation

This page describes the shared pressure model and ordinary solver. The [constrained mode](constrained.md) adds separate grids, angle smoothing and soft shape restrictions. A finite `p0_weight` adds an initial-pressure prior to the QR system in either mode.

This is an independent implementation of the single-well models in [SPE 71574-MS](https://doi.org/10.2118/71574-MS) and [SPE 102575-PA](https://doi.org/10.2118/102575-PA), with a separate joint multiwell extension. The conference paper [SPE 77688-MS](https://doi.org/10.2118/77688-MS) supplies the pressure drawing for the later numerical comparison. The related [2014 multiwell work](https://doi.org/10.2118/166458-PA) motivates the pairwise representation.

## Forward response

Let $u$ denote lag, $x=\ln u$ and $z(x)=\ln(dP/d\ln u)$. Between two nodes interpolate $z$ linearly. For a distance $v$ into a log-time cell of width $h$ and endpoint difference $\Delta z$, the pressure increment is

$$
e^{z_k} v\,\mathrm{exprel}(v\Delta z/h),\qquad
\mathrm{exprel}(a)=(e^a-1)/a,\quad \mathrm{exprel}(0)=1.
$$

The code scales exponentials by the larger endpoint and uses the small-argument limit. Before the first node, with $d_1=e^{z_1}$, set $P(u)=d_1(u/u_1)^a/a$ for $0<u<u_1$. The exponent is one for self responses and defaults to two for cross responses. Pressure drop is zero for nonpositive lag. The mask is the only way an active positive model can represent an exactly absent link.

For gauge $i$ and source $j$, use rate jumps at common starts $s_m$ to compute

$$
p_i(t)=p_{0,i}-\sum_j\sum_m (q_{mj}-q_{m-1,j}) P_{ij}(t-s_m).
$$

Rate changes occur at known times. Rate corrections are made to **levels**, so the derivative with respect to a level is the difference of two shifted step responses with a minus sign. A level correction affects every gauge linked to that source. One correction variable represents each adjustable nonzero cell of the rate matrix. If a constant period is split solely to align another source's event, the two cells have separate correction variables unless fixed. Avoid inventing independent meter readings by splitting a history.

For a sample covering $[t-w,t]$, replace each shifted step by its average over that interval. For $u>0$, integration by parts gives

$$
A(u)=uP(u)-\int_0^u e^{z(\ln v)}\,dv,\qquad
\bar P(u)=\frac{A(u)-A(u-w)}{w}.
$$

The integral uses the same cell formula with node values $z_k+\ln u_k$ and a corrected initial contribution $d_1 u_1/(a+1)$. Set $A=0$ at nonpositive lags. I used a full-day average on Volve as an explicit assumption. Point measurements use $w=0$.

## Objective and exact projected derivatives

All weights multiply sums of squares. For fixed $z$, let $b$ collect pressure data after subtracting the known terms, and let $A$ now denote the weighted matrix of free pressure offsets and rate corrections including meter prior rows. Minimize over the linear coefficients $x$ using a thin QR decomposition. If $A=QR$, then $x=R^{-1}Q^Tb$ and $r=Ax-b$. The full objective is

$$
\|r\|^2 + \lambda\|Dz-k\|^2 .
$$

For a perturbation, write $H=(dA)x-db$. Differentiating the orthogonality condition $A^Tr=0$ yields

$$
dr=(I-QQ^T)H-Q R^{-T}(dA)^Tr .
$$

The code uses triangular solves and includes the second term even when the residual is large. The pressure derivatives integrate each linear basis function times the exponential over the clipped cell. The regularization block contributes $\sqrt{\lambda}D$. The outer optimizer uses a trust-region reflective least-squares iteration. The QR subproblem has independent meter rows for all adjustable levels. Every free gauge datum must have observations. Frozen rates need no meter rows.

In curvature mode, $Dz-k$ consists of the first log slope minus $a$, followed by differences of adjacent log slopes. In slope mode, $D$ is the first-slope matrix divided by its Frobenius norm and $k=0$. Each distinct response is penalized once, including a response shared by two directions under reciprocity. The default numerical bounds on log derivatives are ±70. Optional `derivative_bounds` are positive limits in physical derivative units. They apply to all active pairs. Pressure datums and rate adjustments are unconstrained. The solver warns about sign changes.

## Diagnosing a fit

- Compare the returned `terms` for pressures, rates and regularization. A factor of two is absent from the reported sum of squares. The solver raises if the evaluation budget expires. Read `termination` and `optimality` even when the optimizer returns a solution. A small cost change need not imply stationarity. The scaled-gradient warning uses a heuristic threshold of 0.001 times one plus the objective.
- `singular_values` come from the weighted pressure Jacobian with log-derivative nodes, free levels and free datums as separate columns. Neither meter priors nor smoothing rows enter the rank. The numerical cutoff is the largest singular value times the larger matrix dimension times machine epsilon. This is a local diagnostic in the supplied units. It can understate practical non-identifiability. Test near-collinear sources, masking and held-out predictions.
- Multiplying every rate by a common positive constant and dividing every step by it preserves pressure. A meter prior picks a scale. An independently calibrated interval tests that choice. Priors and smoothing can create stable answers without resolving the underlying ambiguity.
- The algorithm assumes a causal, stationary linear response and additive pressure superposition. Partial-day timing, phase changes, offsets, time-varying skin, drift, uncertain prehistory and rate-dependent behavior can invalidate this representation. Bound hits and well-pair rankings need independent confirmation.
- Repeated lags are compressed and jump sums use sparse matrices. Rate corrections, sensitivities and the final linear algebra are dense. Long histories with many adjustable levels require substantial memory. The public instantaneous `design` function directly reintegrates very short pulses at extreme lags. The joint solver uses jump sums and differenced steps. Floating-point cancellation remains possible when events are separated by extremely small fractions of their age.

## Executable checks

[Kernel tests](../tests/test_kernel.py) use exact functions, independent quadrature and endpoint sensitivities. [Inverse tests](../tests/test_inverse.py) differentiate the full profiled residual, compare with a joint unprofiled optimizer, and repeat the two published cases. [Multiwell tests](../tests/test_multiwell.py) check signed injection, rate sharing, missing observations, reciprocity, permutations, disconnects, derivative bounds, causality and a new analytic schedule. [CLI tests](../tests/test_cli.py) check the installer entry point, data errors and exported numbers.
