# A conservative radial reference model

`RadialFV` computes dimensionless unit-rate drawdown at a vertical well of finite radius. It solves the radial diffusion equation independently of the deconvolution kernel and the Laplace inversion routines. Use it to generate synthetic pressures and to check whether a recovered response reproduces both early and boundary-dominated flow.

```python
import numpy as np
from wellresponse.forward import RadialFV

m = RadialFV(outer_radius=100, boundary="closed", storage=1, skin=2, cells=256)
t = np.geomspace(1e-6, 1e7, 301)
p = m.step(t)
d = m.derivative(t)  # dP / d ln(t)
inventory = m.profile(t) @ m.volumes + m.storage * p
np.testing.assert_allclose(inventory, t, rtol=5e-11, atol=0)
```

Reuse a model for different query times. Construct a new one to change the physical parameters or the mesh. Both well outputs preserve the shape of the input, including zero-dimensional arrays for scalar times. The last axis of `profile` spans the reservoir nodes `m.radii`, starting at the sandface. All three methods return zero at nonpositive lags.

## Governing equations

All quantities are dimensionless. Set the well radius and diffusivity to one and take production and drawdown as positive. The initial drawdown is zero. For $1<r<R$ and $t=t_D>0$,

$$
p_t=\frac{1}{r}(r p_r)_r,\qquad
q_s=-r p_r\big|_{r=1},\qquad
p_w-p(1,t)=S q_s,\qquad C_D\dot p_w=1-q_s.
$$

The external condition is $p_r(R,t)=0$ for `closed` or $p(R,t)=0$ for `constant_pressure`. The source is a unit step at the surface. The flux $q_s$ entering the reservoir equation varies as wellbore storage releases fluid. A nonnegative skin $S$ is a contact resistance across which the pressure change depends on $q_s$. The model is homogeneous, linear and radially symmetric. Negative skin, changes in properties during a test and multiphase effects are outside its scope.

## Spatial discretization and well treatment

With $x=\ln r$, the flux is $-p_x$. For $N=$ `cells` intervals the $N+1$ nodes are $x_i=\ln(R)(i/N)^3$. This grading concentrates points near the well. The control-volume faces lie halfway between adjacent nodes in $x$ and terminate at $0$ and $\ln R$. An annulus between faces $a,b$ in log radius has weight $V_i=(e^{2b}-e^{2a})/2$, the integral of $r\,dr$. A shared edge carries $(p_i-p_{i+1})/(x_{i+1}-x_i)$ with opposite signs in the adjacent balances. The fixed-pressure case removes the last unknown and retains the edge to that prescribed pressure.

* With $C_D=0$, all production comes from the formation. For positive time the well drawdown includes a jump $S$. The ordinary logarithmic derivative excludes the jump.
* With $C_D>0$ and $S>0$, a separate well node with weight $C_D$ connects to the sandface through conductance $1/S$.
* With $C_D>0$ and $S=0$, the well and sandface share a single pressure and the first weight becomes $V_0+C_D$.

## Evaluation in time

Let $M$ contain the nodal weights, $G$ the conductances and $A$ the oriented edge differences. The discrete balance is

$$
M\dot p + A^\mathsf{T}GA p=e_0.
$$

The implementation takes a singular value decomposition of the bidiagonal matrix $G^{1/2}AM^{-1/2}$ to avoid explicitly forming its squared operator. Each positive singular value $\sigma_k$ gives a decay rate $\lambda_k=\sigma_k^2$ and a weight $w_k=v_{0k}^2/M_{00}$ from the corresponding right singular vector. In the closed system the uniform mode is integrated separately with $c=1/[C_D+(R^2-1)/2]$. For a fixed external pressure $c=0$. With $J=S$ if $C_D=0$ and $J=0$ otherwise, for $t>0$,

$$
p_w(t)=J+ct+\sum_k w_k\frac{1-e^{-\lambda_k t}}{\lambda_k},
\qquad
\frac{dp_w}{d\ln t}=t\left(c+\sum_k w_ke^{-\lambda_k t}\right).
$$

The code uses `expm1` at small arguments. This integrates the spatially discrete system without a time step. For $L$ lags each well output takes $O(LN)$ work after a dense $O(N^3)$ setup with $O(N^2)$ retained storage. Full profiles take $O(LN^2)$ work. The example geometry above took about 23 ms to construct and 13 ms and 9 ms respectively for pressure and derivative at 10,000 log-spaced lags on one development machine. These medians over five runs depend on hardware and the linear algebra backend.

## Independent checks

Run `.venv/bin/python -m pytest -q tests/test_radial.py`. The following are observed discrepancies on the development machine. Regression tolerances in the tests allow small differences in floating-point arithmetic.

| Check | Configuration | Observed discrepancy |
|---|---|---|
| Fixed-pressure steady state $p(r)=\ln(R/r)$ and $p_w=\ln R+S$ | $R=100$, $N=96$, $t=10^8$, four storage and skin combinations | Maximum absolute error below $9\times10^{-14}$ |
| Closed balance $\sum_i V_i p_i+C_Dp_w=t$ | $R=100$, $N=128$, 101 lags from $10^{-8}$ to $10^8$, four combinations | Maximum relative error below $8\times10^{-15}$ |
| Successive mesh differences in pressure and logarithmic derivative | $R=20$, $N=32,64,128$, both boundaries, $(C_D,S)=(0,0),(1,2)$, $10^{-3}\le t\le10^4$ | The maximum absolute difference fell by factors of 3.80 to 4.42, consistent with second-order convergence over this range |
| Infinite-domain transient before the boundary is felt | $R=100$, closed, $N=256$, $C_D=S=0$, eight lags at $10^{-6},10^{-5},\ldots,10$ | Maximum relative errors of 0.215% in pressure and 0.072% in logarithmic derivative, rounded up |
| Finite-domain continuum transform with storage | $R=30$, $N=128$, both boundaries, $(C_D,S)=(0.2,0),(2,0.7)$, five positive transform arguments | Maximum relative error below 0.016% |

The infinite-domain check evaluates the finite-radius solution by numerical quadrature of [van Everdingen and Hurst (1949), Eq. VI-24](https://blasingame.engr.tamu.edu/z_zCourse_Archive/P620_19C/P620_19C_Reading_Portfolio_%28Refs%29/12_SPE_949305-G_%28van_Everdingen_Hurst%29.pdf#page=9).

$$
p(1,t)=\frac{4}{\pi^2}\int_0^\infty
\frac{1-e^{-u^2t}}{u^3[J_1(u)^2+Y_1(u)^2]}\,du.
$$

Differentiating the integrand replaces the numerator by $tu^2e^{-tu^2}$. The change of variable $v=u\sqrt t$ fixes the scale of the exponential.

For the finite-domain check, the transformed reservoir solution is proportional to $K_0(ar)+B I_0(ar)$ with $a=\sqrt s$. Applying the external condition gives $B=K_1(aR)/I_1(aR)$ for a sealed wall or $B=-K_0(aR)/I_0(aR)$ for a fixed pressure. The [modified Bessel derivative identities](https://dlmf.nist.gov/10.29) and the two well equations give

$$
Z=\frac{K_0(a)+B I_0(a)}{a[K_1(a)-B I_1(a)]},
\qquad s\bar p_w(s)=\frac{Z+S}{1+s C_D(Z+S)}.
$$

The test evaluates the left side by integrating the computed time history with Gauss–Legendre quadrature in $\sqrt{st}$, and the right side directly using scaled Bessel functions.

**Resolution limit.** The first annulus has finite mass. With zero skin the earliest discrete pressure slope is $1/(V_0+C_D)$. For zero storage this can mimic storage over unresolved times, especially when $t$ approaches or falls below $(r_1-1)^2$. Repeat with twice as many intervals and examine both pressure and logarithmic derivative over the lags used in a particular experiment. Global mass conservation alone cannot establish local transient accuracy or uniqueness of an inverse solution.
