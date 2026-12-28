# Multiwell deconvolution from the Imperial group

The [open implementation and verification guide](constrained.md) maps these equations to code and documents which numerical choices remain unspecified in the thesis.

The [well 1 to well 3 reconstruction](cumming.md) follows the single-well derivations back to SPE 71574 and 77688, then tests which of those conventions explain the three-well result.

The most useful open technical source I could verify is [Kambiz Razminia’s Imperial PhD thesis][thesis], [full PDF][pdf]. Razminia coauthored SPE 195516-MS. His thesis describes the Imperial joint industry project, gives equations for the constrained fit and compares the recovered responses with a known reservoir model. It also supplies a particularly useful counterexample. **A smaller pressure residual can accompany a worse estimate of the interference response.**

## Source access

Full copies of **SPE 166458-PA** and **SPE 195271-MS** were supplied and reviewed after the initial public search. See [the equations, implementation and controlled comparisons](cumming-papers.md) and [the separate 904-reading case](cumming-example1.md). SPE 195516-MS remains verified at abstract level. The release contains no copies of these papers.

| Paper | What the authors report | Public records and access checks |
|---|---|---|
| [SPE 166458-PA, *Multiwell Deconvolution*](https://doi.org/10.2118/166458-PA). J. A. Cumming, D. A. Wooff, T. Whittle and A. C. Gringarten, *SPE Reservoir Evaluation & Engineering* 17(4), 457–465, 2014 | Extends the von Schroeter, Hollaender and Gringarten method. Includes a synthetic case with known truth, uncertainty analysis and a field example. | [Durham record](https://durham-repository.worktribe.com/output/1446064/multiwell-deconvolution) · [Publisher abstract via Crossref](https://api.crossref.org/works/10.2118/166458-PA) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.2118/166458-PA) |
| [SPE 195271-MS, *Constrained Least-Squares Multiwell Deconvolution*](https://doi.org/10.2118/195271-MS). J. Cumming, V. Jaffrezic, T. Whittle and A. C. Gringarten, SPE Western Regional Meeting, 2019 | Adds derivative-shape constraints and reservoir information to reduce ambiguity. Uses synthetic cases with up to nine wells. | [Durham record](https://durham-repository.worktribe.com/output/1142090/constrained-least-squares-multiwell-deconvolution) · [Publisher abstract via Crossref](https://api.crossref.org/works/10.2118/195271-MS) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.2118/195271-MS) |
| [SPE 195516-MS, *Field Applications of Constrained Multiwell Deconvolution*](https://doi.org/10.2118/195516-MS). V. Jaffrezic, K. Razminia, J. Cumming and A. C. Gringarten, SPE Europec, 2019 | Two producing gas wells, then three oil producers and an injector. The comparison uses simulated responses from history-matched reservoir models. Those models share information with the observations, limiting their independence as validation data. | [Durham record](https://durham-repository.worktribe.com/output/1142765/field-applications-of-constrained-multiwell-deconvolution) · [Publisher abstract via Crossref](https://api.crossref.org/works/10.2118/195516-MS) · [OpenAlex](https://api.openalex.org/works/https://doi.org/10.2118/195516-MS) |

The 2014 article follows the 2013 conference paper [*Multiple Well Deconvolution*, SPE 166458-MS](https://doi.org/10.2118/166458-MS). [Levitan’s two-well work](https://doi.org/10.2118/102484-PA) predates both. [Thornton and colleagues](https://doi.org/10.2118/174353-MS) describe a North Sea application. The later [gas-depletion extension](https://doi.org/10.2118/195904-MS) and [missing-rate study](https://doi.org/10.2118/205160-MS) address separate difficulties. These references were checked at the record or abstract level. The details below come from the open thesis and independent calculations.

## What the open equations establish

Razminia, printed pp. 27–30 and 200–203, Eqs. (2.4)–(2.5) and (A.38)–(A.44), gives the multiwell equations. Add one to a printed page number to reach its PDF page. For a linear, stationary system let $P_{ij}(u)$ be pressure drop at receiver $i$ per unit step of production at source $j$ after lag $u$. Write $D_{ij}=dP_{ij}/d\ln u$ and $z_{ij}=\ln D_{ij}$. The impulse kernel is $g_{ij}=D_{ij}/u$. For rates held constant between events, integration gives

$$
p_i(t)=p_{0,i}-\sum_j\sum_{m:s_m<t} \Delta q_{mj}\,P_{ij}(t-s_m).
$$

A producer has positive rate here and injection is negative. The diagonal describes each well’s own response. The off-diagonal terms describe interference. In compatible units under reciprocal physics, one curve serves both directions of a pair. With all wells observed the number of distinct curves drops from $n^2$ to $n(n+1)/2$. Reciprocity applies to the physical kernels. Different measurement times or rate grids can still give different sampled matrices.

Equation (A.43) includes pressure residuals, errors in estimated rate levels, curvature and errors in estimated initial pressures. Equation (A.44) adds a weighted squared norm of shape violations. Each source has one rate history across all receivers. Fixing the rates or the initial pressures removes degrees of freedom. The thesis uses a sum over ordered pairs for curvature. When reciprocal pairs share a parameter vector, specify whether to count their curvature once or twice before comparing weights. See [the package conventions](method.md).

Figure 2.1 and §2.4 motivate three checks on the log-time curves.

1. Keep self slopes between −1 and +1 and encourage increasing interference derivatives.
2. Discourage an interference derivative from exceeding either corresponding self derivative.
3. In a connected system, encourage a common late line. In a closed compartment the derivative eventually grows proportionally to time, giving a log slope of +1. The common line includes its amplitude. Convergence may occur beyond the last measurement.

These are modeling assumptions. A penalized fit can violate them. Test their effect individually and keep disjoint compartments separate. Equation (A.44) leaves the detailed penalty function unspecified. The 2019 paper specifies the hinge and tolerance scaling. Its late conditions permit several options, and the crossing evaluation grid remains a numerical choice. Positivity, bounds and reciprocity alone do not implement all three checks.

## A three-well example

[Run the independent forward reconstruction and the isolated-source holdouts](three-wells.md).

In [§3.2.1, pp. 62–70][case], unconstrained pressure errors ranged from −1 to 0 psi despite incorrect late derivatives. The initial constrained run had errors from −1.5 to 0 psi. Increasing the interference smoothing gave a range of −1.2 to 0 psi and recovered the model’s late behavior much better. Very small early interference remained uncertain. Compare Figs. 3.34 and 3.37 against the known model, then Figs. 3.38–3.40 against measured buildups. These ranges are the thesis author’s results.

Table 3.3 and Fig. 3.31 specify an impermeable rectangle with $x$ between −29,000 and 6,000 ft and $y$ between −2,000 and 500 ft. The formation has thickness 100 ft, permeability 200 mD, porosity 0.20, zero water saturation, rock compressibility $3\times10^{-6}$ psi$^{-1}$ and total compressibility $10^{-5}$ psi$^{-1}$. Initial pressure is 5,000 psia. Well radius is 0.354 ft and wellbore storage is 0.01 reservoir bbl/psi.

The schedule below is **inferred from the axes and step locations of Fig. 3.32**. Each pair gives the start hour followed by the new rate in STB/day. I read the vector paths against the 0–14,000 h and 0–2,000 STB/day axes and rounded to whole hours and rates. The endpoints differ by well. The inferred values are suitable for an independent exercise with the same operating pattern. There is no original machine-readable input deck here.

| Well | Position in ft | Skin | (Hour, rate) | End hour |
|---|---|---:|---|---:|
| 1 | (0, 0) | 2 | (0, 500), (550, 0), (600, 1000), (3000, 0), (3200, 750), (9000, 0), (9200, 1500), (13000, 0) | 13400 |
| 2 | (−10000, −700) | 0 | (0, 0), (100, 1000), (3000, 0), (3100, 2000), (8000, 0), (8600, 1750), (13100, 0) | 13300 |
| 3 | (−28000, −1400) | 5 | (0, 1500), (2000, 0), (2200, 1000), (8000, 0), (8100, 1500), (13100, 0) | 13200 |

Table 3.1 (p. 34) gives 30 nodes per curve, first self and interference lags of 0.001 and 1 h, initial slopes of 1 and 20, reciprocal responses, fixed rates and fixed initial pressures. The defaults extend 1.5 decades beyond the test and begin the late constraint at the longest test duration. **The oil example overrides those defaults** on p. 65 with two decades of extension and the late constraint beginning at 17,000 h. The interference smoothness weight rises from 0.001 to 0.01. Without matching the scaling, masks and penalty details, transplanting the printed weights into another solver has no clear interpretation.

### An independent check on the crossing assumption

The model curves in [Fig. 3.37][model] suggest an interval in which $D_{12}>D_{22}$. I checked whether that can occur in a homogeneous closed rectangle. Take a fully penetrating line source, neglect wellbore storage and skin for this late-time check, and assume viscosity 1 cP and formation volume factor $B=1$ reservoir bbl/STB. Table 3.3 omits these two values. The late model curve gives $D/t\approx1.206/90005$ at about 90,000 h. The material balance below implies $B\approx1.00$. At about 3.18 h, the second well’s model derivative is approximately 0.00356. The [radial-flow estimate](https://blasingame.engr.tamu.edu/0_TAB_Public/TAB_Publications/SPE_077533_%28Archer%29_Effects_Well_Test_Anal_Pressure_and_Flowrate_Noise.pdf#page=4) $\mu B\approx Dkh/70.6$ then gives 1.01. Both estimates use the model curves and should be labeled as inferences in any comparison.

The following independent calculation uses the product of two [no-flow cosine expansions](https://ramanujan.math.trinity.edu/rdaileda/teach/s12/m3357/lectures/lecture_2_28_short.pdf#page=10). The constant spatial mode gives the uniform depletion rate $B/(24 V_p c_t)$ per unit daily production. Multiplication by time converts that rate to a derivative with respect to natural log time. Coordinates here start at the lower left of the rectangle.

~~~python
from math import cos, exp, pi

t = 7000.0  # hours
k, phi, mu, ct, B = 200.0, 0.20, 1.0, 1e-5, 1.0
Lx, Ly, h = 35000.0, 2500.0, 100.0
Vp = Lx * Ly * h * phi / 5.615  # reservoir barrels
alpha = 0.0002637 * k / (phi * mu * ct)  # ft²/hour
wells = {1: (29000, 2000), 2: (19000, 1300), 3: (1000, 600)}

def factor(x, y, L):
    return 1 + 2 * sum(
        cos(n*pi*x/L) * cos(n*pi*y/L) * exp(-alpha*t*(n*pi/L)**2)
        for n in range(1, 40)
    )

def D(i, j):
    x, y = wells[i]
    u, v = wells[j]
    return B*t/(24*Vp*ct) * factor(x, u, Lx) * factor(y, v, Ly)

print(D(1, 1), D(2, 2), D(1, 2), D(1, 2)/D(2, 2))
~~~

At 7,000 h the three derivatives are approximately 0.12487, 0.09480 and 0.09823 psi per STB/day. The interference derivative exceeds the smaller self derivative by **3.6%**. Interpolating the dashed model curves in Fig. 3.37 gives about 0.0984 and 0.0952, a similar excess. The cosine calculation satisfies reciprocity and $D_{12}^2\le D_{11}D_{22}$ because the positive mode weights give a Gram matrix. That weaker inequality permits the crossing. A strict no-crossing rule could bias an otherwise physical solution in this geometry. The 39 nonconstant modes per axis here suffice at 7,000 h. At early times this truncation can fail, requiring a separate convergence check or an image-source solution.

## What would count as strong evidence

- **Separate fit from identification.** At one Laplace frequency one experiment provides $n$ pressure equations for up to $n(n+1)/2$ reciprocal kernels. A finite parameterization can have more samples than parameters and still suffer severe ambiguity. With proportional source histories, unresolved combinations persist even with perfect pressures. Show the singular values of the data Jacobian separately from all prior rows.
- **Compare independent physical responses.** Drive one source at a time in a separate simulator to obtain all self and interference targets. Fit simultaneous histories, then change the rate schedule without refitting. Score derivative amplitude, arrival timing, disconnected-pair false positives and held-out pressure. Report the measured time range separately from imposed extrapolation.
- **Ablate the assumptions.** Compare free, reciprocal, smoothed and physically constrained fits under the same pressure mask. Include isolated wells, open boundaries, dependent schedules, incorrect assumed closure, independently calibrated rate periods and mismatched event clocks. A common terminal line imposed during fitting cannot establish closure.
- **Treat field validation as conditional.** Synchronize rate events and pressure samples, document excluded early intervals and pressure datums, and reserve complete transients before tuning. Gas cases may require pseudopressure and depletion-dependent pseudotime. Pressure agreement against a history-matched model supports consistency. Independent interference tests, calibrated rates and unseen events provide stronger evidence. See thesis pp. 31–34, Chapters 4–5 and pp. 185–187.

Two open comparators inform this protocol. [Aslanyan, §§7–8](https://arxiv.org/pdf/2203.01319#page=19) proposes testing whether the actual rate schedule supports validation by first driving an independent synthetic model. [Botsas, Cumming and Jermyn](https://arxiv.org/abs/2012.03217) infer reservoir and measurement uncertainty using a parametric Bayesian model and list multiwell work as an extension. These are separate methods. Commercial [KAPPA documentation, §3.D.7](https://blasingame.engr.tamu.edu/z_zCourse_Archive/P613_23A/P613_Reference/%5B2022%5D_PTA_Kappa_DDA_Book_%5B20221110_v5.50.01%5D_%28Houze_etal%29_%28pdf%29.pdf#page=96) also describes reciprocity and late convergence. Similar features establish no equivalence of implementations.

## Full-text provenance

Reference PDFs are stored separately in the original workspace under `literature/`. The package license does not cover them. The thesis was issued in March 2021, awarded in February 2022 and supervised by Alain C. Gringarten and Ann Muggeridge. Imperial lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The two preprints are available directly from arXiv.

| File and source | Pages | SHA-256 |
|---|---:|---|
| [Razminia-K-2021-PhD-Thesis.pdf][pdf] · [Imperial DOI](https://doi.org/10.25560/97021) | 208 | f7367b808bb2641815cafcc5c7762663c5f186fe6dd74f626c8f5eecde94cc4c |
| [Aslanyan-2022-2203.01319.pdf](https://arxiv.org/pdf/2203.01319) | 23 | e01c9e7bc03746c3f0c35c9802e05a4a14893d69d9eaa6a47ecdefa315b7bcae |
| [Botsas-Cumming-Jermyn-2020-2012.03217.pdf](https://arxiv.org/pdf/2012.03217) | 24 | 9981b5ff0447da8210ecf212b121325d1cfa8a4e2d0bfd336ff73f237bf6a05d |

[thesis]: https://spiral.imperial.ac.uk/entities/publication/88742442-1411-4835-b6b0-ea77f380f096
[pdf]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content
[case]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=63
[model]: https://spiral.imperial.ac.uk/server/api/core/bitstreams/38b8b21a-ff76-4e47-b988-bec4e1c5e9d2/content#page=69
