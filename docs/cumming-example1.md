# Synthetic experiment inspired by Cumming et al. Example 1

The two articles show the same three-well layout, flow periods and 2,000 h pressure history. This example uses their published geometry and a new simulation. The articles provide no raw time series, and the calculated responses differ materially from the charts. Treat the generated pressures as a separate test with known forward physics.

* [Cumming, Wooff, Whittle and Gringarten (2014), SPE 166458-PA](https://doi.org/10.2118/166458-PA), p. 460, Figs. 1–3, gives the model, individual counts and plotted history.
* [Cumming, Jaffrezic, Whittle and Gringarten (2019), SPE 195271-MS](https://doi.org/10.2118/195271-MS), pp. 11–14, Figs. 3–4 and Table 1, gives the combined count and compares fits with and without constraints. The colours change between articles. The numbering below follows the legends.

## Forward model and timing

The 2014 map gives x limits of −5,000 and 5,000 ft. Its y limits are printed in descending order. We use the axis orientation on the map, translating the southwest corner (−5,000, −10,000) to (0, 0). Each well produces 1,000 STB/day during its single flowing period and zero otherwise.

| Well | Published (x, y) ft | Translated (x, y) ft | Start h | Shut-in h | Gauge readings |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | (0, −9500) | (5000, 500) | 0 | 1000 | 276 |
| 2 | (0, 0) | (5000, 10000) | 500 | 1500 | 314 |
| 3 | (−4500, 9500) | (500, 19500) | 750 | 1250 | 314 |

We use a sealed 10,000 × 20,000 ft rectangle, 5,000 psia initial pressure, 30 ft thickness, porosity 0.1, permeability 167 mD, total compressibility 3 × 10⁻⁶ psi⁻¹, well radius 0.3 ft, oil viscosity 1 cP and formation volume factor 1 RB/STB. This gives a diffusivity of 146,793 ft²/h. The [forward model](../src/wellresponse/forward/rectangle.py) uses reflected line sources for the boundaries and interference, and a finite-radius model for the direct self term.

**Assumptions.** We use zero skin and wellbore storage 0.001 RB/psi at each well. These give a main derivative peak near 0.048 psi/(STB/day) at 0.004 h, consistent with the scale of Fig. 3a. These parameters are absent from the model summary. Storage acts on the direct self term only. The simulation adds no observation noise.

**Sampling.** The 2014 Fig. 3b drawing uses compressed paths. Their vertices suggest a roughly 10 h spacing away from changes but cannot recover individual observation times. We choose 200 readings at 10, 20, …, 2000 h, plus 38 logarithmically spaced readings from 0.001 to 5 h after every local period start, including time zero once per well. This matches 200 + 2 × 38 for W1 and 200 + 3 × 38 each for W2 and W3. There are 904 values over 428 distinct times. The pressure file marks unsampled entries as `nan`. The schedules start at zero, with positive production and instantaneous pressure samples.

## Checks against the figures

| Quantity | Approximate 2014 chart | Simulation |
| --- | ---: | ---: |
| W1 at 1,000 h, psia | 4462 | 4446.8 |
| W2 at 1,500 h, psia | 4376 | 4404.3 |
| W3 at 1,250 h, psia | 4251 | 4293.9 |
| 1–2 derivative reaches 0.001 psi/(STB/day), h | 100 | 49.4 |
| 1–3 derivative reaches the same level, h | 154 | 148.7 |
| 2–3 derivative reaches the same level, h | 44 | 52.1 |

The pressure readings use each shut-in at the bottom of the flowing trace in Fig. 3b. For interference we read the dashed curves on the 10⁻³ horizontal grid line in Fig. 3a. The simulation times are roots of `models()[i][j].derivative(t) - 0.001` between 1 and 2,000 h with zero-based indices. Increasing the entire north–south extent and well coordinates by 25% would give about 74, 222 and 75 h. Moving only W2 north by 5,000 ft would give 104, 149 and 21 h. Neither change explains all three lags. We retain the printed geometry. The cause of the differences remains unresolved.

The 2019 article uses all three histories, fixed rates and initial pressure, reciprocity, 30 nodes per response starting at 0.001 h for self responses and 10 h for interference, and relative pressure and curvature weights 1,000 and 0.001. Its constrained fit applies crossing and future closed-system convergence, extrapolating 1.5 log cycles beyond 2,000 h. Table 1 gives pressure MSE 0.00061 without constraints and 0.00139 with them. Those figures describe the authors’ data. A comparison on these CSVs can test the method against its own known synthetic forward solution. It cannot establish exact replication of Table 1. [Razminia’s longer three-well case](three-wells.md) has a different reservoir, production history and pressure selection.

## Reproduce

Use the [CLI case](../examples/cases/cumming-example1.json) to compare the two inverse fits. Both use the same 30 knots per curve, 29 through 2,000 h and one 1.5 decades later, with first lags of 0.001 h and 10 h. The node split and fixed interference startup power of 20 are assumptions. We use line-source seeds, a 1 psi target, pressure multiplier 1,000 and Frobenius-normalized slope changes with curvature weight 0.001. The constrained run adds both no-crossing inequalities, a terminal unit slope and a shared endpoint, with an assumed constraint multiplier of 0.0001. The control uses the same solver with the shape weight set to zero.

| Run | Our pressure MSE (psi²) | 2019 Table 1 MSE | Our mean absolute error (psi) | 2019 Table 1 MAD |
|---|---:|---:|---:|---:|
| No shape constraints | 0.00380 | 0.00061 | 0.01608 | 0.01890 |
| With constraints | 0.00385 | 0.00139 | 0.01779 | 0.02750 |

Both experiments slightly worsen the pressure fit when the constraints are applied. The absolute errors and the original observation times differ. The article does not fully specify the evaluation grid for the response-function metric. This test does not claim to reproduce those scores.

Run from the repository root in the development environment.

```sh
python examples/cumming_example1.py
python -m wellresponse run examples/cases/cumming-example1.json -o example1
python -m pytest -q tests/test_cumming_example1.py
```

The script writes [the rate schedule](../results/cumming_example1_schedule.csv) and [synthetic pressures](../results/cumming_example1_pressure.csv). Import `experiment()` for times, pressures, rate starts and levels, and `models()` for responses indexed by receiver then source. The tests check the schedule, sampling, shut-in pressures, reciprocal responses, early radial flow and late closed-volume material balance.
