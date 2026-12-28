# Run models and fits from a case file

Use one JSON file to name the CSV inputs, define runs and request a second prediction schedule. Each run is independent. There is no network access. If you have a single well and want to use two CSVs directly, the [original command](cli.md) still works.

## Try the packaged examples

From the source or ZIP root with [the package installed](../README.md#run-locally), choose new output directories. Use `uv run --locked wr` if your environment is inactive.

~~~sh
wr run examples/cases/cumming-papers.json -o paper-study
wr run examples/cases/cumming-example1.json -o example1
wr run examples/cases/cumming.json -o slope-study
wr run examples/cases/three-wells.json -o comparison
wr run examples/cases/imperial.json -o imperial
wr run examples/cases/forward.json -o simulation
~~~

| Case | What to check |
|---|---|
| [2014 and 2019 equations](../examples/cases/cumming-papers.json) | [The revised fit](cumming-papers.md) compares full and buildup histories for the simulated thesis reservoir. |
| [Articles' Example 1](../examples/cases/cumming-example1.json) | A [different synthetic reservoir](cumming-example1.md) with and without shape penalties. |
| [Slope-change study](../examples/cases/cumming.json) | The new [reconstruction](cumming.md) uses the synthetic schedule. Compare the full fit with the buildup-only fit. See the guide to prepare a case directly from the local thesis PDF. |
| [Three wells](../examples/cases/three-wells.json) | Compare `ordinary`, `constrained`, `buildups` and `sensitivity`. Each predicts a separate 1,000 STB/day step at well 1. In `comparison/constrained/prediction.csv` the final `p3_psia` is about 4,901.66 psia. The [reference](arrival.md) is 4,908.74. |
| [Imperial](../examples/cases/imperial.json) | Fits one well with two smoothing penalties. The curvature fit has pressure RMS about 1.01118. The first adjusted rate is about 1.57332. Both fits can adjust flowing rates. |
| [Two-well simulation](../examples/cases/forward.json) | Generate a known line-source history. The exported `simulation/two-wells/pressure.csv` and `rates.csv` can feed another case directly. |

Select runs by name and replay a saved case, even from another directory.

~~~sh
wr run examples/cases/three-wells.json -o subset --only constrained --only buildups
python -m wellresponse run subset/case.json -o replay
~~~

The command copies **the entire input files**, including unused columns, into `inputs/` and records relative paths in `case.json`. Check the inputs before sharing a result. `summary.json` records versions, run status, key metrics, warnings and the path to each successful run's diagnostics. The process returns 0 for success, 1 if any named job failed and 2 for invalid shared inputs or usage. A failed job leaves its error in the summary. Successful jobs keep all their tables. The command refuses to overwrite an existing destination.

## Prepare your data

Write UTF-8 comma-separated files with distinct headers. Use a common time origin, time unit, pressure unit and rate unit. Each pressure row represents a sample time. Use blank fields or `NaN` for missing pressures. The time and rate columns must be finite. If gauges have different clocks, use the union of observation times with gaps.

Here is a small example of the file layout. Use a full test history for estimation.

**pressure.csv**

~~~csv
time,p1,p2
0,5000,5000
0.01,4995.31,
1,4970.2,4999.98
6,4960.1,4999.72
12,4990.1,4975.08
24,4993.2,4989.12
~~~

**rates.csv**

~~~csv
start,q1,q2
0,500,0
6,0,300
12,0,0
~~~

Enter rate **levels** in strictly increasing start order. Use positive numbers for production, negative for injection and explicit zeros for shut-ins. Assume no prior flow and a continuing last period. Supply the whole preceding rate history even when only a few pressures enter the fit.

**case.json**

~~~json
{
  "pressure": "pressure.csv",
  "rates": "rates.csv",
  "defaults": {"p0": 5000, "grid": {"first": 0.01, "nodes": 6}},
  "runs": [
    {"name": "one", "method": "single", "receiver": "p1", "source": "q1"},
    {"name": "both", "method": "multiwell", "reciprocal": true},
    {
      "name": "shape",
      "method": "constrained",
      "constraints": {"interference_grid": {"first": 1, "nodes": 6}}
    }
  ]
}
~~~

Run `wr run case.json -o my-fit`. The example deliberately has few readings. Expect rank warnings. The single-well run ignores the second well entirely.

## Configure a case

* All file paths are relative to the JSON file unless absolute. Use `time_column` and `start_column` to override `time` and `start`. Specify `receivers` and `sources` as ordered arrays of column names to select or reorder columns. Otherwise the command uses every column apart from the time or start. For simulation alone replace `pressure` with `times` and name the `receivers` explicitly.
* `runs` is a nonempty list. Give each run a unique `name` starting with a letter or digit and containing only ASCII letters, digits, underscores and hyphens. Names cannot differ only by case. The name `inputs` is reserved. Each run needs a `method`. A run overrides top-level `defaults` one key at a time. Replacing `constraints` or `grid` replaces that entire object.
* `grid` is an increasing list of positive lags or an object like `{"first":0.001,"last":13400,"nodes":30,"tail":[17000,1340000]}`. Default `last` is the latest input time minus the first start. Default `nodes` is 21. Nodes are logarithmically spaced including both ends. Extra `tail` knots extend the grid. All fit and prediction lags must lie within the final grid. In a forward job the grid only controls the response table.
* Optional `prediction` specifies a new experiment for all inverse runs. For example, `{"times":"test_times.csv","rates":"test_rates.csv","duration":0}` replaces the **entire** history and starts from the fitted initial pressures. Use the same source names. Time and start column names and the averaging duration inherit the training settings unless overridden. Only times are read from the prediction times file. Forward jobs always simulate the main schedule.

## Fit controls

Weights multiply **squared errors**. The solver applies their square roots to residuals. Use actual JSON numbers, booleans and `null`. Omit options to use their defaults.

| Field | Meaning |
|---|---|
| `method` | `single` uses one gauge and one source. `multiwell` fits a group. `constrained` adds shape and late-time information. `forward` accepts the [nine physical model types](forward-cli.md). |
| `receiver`, `source` | For `single`, name a column if more than one is available. Its fit controls refer to the selected well. |
| `p0`, `p0_weight` | Omitted or `null` pressure is free. A number fixes the datum unless given a positive prior weight. Multiwell cases allow a list in gauge order, including `null` entries. Use `"fixed"` for no adjustable prior. |
| `rate_weight` | Omit or set `"fixed"` to keep all rates. Positive values allow nonzero rates to move. Also accepts per-source or period-by-source weights, including mixed fixed and finite values. A single well accepts one value per period. |
| `pressure_weight` | Default 1. Scalar, per-gauge or sample-by-gauge weights. A single well accepts one per sample. |
| `normalization` | `none` uses those weights directly. `drawdown` divides by the sum of squared measured drawdowns for each gauge. `pooled_drawdown` shares one denominator. Both need a finite `p0` for every gauge. `centered` and `pressure` divide by the per-gauge sum of squared deviations from the mean or squared absolute pressures. Selection precedes normalization. These denominators remain fixed during optimization. |
| `selection` | `all` uses every finite observation. `buildups` uses own-well shut-ins following flow. The switching instant belongs to the period ending there. Keep gauges in source order for this option. |
| `duration` | Common backward averaging window for observed pressures. Zero gives instantaneous samples. |
| `smoothness`, `penalty` | Ordinary fits default to weight 1 and `curvature` for slope changes including the startup slope. `slope` penalizes normalized first slopes. Either penalty accepts `"smoothness": "auto"` for automatic selection. Constrained fits require a numeric weight and default to 0.001 for self curves. |
| `receiver_sources`, `connected` | Multiwell gauge-to-source indices start at zero, with −1 for passive gauges. Defaults to matching order. Optional boolean matrix in gauge-by-source order selects links. |
| `reciprocal`, `interference_power` | Ordinary multiwell defaults to false and 2. Constrained defaults to true and 20 and needs a complete reciprocal group in matching order. Self power is 1. |
| `initial`, `derivative_bounds` | Optional positive starting derivative or values by distinct curve and knot. For point samples in a complete reciprocal group, `"plateau"` regresses self amplitudes on the schedule and gives each cross curve half the geometric mean of the corresponding self amplitudes. Bounds are two positive **derivative values**. Default natural log limits are −70 and 70. Explicit limits can extend the lower bound to −700. |
| `max_nfev`, `ftol` | Function evaluation budget per fit (300) and relative cost change tolerance (1e−12). A solver iteration may use several evaluations. |

For `single` and `multiwell` runs, `"smoothness": "auto"` selects one weight for all fitted responses in the run. Generalized cross-validation (GCV) compares the weighted pressure errors of several fits while accounting for their effective degrees of freedom. Only the pressures included in the fit enter selection. A separate `prediction` schedule remains available for independent validation. If you put this option in `defaults`, override it with a number in each `constrained` run.

Set `normalization` to `"cumming"` and supply `pressure_target` in pressure units to divide `pressure_weight` by the squared distance between the starting drawdown residual and the target (SPE 166458, Eq. 14). Use a signed scalar, a vector by gauge or a full array of targets matching the data. The single-well interface accepts a scalar or one target per reading. In the Python API pass `pressure_target` directly to activate this mode. Diagnostics include `pressure_gap_squared` and the pressure table includes effective weights.

For an aligned reciprocal group with point observations, `initial="line_source"` uses the self plateaus above and starts each interference derivative at the knot samples of A exp(−B/t). Set `line_source_level` (A) and `line_source_time` (B) to positive scalars or symmetric well-by-well matrices (diagonals ignored). Defaults are half the geometric mean of self levels and the startup power times first interference lag. Derivatives below the lower bound are clipped with a warning.

For `constrained`, provide a `constraints` object. Its `interference_grid` must have the same number of nodes and final lag as `grid`, with first lag no earlier. `weight` is the common shape weight γ, default 0.001. `slopes` and `crossing` default to true. `late_start` activates late conditions, disabled when omitted. `late_slope` defaults to 1. `interference_smoothness` defaults to 0.001. The oil baseline uses 0.01. `curvature` chooses `angle` (default), `normalized_slope` (Frobenius scaling) or `slope_change` (explicit weights applied to squared slope changes). Ordered pairs double the specified cross weight.

* `constraint_scaling="cumming"` divides `weight` by the mean squared tolerance across inequality rows, counting 0.01 for slopes and 0.1 for log derivatives. The default `"none"` uses the supplied weight directly. Read `effective_constraint_weight` and `constraint_rows_slope_value` in diagnostics.
* `ordered_constraints=true` counts each reciprocal interference response twice in slope, crossing and late comparisons. This also affects the tolerance average and any common-line intercept. The default is `false`. Both choices keep one unknown curve per reciprocal pair and the same curvature weighting. See the [Figure 3.36 comparison](fig336.md).
* `late_mode="line"` is the previous shared intercept. `"terminal"` compares late slopes to `late_slope` and terminal log derivatives to well 1. `"reference"` takes the reference slope from well 1's last segment. Both use segments beginning at or after `late_start`. Include a knot at the cutoff and at least one later knot. Set `late_epsilon` to permit a nonnegative deviation on each of these paired bounds, default zero.

Optional `constraints.history_nodes` logarithmically re-spaces that many leading knots through each pair's maximum observed lag. Both grids must end in at least one identical tail knot beyond every pair's horizon. For reciprocal pairs the longer of the two directional histories sets the endpoint. See [the penalty equations](constrained.md) and [the reconstruction](cumming.md).

## Audit each inverse result

| File | How to use it |
|---|---|
| `pressure.csv` | Compare observed and predicted absolute pressures by receiver and time. Residual is observed minus predicted. A zero `used` flag marks missing or excluded readings. Their residual and effective weight fields are blank. |
| `rates.csv` | Compare measured and fitted signed levels and fitted minus measured adjustments by source. |
| `response.csv` | Inspect unit-rate drawdown, fitted and initial derivative, log derivative and startup power by receiver, source and actual knot. Disconnected pairs have zero power and blank log derivative. `beyond_history` marks knots beyond the pair-specific history when selected, otherwise beyond the last used sample relative to the first start. |
| `contributions.csv` | Sum signed drawdowns over sources at each time and receiver. Subtract that sum from the fitted datum to reproduce predicted pressure. See [why this matters](arrival.md). |
| `prediction.csv` | Absolute predictions on the separate schedule if requested. |
| `penalties.csv` | Weighted residuals and squared costs in solver order within each smoothing and shape term. Sum `squared_cost` by term and compare with diagnostics. |
| `singular_values.csv` | Singular values of the pressure sensitivity matrix. Priors are excluded. |
| `diagnostics.json` | Inputs after merging run defaults, fitted datums, counts, pressure costs and RMS by gauge, overall RMS, objective terms, termination, rank, optimality and warnings. |

In `diagnostics.json`, `smoothness` is the weight used for the reported fit. For an automatic run, `controls.smoothness` remains `"auto"` and `smoothing_path` lists the candidates with `smoothness`, `pressure_cost`, `effective_df`, `score` and `error`. For a numeric weight, `smoothing_path` is empty.

To check a GCV score, let `n` be the sum of `readings_used` and compute `n × pressure_cost / (n − effective_df)²`. Failed fits and candidates with less than one remaining degree of freedom have a null score. The search requires pressure variation within at least one gauge and at least two valid scores. The solver refits the candidate with the lowest score. The reported `nfev` counts this final fit only.

To audit the pressure term, sum `weight × residual²` over rows marked used. To compare runs with different penalties, prioritize predictions on independent schedules. Their objectives have different definitions. A small residual or successful termination alone cannot establish connectivity.
