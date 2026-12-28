# Fit one well from two CSV files

For named runs, full diagnostics, predictions, multiwell fits and forward simulations, see the [case-file CLI](run.md).

The command reads local files and writes a unit-rate response, an observation-by-observation pressure match, the fitted rate history and a diagnostic summary. It makes no network requests. After installation you can use either `wr` or `python -m wellresponse`. To run directly from a checkout with uv, use `uv run wr`.

## Replay the Imperial example

From the project root, run the following command with an unused output directory.

```sh
uv run wr \
  digitized/imperial/2002_pressure.csv digitized/imperial/2008_table1.csv \
  --time-col time_inferred --pressure-col p_red_5pct \
  --start-col start --rate-col q_measured \
  --p0 60 --first-lag 2 --nodes 21 --initial 0.5 \
  --rate-weight 44.8676 --smoothness 1.21351 \
  --output results/imperial-cli
```

Expect a pressure RMS near **1.01118** over 273 samples and a first fitted rate near **1.57332**. The fit uses only the measured rate column. The two published rate estimates in Table 1 remain available for comparison. The pressure times are inferred from the plotted data. See the [reconstruction notes](../digitized/imperial/README.md) for the assumptions and the sensitivity to timing.

The reference run reported pressure sensitivity rank **26 of 29**. All eight nonzero rates can move, so the pressure match alone cannot distinguish a common rescaling of the rates from an inverse rescaling of the response. The measured-rate penalty anchors that scale.

## Prepare a well history

Use comma-separated UTF-8 files with one header row and finite decimal numbers. Blank lines are skipped. Header names are case-sensitive. The default command is

```sh
wr pressure.csv rates.csv --output run-01
```

| File | Default columns | How to supply other names |
|---|---|---|
| Pressure | `time,pressure` | `--time-col time_h --pressure-col pressure_psi` |
| Rates | `start,rate` | `--start-col start_h --rate-col rate_stb_d` |

Use the same time origin and time unit in both files. Supply absolute pressures at their recorded times and rate **levels** in increasing order of start time. Production is positive and injection negative. Include each shut-in as an explicit zero. The initial rate before the first start is zero. Each rate persists until the next start, and the last continues through the end of the observations. An extra end-time column is ignored. Include the full preceding schedule even when fitting only buildup pressures.

## Choose the fit

- The default uses point pressures. If every pressure is the average over an interval ending at its reported time, set `--duration` to the common interval length in the time unit of the CSVs. For a daily average over day zero in a history measured in days, record the first time as 1 and pass `--duration 1`. This assumes a full-day mean. Check how shut-ins and partial days were recorded.
- Omit `--p0` to estimate the starting pressure or supply a known value. The default holds all rates fixed. Set a positive `--rate-weight` to allow changes to nonzero rates, with larger values penalizing adjustments more heavily. Shut-ins remain fixed at zero.
- Use `--nodes` to change the default 21 log-spaced lag nodes. The first lag defaults to the shortest positive time from a period start to a subsequent observation. The last is the latest observation time minus the first rate start. Set `--first-lag` explicitly if clock precision makes the shortest lag unreliable. It must be positive and smaller than the last lag.
- The default `--penalty curvature` penalizes changes in log-log slope, including a departure from the early unit slope. Choose `--penalty slope` to penalize normalized first slopes. `--smoothness` and `--pressure-weight` both default to 1. Weights multiply sums of squared errors. Revisit them after a change of units.
- To select the smoothing weight from the observed pressures, use `--smoothness auto` with either penalty. Generalized cross-validation (GCV) compares weighted pressure errors while accounting for the effective degrees of freedom. The search tries nine weights, checks one or two intermediate values and refits the winner.
- `--initial` sets a positive starting derivative across the grid. `--max-nfev` sets the function evaluation budget per fit, which defaults to 300. Run `wr --help` for the complete option list.

## Inspect a run

| Output | Contents |
|---|---|
| `response.csv` | Lag, unit-rate drawdown, its derivative with respect to natural log lag and the natural log of that derivative |
| `pressure.csv` | Observation time, measured pressure, predicted pressure and measured minus predicted residual |
| `rates.csv` | Period start, input rate, fitted rate and fitted minus input adjustment |
| `diagnostics.json` | Initial pressure, objective and its terms, unweighted pressure RMS, largest absolute rate change, counts, grid, controls, smoothing weight and search results, optimality, data rank, parameter count and warnings |

After a run with `--smoothness auto`, `controls.smoothness` records the request and the top-level `smoothness` gives the selected number. Inspect `smoothing_path` for each candidate's weight, weighted pressure cost, effective degrees of freedom, GCV score and any error. The lowest valid score wins. The evaluation count `nfev` covers the final fit only. Use the selected number for a subsequent fixed-weight run on the same data. A numeric weight gives an empty path.

Compare `data_rank` with `parameter_count`. A deficit means that some parameter combinations lack independent support from the pressure data. Check the warnings and the size of each rate adjustment against meter uncertainty. Compare residuals before and after each switch, then repeat with different lag grids or a held-out period. A small pressure RMS alone cannot establish a unique well response.

The command refuses to replace an existing output file. Choose a new directory for each run. Input and fit errors return exit status 2 and a message on standard error.
