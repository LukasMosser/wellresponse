# Volve daily data audit

The workbook supports a retrospective test of **daily pressure prediction** at four producers given seven well histories. A daily average cannot resolve an early-time pressure derivative, the timing of a partial-day shut-in or a unique interference response. I used simple daily prediction models to set a performance baseline. The nonlinear total least-squares solver was tested separately on the published synthetic example.

The shutdown table contains individual pressure measurements. Generate it locally with the audit script below. The public repository includes the code, coverage counts and performance summaries.

## Reproduce

Run from the project root with Python, NumPy, pandas and openpyxl. Supply the unmodified [Equinor workbook](https://github.com/equinor/ref-class-concept-select/blob/main/volve/production_data/Volve%20production%20data.xlsx) ([direct download](https://raw.githubusercontent.com/equinor/ref-class-concept-select/main/volve/production_data/Volve%20production%20data.xlsx)). The script checks its SHA-256 against [Equinor's manifest](https://github.com/equinor/ref-class-concept-select/blob/main/data/manifest.csv) and writes both CSVs beside the script.

```sh
python3 volve/audit.py "/path/to/Volve production data.xlsx"
python3 volve/baseline.py "/path/to/Volve production data.xlsx"
```

Data credit goes to Equinor ASA, ExxonMobil, Bayerngas and the Norwegian Petroleum Directorate. See the [release](https://www.equinor.com/energy/volve-data-sharing) and [workbook terms](https://github.com/equinor/ref-class-concept-select/blob/main/volve/production_data/license.txt) for attribution, noncommercial use and sharing conditions.

## Evaluation window

Train on 1 January 2015 through 3 January 2016 (368 days). Freeze settings and predict 4 January through 5 April 2016 (93 days), inclusive. Retain pre-2015 rate history or explicitly test sensitivity to the unknown initial state. Use recorded volumes as inputs and withhold **all** test pressures, including from rate correction and parameter selection. The dates and pressure summaries have already been inspected. Treat this as a retrospective comparison.

| Well | Full zero-flow days in the test period | Length |
|---|---|---:|
| F-15 D | 5–19 January 2016 | 15 |
| F-1 C | 21 January–5 February 2016 | 16 |
| F-1 C | 29 February–16 March 2016 | 17 |
| F-15 D | 25 March–5 April 2016 | 12 |

Score bias and mean absolute error by well, by shutdown and over the entire test. Compare with persistence from the cutoff and a single-well fit on the same days. Match the gauge's averaging convention where known. Otherwise compare full-day averages against plausible alternative timing assumptions. On-stream hours give duration only. Treat surface liquid as a proxy and test the effect of fluid conversion and changing mobility.

## Reading the audit

- [Coverage](coverage.csv) counts available volume days (oil plus water for producers, water injection for injectors) and pressure days screened to 100–400 bar inclusive. F-12 has 461 zero pressures and F-4 and F-5 have 461 blanks each. Retain their volume histories. F-14 has one zero on 30 August 2015. F-5 switches to production reporting on 11 April 2016, with its first positive oil on 20 April.
- Water cut is total produced water divided by total produced liquid. From Q1 2015 to Q1 2016 it rose from 52.58% to 80.34% for F-1 C and from 5.02% to 55.37% for F-15 D. Check whether constant response functions remain defensible.
- All four screened gauges repeat their own readings on 17–19 January 2015. F-11 on 17 January and F-5 on 4 February 2015 report volume at zero hours. F-1 C has positive hours with zero liquid on 29–30 January. Investigate these dates before fitting.
- The generated `shutdown_windows.csv` lists 45 candidates across the entire workbook. Each has at least four consecutive calendar days with production role OP, zero reported hours, zero oil and water separately, and screened pressure. A missing or failed day breaks a run. An unbracketed run lacks positive liquid on one or both immediately adjacent dates. Review net declines, exact repeats and absolute internal daily steps above 50 bar. These are screening choices. The signed largest step is dated to the second day. Repeats count extra occurrences beyond the first. Duplicate well/date keys trigger an error.
- F-15 D's 73-day run includes a **145.36 bar** rise on 10 July 2016 and the same reported pressure on 66 days. Exclude this run from validation pending gauge checks. F-15 D runs beginning 26 November 2014, 19 July 2015, 23 November 2015 and 25 March 2016 match the 36, 27, 16 and 12 day durations in [Cadena, Table 6-1](https://hdl.handle.net/11250/2619725). The date alignment is inferred from durations.

## Baseline results

I ran [baseline.py](baseline.py) with the original workbook. Each model uses the reported daily volumes up to and including each prediction day. A model that requires future volumes is a conditional reconstruction, so these scores describe an experiment where the rate history is known. All evaluation pressure values are masked before tuning and fitting. The window was selected after inspecting the records. No claim of a prospective test follows.

| Mean absolute pressure error, bar | Frozen last pressure | Own well | All seven wells |
|---|---:|---:|---:|
| F-1 C | 45.72 | 4.34 | 6.02 |
| F-11 | 4.80 | 11.84 | 11.09 |
| F-14 | 4.88 | 1.46 | 1.12 |
| F-15 D | 24.02 | 22.78 | 23.43 |
| All 372 well-days | 19.86 | 10.11 | 10.41 |
| Four shutdowns, 60 well-days | 41.96 | 25.57 | 22.76 |

[Scores by well and period](baseline_scores.csv) include signed bias (prediction minus observation), MAE and RMSE. The shutdown mean weights each day equally. The improvement there comes from F-15 D, where the two shutdown errors remain about 47 and 41 bar with seven wells. The own-well model wins during both F-1 C shutdowns. Persistence wins on F-11 overall. A simple multiwell baseline does not provide consistent evidence of interference. The samples are serially dependent, with only four qualifying events.

The simplest reference holds each gauge's 3 January reading fixed. The two other references use an intercept and ridge regression on a finite linear pressure response, with separate average volumes over lag bands defined by 0, 1, 2, 4, 8, 16, 32, 64 and 128 days. A single source gives eight columns. Seven give 56. The response to each source is unconstrained in sign. This is a statistical comparator, with no Imperial rate adjustment, positivity constraint or reservoir interpretation.

The script assumes uniform rates within each calendar day, uses the preceding 128 days to initialize the windows and averages predicted pressure over each whole day. For a flat lag density between integer delays a and b, this assigns half weight to the two endpoint days and full weight to interior days, divided by b − a. It rescales features using only each fit's training portion and chooses a ridge penalty separately for each well and model by MAE in three consecutive 56-day blocks within training. The expanding training lengths are 200, 256 and 312 days. Refit on all 368 days with the chosen penalty. This is deliberately a finite-memory comparator. A physical history match should test longer memory and the prehistory separately.

**Use Volve twice.** First keep the real rate schedule and generate synthetic pressures from independently specified single-well and interference responses. Include a disconnected pair and changed fluid properties, and hide the truth from the solver. Then use the actual pressures to test whether a physical fit improves the frozen scores using the same information. In both cases test sensitivity to partial-day timing, reservoir-volume conversion and the flagged records. The released daily workbook alone cannot validate short-time storage, an individual pair's connectivity or an absolute reservoir response.
