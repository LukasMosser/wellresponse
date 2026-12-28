"""Refit reconstructed Fig. 3.32 buildups and score the pair 1–3 arrival time.

Reads the Imperial PDF locally and writes aggregate diagnostics only.
See docs/thesis-refit.md for the assumptions behind the pressure selection.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pdfplumber

from wellresponse import averaged_step

if __package__:
    from .arrival_diagnosis import OUT, P0, refit, thresholds, write_csv
    from .thesis_curves import drop_time
    from .thesis_pressure import SCHEDULE, SHA256, buildups, derivative, sample_lags
else:
    from arrival_diagnosis import OUT, P0, refit, thresholds, write_csv
    from thesis_curves import drop_time
    from thesis_pressure import SCHEDULE, SHA256, buildups, derivative, sample_lags


def observations(pages):
    """Assemble gauge-specific pressure samples and all source rate changes."""
    gauges = []
    for well in range(3):
        times, values = [], []
        for start, lag, drawdown in buildups(pages, well, multi=True):
            offsets = sample_lags(pages, well, lag, "buildup_template")
            times.extend(start + offsets)
            values.extend(P0 - np.interp(offsets, lag, drawdown))
        gauges.append((np.array(times), np.array(values)))
    t = np.unique(np.concatenate([x for x, _ in gauges]))
    p = np.full((len(t), 3), np.nan)
    for well, (x, y) in enumerate(gauges):
        p[np.searchsorted(t, x), well] = y
        np.testing.assert_array_equal(p[np.isfinite(p[:, well]), well], y)

    # The last entry in each schedule marks the end of observation, with no rate jump.
    starts = np.unique([s for history in SCHEDULE for s, _ in history[:-1]])
    rates = np.zeros((len(starts), 3))
    for well, history in enumerate(SCHEDULE):
        for start, level in history[:-1]:
            rates[starts >= start, well] = level
    return t, p, starts, rates


def score(model, p, end, reference, phi, floor):
    def step(lag):
        return averaged_step(
            lag, model.grid_for(2, 0), model.log_derivative[2, 0], 0.0, power=model.power[2, 0]
        )

    result = thresholds(step, end)
    if result["hour_1psi"] is not None:
        result["error_hours"] = result["hour_1psi"] - reference
    error = model.residuals
    pressure = phi * np.sum(np.nansum(error**2, axis=0) / np.nansum((P0 - p) ** 2, axis=0))
    np.testing.assert_allclose(pressure, model.terms["pressure"], rtol=1e-8)
    rms = np.sqrt(np.nanmean(error**2, axis=0))
    result.update(
        rmse_psi=np.sqrt(np.nanmean(error**2)),
        rms_w1=rms[0],
        rms_w2=rms[1],
        rms_w3=rms[2],
        min_error=np.nanmin(error),
        max_error=np.nanmax(error),
        objective=model.objective,
        **model.terms,
        pair13_floor_hits=np.count_nonzero(model.log_derivative[2, 0] <= floor + 1e-4),
        nfev=model.nfev,
        rank=model.data_rank,
        parameters=model.parameter_count,
        optimality=model.optimality,
        termination=model.termination,
        warnings=" | ".join(model.warnings),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=OUT / "thesis_refit.csv")
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != SHA256:
        parser.error("Use the Imperial PDF identified in docs/thesis-pressure.md")

    rows = []
    with pdfplumber.open(args.pdf, pages=[64, 69, 70, 71]) as pdf:
        pages = {p.page_number: p for p in pdf.pages}
        t, p, starts, rates = observations(pages)
        print(len(t), "distinct times and", np.isfinite(p).sum(axis=0), "pressures per well")
        for method, floor in (("angle", -70.0), ("normalized_slope", -160.0)):
            for phi in (1000.0, 500.0):
                row = {"method": method, "log_floor": floor, "phi": phi}
                try:
                    fit = refit(t, p, starts, rates, phi=phi, curvature=method, log_floor=floor)
                except RuntimeError as exc:
                    row["status"] = str(exc)
                else:
                    # The solid Fig. 3.37 derivative is used for scoring only.
                    benchmark = drop_time(*derivative(pages, 36, 2, 0))
                    row.update(status="ok", reference_h=benchmark)
                    row.update(score(fit, p, t[-1], benchmark, phi, floor))
                print(method, phi, row["status"], row.get("hour_1psi"), flush=True)
                rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
