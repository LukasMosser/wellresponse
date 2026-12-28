"""Run a controlled family-by-stress suite with separate input and scoring stages."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from wellresponse import fit
from wellresponse.forward import FAMILIES, SCENARIOS, make_case

ROOT = Path(__file__).resolve().parents[1]
BASE_SEED = 22001


def invert(t, p, s, q, noise_p, noise_q, clean, auto_smoothing=False):
    # The automatic fit uses noise scales only for the same calibrated meter prior.
    grid = np.geomspace(0.01, t[-1], 31)
    weights = None
    if not clean:
        weights = np.full_like(q, (noise_p / noise_q) ** 2)
        weights[0] = np.inf
    strength = "auto" if auto_smoothing else ((0.05 if clean else 1.0) * noise_p / 0.35) ** 2
    return fit(
        t,
        p,
        s,
        q,
        grid,
        rate_weight=weights,
        smoothness=strength,
        ftol=1e-9,
        max_nfev=150,
    )


def rms(a):
    return float(np.sqrt(np.mean(a**2)))


def score(case, m):
    """All answers and all validation pressures are used only here."""
    t = case.lags
    estimated = np.exp(np.interp(np.log(t), np.log(m.grid), m.log_derivative))
    inner = (t >= 0.5) & (t <= 0.5 * t[-1])
    d = case.derivative
    ph = m.predict(case.validation_t, case.validation_starts, case.validation_rates)
    target = case.validation_pressure
    d_err = rms((estimated - d)[inner]) / rms(d[inner])
    out_err = rms(target - ph) / rms(case.p0 - target)
    return {
        "train_rms": rms(m.residuals),
        "test_nrmse_pct": 100 * out_err,
        "derivative_inner_pct": 100 * d_err,
        "derivative_full_pct": 100 * rms(estimated - d) / rms(d),
        "p0_abs_error": abs(m.p0 - case.p0),
        "q_rms": rms((m.rates - case.true_rates)[case.true_rates != 0]),
        "rank": m.data_rank,
        "params": m.parameter_count,
        "nfev": m.nfev,
        "pass_d": int(d_err < 0.05),
        "pass_test": int(out_err < 0.05),
        "warnings": " | ".join(m.warnings),
    }


def smoothing_diagnostics(model):
    """Report the selected candidate and any failed alternatives."""
    path = model.smoothing_path
    selected = next(point for point in path if point.smoothness == model.smoothness)
    strengths = [point.smoothness for point in path]
    return {
        "smoothness": model.smoothness,
        "smoothing_score": selected.score,
        "effective_df": selected.effective_df,
        "pressure_cost": selected.pressure_cost,
        "smoothing_candidates": len(path),
        "smoothing_failed": sum(point.score is None for point in path),
        "smoothing_endpoint": int(model.smoothness in (min(strengths), max(strengths))),
    }


def run(spec, auto_smoothing=False):
    family, scenario, seed = spec
    row = {"family": family, "scenario": scenario, "seed": seed, "status": "ok"}
    case = make_case(family, scenario, seed)
    try:
        m = invert(
            case.t,
            case.pressure,
            case.starts,
            case.rates,
            case.sigma_p,
            case.sigma_q,
            scenario == "clean",
            auto_smoothing,
        )
        if auto_smoothing:
            row.update(smoothing_diagnostics(m))
        row.update(score(case, m))
    except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        row.update(status=str(exc), pass_d=0, pass_test=0)
    return row


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for key in [
            (row["family"], row["scenario"]),
            ("all", row["scenario"]),
            (row["family"], "all"),
            ("all", "all"),
        ]:
            groups[key].append(row)
    for (family, scenario), sample in groups.items():
        good = [r for r in sample if r["status"] == "ok"]
        result = {
            "family": family,
            "scenario": scenario,
            "trials": len(sample),
            "failed": len(sample) - len(good),
            "derivative_pass": sum(r["pass_d"] for r in sample),
            "prediction_pass": sum(r["pass_test"] for r in sample),
        }
        for metric in ["test_nrmse_pct", "derivative_inner_pct", "derivative_full_pct"]:
            for k in [50, 95]:
                result[f"{metric}_p{k}"] = (
                    np.percentile([r[metric] for r in good], k) if good else ""
                )
        yield result


def write(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument(
        "--auto-smoothing",
        action="store_true",
        help="Select smoothing from training data and write forward_auto_*.csv",
    )
    args = ap.parse_args()
    if min(args.seeds, args.workers) < 1:
        ap.error("seeds and workers must both be positive")
    cases = [(f, s, BASE_SEED + i) for i in range(args.seeds) for f in FAMILIES for s in SCENARIOS]
    args.out.mkdir(parents=True, exist_ok=True)
    worker = partial(run, auto_smoothing=args.auto_smoothing)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(worker, cases, chunksize=5))
    summary = list(summarize(rows))
    prefix = "forward_auto" if args.auto_smoothing else "forward"
    write(args.out / f"{prefix}_trials.csv", rows)
    write(args.out / f"{prefix}_summary.csv", summary)
    for row in summary:
        if row["family"] == "all":
            print(row)


if __name__ == "__main__":
    main()
