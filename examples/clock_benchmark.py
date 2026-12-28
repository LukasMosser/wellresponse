"""Paired exploratory check of pressure exclusion around reported rate switches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wellresponse.forward import FAMILIES, make_case

if __package__:
    from .forward_benchmark import ROOT, invert, score, write
else:
    from forward_benchmark import ROOT, invert, score, write


SEEDS = range(32001, 32021)
ARMS = ("meter_noise", "clock", "clock_excluded")
METRICS = {
    "derivative_inner_pct": "pass_d",
    "test_nrmse_pct": "pass_test",
    "derivative_full_pct": None,
}


def keep_pressure(t, reported_starts):
    """Exclude closed intervals around reported changes. Retain startup and the final sample."""
    lag = t[:, None] - reported_starts[None, 1:]
    keep = ~np.any((lag >= -0.5) & (lag <= 10.0), axis=1)
    keep[[0, -1]] = True
    return keep


def evaluate(case, arm):
    keep = np.ones(len(case.t), dtype=bool)
    if arm == "clock_excluded":
        keep = keep_pressure(case.t, case.starts)
    row = {
        "family": case.family,
        "seed": case.seed,
        "arm": arm,
        "observations": int(keep.sum()),
        "omitted": int((~keep).sum()),
        "status": "ok",
    }
    try:
        model = invert(
            case.t[keep],
            case.pressure[keep],
            case.starts,
            case.rates,
            case.sigma_p,
            case.sigma_q,
            False,
        )
        row.update(score(case, model))
    except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        row.update(status=str(exc), pass_d=0, pass_test=0)
    return row


def paired(spec):
    family, seed = spec
    meter = make_case(family, "meter_noise", seed)
    clock = make_case(family, "clock", seed)
    # Prevent changes to upstream random streams from spoiling the pairing.
    for key in ("t", "pressure", "rates", "sigma_p", "sigma_q"):
        np.testing.assert_array_equal(getattr(meter, key), getattr(clock, key))
    return [
        evaluate(meter, "meter_noise"),
        evaluate(clock, "clock"),
        evaluate(clock, "clock_excluded"),
    ]


def summarize(triplets):
    for family in ("all", *FAMILIES):
        group = [x for x in triplets if family == "all" or x[0]["family"] == family]
        if not group:
            continue
        for arm, rows in zip(ARMS, zip(*group, strict=True), strict=True):
            good = [r for r in rows if r["status"] == "ok"]
            out = {
                "family": family,
                "arm": arm,
                "trials": len(rows),
                "failed": len(rows) - len(good),
                "derivative_pass": sum(r["pass_d"] for r in rows),
                "prediction_pass": sum(r["pass_test"] for r in rows),
                "both_pass": sum(r["pass_d"] * r["pass_test"] for r in rows),
                "median_kept": np.median([r["observations"] for r in rows]),
            }
            for metric in METRICS:
                for k in (50, 95):
                    out[f"{metric}_p{k}"] = (
                        np.percentile([r[metric] for r in good], k) if good else ""
                    )
            yield out


def compare(triplets):
    """Score raw changes on complete pairs and pass transitions on all pairs."""
    for family in ("all", *FAMILIES):
        group = [x for x in triplets if family == "all" or x[0]["family"] == family]
        if not group:
            continue
        for comparator in (1, 0):
            pairs = [(x[2], x[comparator]) for x in group]
            for metric, flag in METRICS.items():
                diff = np.array(
                    [a[metric] - b[metric] for a, b in pairs if a["status"] == b["status"] == "ok"]
                )
                row = {
                    "family": family,
                    "arm": "clock_excluded",
                    "versus": ARMS[comparator],
                    "metric": metric,
                    "trials": len(pairs),
                    "pairs_scored": len(diff),
                    "wins": int((diff < 0).sum()),
                    "losses": int((diff > 0).sum()),
                    "ties": int((diff == 0).sum()),
                    "unscored": len(pairs) - len(diff),
                }
                if flag:
                    row["passes_gained"] = sum(a[flag] > b[flag] for a, b in pairs)
                    row["passes_lost"] = sum(a[flag] < b[flag] for a, b in pairs)
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(paired, [(f, i) for i in SEEDS for f in FAMILIES]))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = list(summarize(runs))
    comparisons = list(compare(runs))
    write(args.out / "clock_trials.csv", [row for group in runs for row in group])
    write(args.out / "clock_summary.csv", summary)
    write(args.out / "clock_paired.csv", comparisons)
    for row in summary + comparisons:
        if row["family"] == "all":
            print(row)


if __name__ == "__main__":
    main()
