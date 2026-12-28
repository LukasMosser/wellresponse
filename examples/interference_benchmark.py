"""Prospective two-well detection rule tested on independent line-source experiments.

Run with 'uv run python examples/interference_benchmark.py --jobs 4' from the
project root. Only the simulator and scoring code see the connection label.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np

from wellresponse import fit_multiwell
from wellresponse.forward import LineSource, simulate

SEED = 842901
N_TRIALS = 128
STARTS = np.arange(12) * 8.0
TIMES = (STARTS[:, None] + np.geomspace(0.015, 8, 9)).ravel()
GRID = np.geomspace(0.015, 96.0, 16)
SIGMA = 0.2
RHO = 0.55
METER = 0.015
MIN_GAIN = 0.10
MIN_WINS = 8
DESIGNS = ("independent", "proportional", "replication", "calibrated")


def schedule(rng, proportional):
    """Produce true levels and metered levels, preserving exact rank in the control."""
    q = rng.uniform(250, 950, size=(len(STARTS), 2)) * [1, -1]
    off = rng.permutation(len(q))
    q[off[:2], 0] = 0
    q[off[2:4], 1] = 0
    measured = q * (1 + rng.normal(0, METER, size=q.shape))
    if proportional:
        q[:, 1] = -0.8 * q[:, 0]
        measured[:, 1] = -0.8 * measured[:, 0]
    return q, measured


def observe(rng, models, datum, proportional):
    true, measured = schedule(rng, proportional)
    clean = simulate(TIMES, STARTS, true, models, p0=datum)
    noise = rng.normal(0, SIGMA, size=clean.shape)
    noise[1:] *= np.sqrt(1 - RHO**2)
    for i in range(1, len(noise)):
        noise[i] += RHO * noise[i - 1]
    return clean + noise, measured, clean, true


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def classify(masked_errors, full_errors, source_rank):
    """Use held-out errors only. The schedule rank is an independent design guard."""
    masked, full = rms(masked_errors), rms(full_errors)
    gain = 1 - full / masked if masked else 0.0

    def blocks(errors):
        return np.mean(np.square(errors).reshape(len(STARTS), -1), axis=1)

    wins = int(np.sum(blocks(full_errors) < blocks(masked_errors)))
    passes = masked > 0 and full <= masked * (1 - MIN_GAIN) and wins >= MIN_WINS
    decision = "detected" if passes else "not_detected"
    return {
        "masked_test_rmse_psi": masked,
        "full_test_rmse_psi": full,
        "rmse_gain": gain,
        "period_wins": wins,
        "passes_score": int(passes),
        "decision": decision if source_rank == 2 else "unresolved",
    }


def detect(p_train, q_train, p_test, q_test, *, calibrated=False):
    """Fit two competing models. No held-out pressure is available to either fit."""
    rank = int(np.linalg.matrix_rank(q_train))
    result = {"source_rank": rank, "decision": "unresolved", "failure": ""}
    controls = {}
    if calibrated:
        # The calibrated test separately supplies one precise flowing level per meter.
        variable = q_train != 0
        variable[variable.argmax(axis=0), np.arange(2)] = False
        weights = np.full_like(q_train, np.inf)
        weights[variable] = (METER * q_train[variable]) ** -2
        controls = {
            "rate_weight": weights,
            "pressure_weight": SIGMA**-2,
            "smoothness": 4.0,
            "derivative_bounds": (1e-9, 0.12),
        }
    errors = []
    for name, mask in (("masked", np.eye(2, dtype=bool)), ("full", None)):
        try:
            fitted = fit_multiwell(
                TIMES,
                p_train,
                STARTS,
                q_train,
                GRID,
                reciprocal=True,
                connected=mask,
                ftol=1e-6,
                max_nfev=300,
                **controls,
            )
            error = fitted.predict(TIMES, STARTS, q_test) - p_test
            if not np.isfinite(error).all():
                raise RuntimeError("nonfinite prediction")
        except (RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result["failure"] = f"{name}: {exc}"
            return result
        errors.append(error)
        result[f"{name}_train_rmse_psi"] = rms(fitted.residuals)
        result[f"{name}_nfev"] = fitted.nfev
        result[f"{name}_rank"] = fitted.data_rank
        result[f"{name}_parameters"] = fitted.parameter_count
        result[f"{name}_warnings"] = " | ".join(fitted.warnings)
    result.update(classify(*errors, rank))
    return result


def trial(key):
    index, linked, design = key
    if design not in DESIGNS:
        raise ValueError("unknown design")
    # The replication and calibration arms use fresh seeds, paired with
    # one another. The initial experiment and proportional control are paired.
    seed = SEED + int(design in ("replication", "calibrated"))
    streams = np.random.SeedSequence([seed, index, int(linked)]).spawn(3)
    physics, training, testing = map(np.random.default_rng, streams)
    self_models = [
        LineSource(radius=physics.uniform(0.15, 0.25), scale=physics.uniform(0.07, 0.12))
        for _ in range(2)
    ]
    delay = np.exp(physics.uniform(0, np.log(32)))
    scale = np.exp(physics.uniform(np.log(0.003), np.log(0.05))) if linked else 0.0
    cross = LineSource(radius=2 * np.sqrt(delay), scale=scale) if linked else None
    models = [[self_models[0], cross], [cross, self_models[1]]]
    datum = physics.uniform(2950, 3050, size=2)
    p, q, _, q_true = observe(training, models, datum, design == "proportional")
    if design == "calibrated":
        anchors = ((q != 0).argmax(axis=0), np.arange(2))
        q[anchors] = q_true[anchors]
    test, test_q, clean, true_q = observe(testing, models, datum, False)
    scores = detect(p, q, test, test_q, calibrated=design == "calibrated")
    # Truth-only quantity for post hoc interpretation. Never used by detect().
    own = [[self_models[0], None], [None, self_models[1]]]
    signal = clean - simulate(TIMES, STARTS, true_q, own, p0=datum)
    return {
        "trial": index,
        "design": design,
        "linked": int(linked),
        "cross_delay": float(delay) if linked else "",
        "cross_scale": float(scale),
        "test_signal_rms_psi": rms(signal),
        **scores,
    }


def wilson(k, n, level=0.95):
    """Binomial score bounds. A zero denominator is explicitly undefined."""
    if not n:
        return None, None
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - radius), min(1.0, centre + radius)


def summarize(rows, design):
    subset = [row for row in rows if row["design"] == design]
    counts = {"design": design}
    classified = [row for row in subset if row["decision"] != "unresolved"]
    for truth, prefix, pos, neg in ((1, "linked", "tp", "fn"), (0, "disconnected", "fp", "tn")):
        group = [r for r in subset if r["linked"] == truth]
        counts[prefix] = len(group)
        counts[pos] = sum(r["decision"] == "detected" for r in group)
        counts[neg] = sum(r["decision"] == "not_detected" for r in group)
        counts[f"{prefix}_unresolved"] = len(group) - counts[pos] - counts[neg]
        counts[f"{prefix}_passes_score"] = sum(r.get("passes_score", 0) for r in group)
    counts["fit_failures"] = sum(bool(r["failure"]) for r in subset)
    counts["coverage"] = len(classified) / len(subset)
    tp, tn, fp, fn = (counts[key] for key in ("tp", "tn", "fp", "fn"))
    for metric, k, n in (("detection_rate", tp, tp + fn), ("false_positive_rate", fp, fp + tn)):
        counts[metric] = k / n if n else None
        counts[f"{metric}_lo"], counts[f"{metric}_hi"] = wilson(k, n)
    counts["accuracy"] = (tp + tn) / len(classified) if classified else None
    # Conservative simultaneous bounds on the two strata. Avoid pooling
    # different binomial probabilities as if all trials were exchangeable.
    bounds = [(None, None)] * 2
    if tp + fn and fp + tn:
        bounds = [wilson(tp, tp + fn, 0.975), wilson(tn, tn + fp, 0.975)]
    for i, suffix in enumerate(("lo", "hi")):
        counts["accuracy_" + suffix] = (
            ((tp + fn) * bounds[0][i] + (tn + fp) * bounds[1][i]) / len(classified)
            if bounds[0][i] is not None
            else None
        )
    return counts


def write(path, rows):
    # Failures lack some diagnostics. Preserve the trial and every available field.
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="per class and design")
    parser.add_argument("--jobs", type=int, default=1, help="parallel worker count")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    if args.trials < 1 or args.jobs < 1:
        parser.error("--jobs and --trials must be positive")
    keys = [
        (i, linked, design)
        for i in range(args.trials)
        for linked in (False, True)
        for design in DESIGNS
    ]
    if args.jobs == 1:
        rows = list(map(trial, keys))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(trial, keys))
    totals = [summarize(rows, design) for design in DESIGNS]
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "interference_trials.csv", rows)
    write(args.output / "interference_summary.csv", totals)
    for row in totals:
        print(row)


if __name__ == "__main__":
    main()
