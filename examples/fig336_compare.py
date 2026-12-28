"""Compare simultaneous objective contributions, keeping the solver clock separate.

No PDF dependencies. Run on the distributed scalar tables or regenerate those
with fig336_measure.py and fig336_replay.py first.
"""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
TERMS = ("pressure", "curvature", "constraint")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matrix(rows, keys=TERMS):
    return np.array([[float(row[k]) for k in keys] for row in rows])


def distance(target, actual, px):
    """Maximum vertical chart error across terms for every pair of states.

    A zero in the replay cannot reproduce a strictly positive chart value.
    No artificial floor, independent time shifts or amplitude corrections.
    """
    if np.any(target <= 0) or np.any(actual < 0):
        raise ValueError("Expected positive targets and nonnegative replay costs")
    with np.errstate(divide="ignore"):
        delta = np.log10(actual)[None, :, :] - np.log10(target)[:, None, :]
    return px * np.max(abs(delta), axis=2)


def touches(target, actual, tolerance):
    """Can a target box intersect any positive log-linear segment?

    Intersect the admissible interpolation intervals for the three costs.
    Endpoints with zeros are omitted from this log-space sensitivity check.
    """
    positive = np.all(actual > 0, axis=1)
    keep = positive[:-1] & positive[1:]
    left = np.log10(actual[:-1][keep])
    delta = np.log10(actual[1:][keep]) - left
    center = np.log10(target)[:, None, :] - left
    constant = delta == 0
    step = np.where(constant, 1, delta)
    a, b = (center - tolerance) / step, (center + tolerance) / step
    lo = np.where(constant, 0, np.minimum(a, b)).max(axis=2)
    hi = np.where(constant, 1, np.maximum(a, b)).min(axis=2)
    valid = np.all(~constant | (abs(center) <= tolerance), axis=2)
    return np.any(valid & (np.maximum(0, lo) <= np.minimum(1, hi)), axis=1)


def score(observed, run):
    target = matrix(observed)
    calculated = matrix(run)
    px = float(observed[0]["pixels_per_decade"])
    d = distance(target, calculated, px)
    nearest = d.argmin(axis=1)
    interpolated = touches(target, calculated, 2 / px) | (d.min(axis=1) <= 2)
    n = len(target)
    direct = np.diag(d)
    if len(direct) != n:
        raise ValueError("Expected at least as many solver states as plotted states")
    name = run[0]["case"]
    by_class = matrix(run[:2], ("main", "interference"))
    increases = by_class[1] / by_class[0]
    comparison = []
    for i, j in enumerate(nearest):
        row = {
            "case": name,
            "state": i,
            "direct_max_px": direct[i],
            "nearest_update": j,
            "nearest_max_px": d[i, j],
            "segment_2px": int(interpolated[i]),
        }
        for k, key in enumerate(TERMS):
            row[key + "_target"] = target[i, k]
            row[key + "_direct"] = calculated[i, k]
            row[key + "_nearest"] = calculated[j, k]
        comparison.append(row)

    # The starting and terminal states are known boundaries. For intermediate
    # points also report an optimistic bound allowing ANY accepted state.
    summary = {
        "case": name,
        "updates": len(run) - 1,
        "start_max_px": d[0, 0],
        "end_max_px": d[-1, -1],
        "direct_1px": np.sum(direct <= 1),
        "direct_2px": np.sum(direct <= 2),
        "any_1px": np.sum(d.min(axis=1) <= 1),
        "any_2px": np.sum(d.min(axis=1) <= 2),
        "segment_2px": np.sum(interpolated),
        "any_factor_two": np.sum(d.min(axis=1) <= px * np.log10(2)),
        "median_nearest_factor": 10 ** (np.median(d.min(axis=1)) / px),
        "peak_constraint_share": np.max(calculated[:, 2] / calculated.sum(axis=1)),
        "initial_constraint": calculated[0, 2],
        "initial_curvature": calculated[0, 1],
        "first_curvature_ratio": calculated[1, 1] / calculated[0, 1],
        "first_main_ratio": increases[0],
        "first_interference_ratio": increases[1],
        "end_pressure": calculated[-1, 0],
        "end_curvature": calculated[-1, 1],
        "end_constraint": calculated[-1, 2],
        "end_pressure_share": calculated[-1, 0] / calculated[-1].sum(),
        "hour_1psi": run[-1]["hour_1psi"],
    }
    return summary, comparison


def roughness(knots):
    """Lower bound on each squared slope-change norm from visible intervals."""
    for row in knots:
        name = row["pair"]
        main = name[0] == name[1]
        visible = float(row["sum_slope_change_squared"])
        hidden = int(row["invisible_intervals"])
        # For cross curves the jumps from 20 through the hidden intervals to
        # the first visible slope telescope. Equal jumps minimize their SSE.
        missing = 0.0 if main else (20 - float(row["slope_first"])) ** 2 / (hidden + 1)
        yield {
            "pair": name,
            "visible": visible,
            "hidden_intervals": hidden,
            "minimum_hidden": missing,
            "minimum_total": visible + missing,
        }


def coefficients(last, knots):
    """Conditional scales for the previous 30-history-node interpretation."""
    table = list(roughness(knots))
    blue = float(last["curvature"])
    main = sum(int(last["rows_M" + str(i)]) for i in range(1, 4))
    cross = sum(int(last["rows_I" + str(i)]) for i in range(1, 4))
    for diagonal, count, group in [(True, main, "M"), (False, cross, "I")]:
        group_rows = [r for r in table if (r["pair"][0] == r["pair"][1]) == diagonal]
        group_k = sum(r["minimum_total"] for r in group_rows)
        for i, r in enumerate(group_rows, 1):
            rows = int(last[f"rows_{group}{i}"])
            r.update(
                shade=group + str(i),
                rows=rows,
                nominal_cost=blue * rows / (main + cross),
                predicted_rows=count * r["minimum_total"] / group_k,
                common_coefficient=blue * count / ((main + cross) * group_k),
            )
    return table


def constraint_checks(observed, starts, tail_rows):
    """Compare startup with the visible part of the final constraint cost.

    Assume that the last plotted lag is the terminal knot. Crossing rows
    before 17000 h are omitted, giving a lower bound on the final penalty.
    This compares the published solid responses with the tested starts,
    independently of how well their refits converged.
    """
    pairs = ("11", "12", "13", "22", "23", "33")
    for name, geometry, ordered in [
        ("distinct6", "sampled_end", False),
        ("ordered6", "sampled_end", True),
        ("continued", "continued", False),
        ("continued_ordered", "continued", True),
    ]:
        t = next(row for row in tail_rows if row["case"] == geometry)
        start = starts[name]
        gamma = float(start["gamma"])
        z = matrix([t], ["terminal_lnD_" + p for p in pairs])[0]
        jumps = matrix([t], ["late_slope_ssq_" + p for p in pairs])[0]
        multiplicity = np.array([1, 2, 2, 1, 2, 1]) if ordered else np.ones(6)
        late = gamma * (multiplicity @ jumps)
        endpoint = gamma * (multiplicity @ (z - z[0]) ** 2)
        crossing = gamma * (1 + int(ordered)) * float(t["late_crossing_ssq"])
        visible = late + endpoint + crossing
        yield {
            "case": name,
            "gamma": gamma,
            "start_shape": start["constraint"],
            "start_gamma_required": gamma
            * float(observed[0]["constraint"])
            / float(start["constraint"]),
            "visible_unit_slope": late,
            "visible_terminal": endpoint,
            "visible_crossing": crossing,
            "visible_shape": visible,
            "end_gamma_upper": gamma * float(observed[-1]["constraint"]) / visible,
            "terminal_lnD13_minus_lnD11": z[2] - z[0],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Directory containing the CSVs")
    folder = parser.parse_args().out
    observed = read(folder / "fig336_measured.csv")
    comparisons, summaries, starts = [], [], {}
    for name, group in groupby(read(folder / "fig336_replay.csv"), key=lambda r: r["case"]):
        run = list(group)
        starts[name] = run[0]
        row, all_states = score(observed, run)
        comparisons.extend(all_states)
        summaries.append(row)
        print(
            name,
            row["direct_1px"],
            row["any_2px"],
            row["any_factor_two"],
            round(row["median_nearest_factor"], 2),
        )
    write(folder / "fig336_comparison.csv", comparisons)
    write(folder / "fig336_scores.csv", summaries)
    knots = read(folder / "thesis_curves_knots.csv")
    write(folder / "fig336_scales.csv", coefficients(observed[-1], knots))
    tails = read(folder / "fig337_tail.csv")
    write(folder / "fig336_constraints.csv", list(constraint_checks(observed, starts, tails)))


if __name__ == "__main__":
    main()
