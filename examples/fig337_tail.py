"""Test late-time knot spacings using the solid paths of Razminia Fig. 3.37.

Run from the repository root with the exact Imperial PDF used by thesis_curves:
    python examples/fig337_tail.py --pdf literature/Razminia-K-2021-PhD-Thesis.pdf

The original PDF coordinates retain smaller slope changes than an SVG generated
by Cairo. Only summary measurements are exported. We fit independent continuous
linear splines in ln(t), ln(D) with shared or pair-specific knots. We sum the BIC
expression for each path, allowing a different residual scale per path. It is a
ranking heuristic for rounded drawing coordinates. These vertices are correlated
and do not constitute independent pressure measurements. Equally spaced knots
beyond the drawing and their final lag are hypotheses, not observed quantities.
"""

import argparse
import csv
import hashlib
import re
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .thesis_curves import DIGEST, OUT, PDF
else:
    from thesis_curves import DIGEST, OUT, PDF

PAIRS = ("11", "12", "13", "22", "23", "33")
LATE = 17_000
END = 1_340_000
# Knot 30 of each pair from results/paper_knots.csv, data=thesis and case=scaled.
# Times are rounded to .01 h. No deconvolved or simulated values enter here.
HORIZON = dict(
    zip(PAIRS, (13370.98, 13297.24, 13370.98, 13197.24, 13297.24, 13197.27), strict=True)
)


def read_paths(pdf, *, regularize_x=True):
    """Decode only the known figure object of the hash-checked repository edition."""
    data = pdf.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected the Imperial PDF identified in docs/thesis-curves.md")
    # PDF object 970 is the embedded Form XObject of Fig. 3.37 on PDF page 69.
    # Its Flate stream contains six dashed/solid pairs in the same stroke order
    # as thesis_curves. A generic PDF parser is unnecessary for this fixed file.
    obj = data.split(b"\n970 0 obj\r\n", 1)[1]
    stream = obj.split(b"stream\r\n", 1)[1]
    drawing = zlib.decompress(stream).decode("latin-1")
    for pair, section in zip(PAIRS, drawing.split(" RG\n")[1:], strict=True):
        line = section.split("[] 0 d\n", 1)[1].split("\nS", 1)[0]
        coords = re.findall(r"^([\d.]+) ([\d.]+) [ml]$", line, flags=re.MULTILINE)
        x, y = np.asarray(coords, float).T
        # Major ticks span x=1875..13035 and y=757.5..6352.5 over 8 decades.
        # The path is sampled uniformly in log time. Its x coordinates are
        # rounded to 0.1 above 10000, coarser than the y coordinates (0.01).
        # Regress on vertex index, omitting possible clipped path endpoints.
        index = np.arange(len(x))
        coeff = np.polyfit(index[2:-1], x[2:-1], 1)
        regular_x = np.polyval(coeff, index)
        if len(x) < 200 or np.max(abs(x[1:] - regular_x[1:])) > 0.06:
            raise ValueError(f"Unexpected sampling of path {pair}")
        t = regular_x if regularize_x else x
        log_t = ((t - 1875) / 1395 - 3) * np.log(10)
        log_d = ((y - 757.5) / 699.375 - 7) * np.log(10)
        yield pair, (log_t, log_d)


def spline(u, y, breaks):
    """Ordinary least squares with one change in slope per visible break."""
    design = np.column_stack((np.ones_like(u), u, np.maximum(0, u[:, None] - breaks)))
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    return y - design @ coef, coef


def score(paths, spacing, start, low, high, *, knots=None, fitted=0):
    """Fit each visible portion, allowing separate intercepts and slopes."""
    bic = sse = observations = parameters = 0
    rms = {}
    for pair, (x, y) in paths.items():
        mask = (x >= np.log(low)) & (x <= np.log(high))
        u = x[mask] - np.log(start)
        # Only test breaks with at least two visible vertices to their right.
        breaks = np.arange(spacing, u[-2], spacing) if knots is None else knots[pair]
        errors, coef = spline(u, y[mask], breaks)
        n, k = len(u), len(coef)
        mse = errors @ errors / n
        rms[pair] = np.sqrt(mse)
        bic += n * np.log(mse) + k * np.log(n)
        observations += n
        parameters += k
        sse += mse * n
    # For freely optimized breaks the positions are also fitted parameters.
    bic += fitted * np.log(observations)
    parameters += fitted
    return dict(
        n=observations,
        parameters=parameters,
        bic_score=bic,
        rmse_ln=np.sqrt(sse / observations),
        **{f"rmse_ln_{p}": rms.get(p) for p in PAIRS},
    )


def terminal_metrics(paths, end, knots):
    """Unweighted squared violations, once per distinct pair, starting at 17k."""
    nodes, values, penalties = {}, {}, {}
    for pair, (x, y) in paths.items():
        mask = x >= np.log(LATE)
        _, coef = spline(x[mask] - np.log(LATE), y[mask], knots[pair])
        grades = np.cumsum(coef[1:])
        nodes[pair] = np.r_[0.0, knots[pair], np.log(end / LATE)]
        values[pair] = coef[0] + np.r_[0, np.cumsum(grades * np.diff(nodes[pair]))]
        penalties[pair] = np.sum((grades - 1) ** 2)

    crossing = {}
    for ij in ("12", "13", "23"):
        crossing[ij] = 0.0
        for well in ij:
            own = 2 * well
            t = np.union1d(nodes[ij], nodes[own])
            excess = np.interp(t, nodes[ij], values[ij]) - np.interp(t, nodes[own], values[own])
            crossing[ij] += np.sum(np.maximum(0, excess) ** 2)
    terminal = np.array([values[p][-1] for p in PAIRS])
    return dict(
        late_unit_slope_ssq=sum(penalties.values()),
        late_crossing_ssq=sum(crossing.values()),
        terminal_ref_ssq=np.sum((terminal - terminal[0]) ** 2),
        **{f"terminal_lnD_{p}": values[p][-1] for p in PAIRS},
        **{f"late_slope_ssq_{p}": q for p, q in penalties.items()},
        **{f"late_crossing_ssq_{p}": q for p, q in crossing.items()},
    )


def history_controls(paths, end):
    """Continue the 30 historical knots and insert 17k and the observed end.

    The final cross break can be supported by as few as two samples. We also
    test a five-sample minimum, using self spacing on all pairs, and resetting
    the phase of the lattice at 17k rather than extending from the history.
    """
    for mode in ("continued", "min_five", "self_spacing", "reset_at_late"):
        knots = {}
        for pair, (x, _) in paths.items():
            horizon = HORIZON[pair]
            first = 0.001 if pair[0] == pair[1] or mode == "self_spacing" else 1.0
            step = np.log(horizon / first) / 29
            start = LATE if mode == "reset_at_late" else horizon
            limit = x[-5] if mode == "min_five" else x[-2]
            points = np.arange(np.log(start) + step, limit, step)
            knots[pair] = points[points > np.log(LATE)] - np.log(LATE)
        yield dict(
            case=mode,
            start_h=LATE,
            assumed_end_h=end,
            visible_from_h=LATE,
            visible_to_h=100_000,
            **score(paths, None, LATE, LATE, 100_000, knots=knots),
            **terminal_metrics(paths, end, knots),
            **{f"segments_{p}": len(knots[p]) + 1 for p in PAIRS},
        )


def free_break_control(paths, end):
    """Relax the five shared visible knots, starting at uniform spacing."""

    def residuals(breaks):
        errors = []
        for x, y in paths.values():
            mask = x >= np.log(LATE)
            errors.append(spline(x[mask] - np.log(LATE), y[mask], breaks)[0])
        return np.concatenate(errors) * 1e6

    h = np.log(end / LATE) / 6
    initial = h * np.arange(1, 6)
    # Separate bounds keep the five fitted breaks ordered throughout.
    opt = least_squares(residuals, initial, bounds=(initial - 0.45 * h, initial + 0.45 * h))
    if not opt.success:
        raise RuntimeError(opt.message)
    knots = dict.fromkeys(PAIRS, opt.x)
    return dict(
        case="free_breaks",
        start_h=LATE,
        assumed_end_h=end,
        visible_from_h=LATE,
        visible_to_h=100_000,
        segments=6,
        **score(paths, None, LATE, LATE, 100_000, knots=knots, fitted=len(opt.x)),
        **terminal_metrics(paths, end, knots),
        **{f"break_{i}_h": LATE * np.exp(b) for i, b in enumerate(opt.x, 1)},
    )


def compare(paths, case, *, start=LATE, end=END, low=LATE, high=100_000):
    """Rank counts within each window. Changing the window changes the samples."""
    candidates = []
    for count in range(1, 41):
        spacing = np.log(end / start) / count
        candidates.append(
            dict(
                case=case,
                start_h=start,
                assumed_end_h=end,
                visible_from_h=low,
                visible_to_h=high,
                segments=count,
                spacing_ln=spacing,
                **score(paths, spacing, start, low, high),
            )
        )
    candidates.sort(key=lambda row: row["bic_score"])
    for rank, row in enumerate(candidates, 1):
        row["rank"] = rank
        row["delta_bic"] = row["bic_score"] - candidates[0]["bic_score"]
    return candidates


def measure(paths, uncorrected):
    yield from compare(paths, "baseline")
    # Test a second endpoint inferred from the plot sampling itself. It is
    # about exp(2) times the longest measured history, versus 10**2 above.
    last = {p: np.exp(x[-1]) for p, (x, _) in paths.items()}
    end = max(last.values())
    for row in compare(paths, "sampled_end", end=end)[:2]:
        breaks = row["spacing_ln"] * np.arange(1, row["segments"])
        row.update(terminal_metrics(paths, end, dict.fromkeys(PAIRS, breaks)))
        row.update({f"last_sample_{p}_h": t for p, t in last.items()})
        yield row
    yield free_break_control(paths, end)
    yield from history_controls(paths, end)
    # Test sensitivity to retaining the coarser, rounded x coordinates.
    yield from compare(uncorrected, "raw_x")[:2]
    # The spacing search makes no assumption about the unobserved last knot.
    # Report its best grid point separately from the integer-count comparison.
    grid = np.arange(0.09, 1.5001, 0.0001)
    stats = (score(paths, h, LATE, LATE, 100_000) for h in grid)
    h, fit = min(zip(grid, stats, strict=True), key=lambda item: item[1]["bic_score"])
    yield dict(
        case="free_spacing",
        start_h=LATE,
        visible_from_h=LATE,
        visible_to_h=100_000,
        spacing_ln=h,
        **fit,
    )
    controls = [
        ("shorter_end", {"end": 1_320_000}),
        ("longer_end", {"end": 1_360_000}),
        ("earlier_start", {"start": 16_800, "low": 17_200}),
        ("same_window", {"low": 17_200}),
        ("later_start", {"start": 17_200, "low": 17_200}),
        ("truncate_early", {"high": 70_000}),
        ("truncate_late", {"high": 90_000}),
    ]
    for name, options in controls:
        yield from compare(paths, name, **options)[:2]
    # Leave out the curve with the strongest visible changes in slope.
    others = {p: xy for p, xy in paths.items() if p != "33"}
    yield from compare(others, "omit_33")[:2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    paths = dict(read_paths(args.pdf))
    rows = list(measure(paths, dict(read_paths(args.pdf, regularize_x=False))))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "fig337_tail.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})
            if row.get("rank", 1) == 1 and "spacing_ln" in row:
                print(row["case"], row.get("segments", "free"), f"Δln(t)={row['spacing_ln']:.6f}")


if __name__ == "__main__":
    main()
