"""Test candidate pressure normalizations against Razminia's published figures.

Requires numpy, pdfplumber, pypdf and Pillow. See docs/thesis-pressure.md.
Reads the supplied thesis locally. Only aggregate measurements are written.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pdfplumber
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "f7367b808bb2641815cafcc5c7762663c5f186fe6dd74f626c8f5eecde94cc4c"
PHI = 1000.0  # Table 3.1

# Fig. 3.32, hours and STB/day. Each list ends with the observation endpoint.
SCHEDULE = [
    [
        (0, 500),
        (550, 0),
        (600, 1000),
        (3000, 0),
        (3200, 750),
        (9000, 0),
        (9200, 1500),
        (13000, 0),
        (13400, 0),
    ],
    [(100, 1000), (3000, 0), (3100, 2000), (8000, 0), (8600, 1750), (13100, 0), (13300, 0)],
    [(0, 1500), (2000, 0), (2200, 1000), (8000, 0), (8100, 1500), (13100, 0), (13200, 0)],
]

# Figure suffix -> physical PDF page (1-based), y-axis x, approximate zero row,
# decades per tick, final bar x, approximate final pressure y, stacked bar rows.
PANELS = {
    4: (38, 495, 442, 2, 844, 535, 567, 713),
    6: (40, 491, 470, 1, 833, 529, 580, 729),
    7: (41, 520, 456, 2, 882, 545, 585, 735),
    33: (65, 517, 475, 1, 892, 558, 586, 737),
    36: (68, 516, 456, 2, 894, 501, 584, 734),
}


def read_panel(reader, figure):
    page, axis, zero, step, col, row, top, bottom = PANELS[figure]
    rgb = np.asarray(reader.pages[page - 1].images[0].image.convert("RGB"), dtype=float)
    # Calibrate log10 objective to pixel rows from the actual tick marks.
    black = np.flatnonzero(rgb[365 : top - 1, axis - 3].mean(axis=1) < 175) + 365
    ticks = np.array([g.mean() for g in np.split(black, np.flatnonzero(np.diff(black) > 1) + 1)])
    decades = step * (np.arange(len(ticks)) - np.argmin(abs(ticks - zero)))
    scale, origin = np.polyfit(decades, ticks, 1)
    if np.max(abs(ticks - origin - scale * decades)) > 1:
        raise ValueError("Axis ticks do not fit the expected log scale")

    # The final pressure trace can overlap the black objective. Use excess red.
    rows = row + np.arange(-3, 4)
    patch = rgb[rows, col - 1 : col + 2].mean(axis=1)
    center = np.average(rows, weights=np.maximum(patch[:, 0] - patch[:, 1], 0))
    pressure = 10 ** ((origin - center) / scale)
    red, green, blue = rgb[top:bottom, col].T
    selected = (red - blue > 70) & (green < 85)
    shades = np.histogram(red[selected], bins=[0, 162, 212, 256])[0][::-1]
    return pressure, 10 ** (1 / scale), selected.mean(), shades / shades.sum()


def path(pages, number, index):
    return np.array(pages[number].curves[index]["pts"]).T


def buildups(pages, well, multi):
    # Fig. 3.3 or 3.32. y spans 5,000 down to 4,000 psia, x spans 14,000 h.
    page, index, top = (64, well + 3, 456.0784) if multi else (36, 1, 370.2344)
    x, y = path(pages, page, index)
    time = (x - 141.748) * 14000 / 334.8
    drop = (y - top) * 1000 / 73.5696
    schedule = SCHEDULE[well]
    for (start, _), (end, _) in zip(schedule[1::2], schedule[2::2]):
        # Resolve repeated rounded x-coordinates at a shut-in by maximum drawdown.
        first = np.argmax(np.where(abs(time - start) < 0.12, drop, 0))
        last = np.flatnonzero(time >= end - 0.08)[0]
        lag = time[first : last + 1] - start
        lag[-1] = end - start
        # Early x values collapse in the figure. The inferred acquisition grid
        # matches the visible neighboring times and the log-time buildup plots.
        k = np.flatnonzero(lag < 30)
        early = np.where(k < 20, k * 0.001, 0.02 * 1.05 ** (k - 20))
        if np.max(abs(lag[k] - early)) > 0.13:
            raise ValueError("Early-time grid disagrees with the source figure")
        lag[k] = early
        yield start, lag, drop[first : last + 1]


def derivative(pages, figure, i, j):
    # Only solid, recovered curves. Coordinates in PDF points from the top left.
    if figure in (33, 36):  # Figs. 3.34 and 3.37
        index = ((1, 4, 6), (4, 8, 10), (6, 10, 12))[i][j]
        page, top = (66, 125.1364) if figure == 33 else (69, 241.6994)
        x, y = path(pages, page, index)
        return (x - 141.748) / 41.85 - 3, 1 - (y - top) * 8 / 175.9068
    if figure == 4:  # Fig. 3.5
        x, y = path(pages, 39, 201)
        return (x - 141.748) / 45.85656 - 3, -(y - 125.1364) / 43.9767
    x, y = path(pages, 42, {6: 118, 7: 120}[figure])  # Fig. 3.8
    return (x - 141.748) / 35.996 - 5, -(y - 125.1364) / 35.18136


def integral(width, slope):
    out = width.copy()
    np.divide(np.expm1(slope * width), slope, out=out, where=slope != 0)
    return out


def unit_response(lag, xy, initial_slope):
    # Integrate piecewise linear log D(log t) with exact power-law cell integrals.
    x, y = np.log(10) * np.asarray(xy)
    slopes = np.r_[initial_slope, np.diff(y) / np.diff(x)]
    increments = np.exp(y[:-1]) * integral(np.diff(x), slopes[1:])
    steps = np.cumsum(np.r_[np.exp(y[0]) / initial_slope, increments])
    z = np.log(np.maximum(lag, 1e-50))
    k = np.minimum(np.searchsorted(x, z), len(x) - 1)
    at_z = steps[k] + np.exp(y[k]) * integral(z - x[k], slopes[k])
    return np.where(lag > 0, at_z, 0)


def sample_lags(pages, well, lag, selection):
    if selection == "all_vertices":
        return lag
    if selection == "alternate":
        return np.r_[lag[:11], lag[12::2]]
    page, index = [(70, 243), (70, 499), (71, 211)][well]  # Figs. 3.38–40
    offsets = 10 ** ((path(pages, page, index)[0] - 141.748) / 55.8 - 3)
    offsets = offsets[offsets <= lag[-1] + 0.08]
    return offsets if selection == "omit_switch" else np.r_[0, offsets]


def evaluate(pages, figure, selection):
    n = 3 if figure in (33, 36) else 1
    for i in range(n):
        times, drops = [], []
        for start, lag, recorded in buildups(pages, i, n == 3):
            offsets = sample_lags(pages, i, lag, selection)
            times.extend(start + offsets)
            drops.extend(np.interp(offsets, lag, recorded))
        measured = np.array(drops)
        predicted = np.zeros_like(measured)
        for j, schedule in enumerate(SCHEDULE[:n]):
            starts, rates = np.array(schedule).T
            ages = np.array(times)[:, None] - starts
            xy = derivative(pages, figure, i, j)
            # Interference curves are clipped at D=1e-7, well after their first
            # nodes. Approximate only the missing tiny contribution below clipping.
            step = unit_response(ages, xy, 1 if i == j else 7)
            predicted += step @ np.diff(rates, prepend=0)
        yield measured, measured - predicted


def summarize(pages, reader):
    cases, wells = [], []
    for fig in PANELS:
        plotted, pixel, fraction, shares = read_panel(reader, fig)
        for selection in ("buildup_template", "omit_switch", "alternate", "all_vertices"):
            pairs = list(evaluate(pages, fig, selection))
            d2 = np.array([d @ d for d, r in pairs])
            e2 = np.array([r @ r for d, r in pairs])
            rel = PHI * e2 / d2
            label = {"figure": f"3.{fig}", "sampling": selection}
            cases.append(
                dict(
                    **label,
                    plotted_pressure=plotted,
                    one_pixel_factor=pixel,
                    fraction_pressure=fraction,
                    estimated_total=plotted / fraction,
                    raw=PHI * sum(e2),
                    pooled=PHI * sum(e2) / sum(d2),
                    sum_per_well=sum(rel),
                    half_sum_per_well=0.5 * sum(rel),
                    implied_factor=plotted / sum(rel),
                )
            )
            if selection == "buildup_template":
                for i, (d, r) in enumerate(pairs):
                    wells.append(
                        dict(
                            **label,
                            well=i + 1,
                            sample_count=len(r),
                            drawdown_rms_psi=np.sqrt(d @ d / len(d)),
                            residual_rms_psi=np.sqrt(r @ r / len(r)),
                            residual_min_psi=min(r),
                            residual_max_psi=max(r),
                            plotted_pressure_share=shares[i],
                            per_well_share=rel[i] / sum(rel),
                            pooled_share=e2[i] / sum(e2),
                        )
                    )
    return cases, wells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != SHA256:
        parser.error("The plot coordinates require the original Imperial PDF. See the note.")
    reader = PdfReader(args.pdf)
    with pdfplumber.open(args.pdf, pages=[36, 39, 42, 64, 66, 69, 70, 71]) as pdf:
        cases, wells = summarize({p.page_number: p for p in pdf.pages}, reader)
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix, data in [("", cases), ("_wells", wells)]:
        with (args.out / f"thesis_pressure{suffix}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            for row in data:
                writer.writerow(
                    {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()}
                )


if __name__ == "__main__":
    main()
