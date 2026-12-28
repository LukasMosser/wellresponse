"""Read Razminia's convergence panels and test single-well curvature scales.

The inverse solver is never called. Only scalar diagnostics leave memory.
See docs/cumming-calibration.md for figure numbers and interpretation.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pdfplumber
from pypdf import PdfReader
from scipy.optimize import minimize_scalar

if __package__:
    from .thesis_pressure import PANELS, ROOT, SHA256, derivative
else:
    from thesis_pressure import PANELS, ROOT, SHA256, derivative


# Use the same page and axis landmarks as thesis_pressure, plus Fig. 3.35.
CHARTS = {**PANELS, 35: (67, 517, 459, 2, 890, 500, 589, 739)}
# Figure -> (initial x, approximate initial red y, blue y at start and end,
# yellow y at start and end). Coordinates are pixel search windows, not values.
# Missing traces fall below the visible panel.
TRACES = {
    4: (517, 391, 519, 511, None, None),
    6: (517, 382, None, 556, None, None),
    7: (550, 403, 535, 525, None, None),
    33: (535, 386, 563, None, None, None),
    35: (539, 405, 512, 527, 436, None),
    36: (536, 403, 492, 513, 434, 540),
}


def panel(reader, figure):
    page, axis, zero, step, x_end, red_end, top, bottom = CHARTS[figure]
    x0, red0, blue0, blue_end, yellow0, yellow_end = TRACES[figure]
    rgb = np.asarray(reader.pages[page - 1].images[0].image.convert("RGB"), dtype=float)
    black = np.flatnonzero(rgb[365 : top - 1, axis - 3].mean(axis=1) < 175) + 365
    ticks = np.array([a.mean() for a in np.split(black, np.flatnonzero(np.diff(black) > 1) + 1)])
    decades = step * (np.arange(len(ticks)) - np.argmin(abs(ticks - zero)))
    scale, origin = np.polyfit(decades, ticks, 1)
    if np.max(abs(ticks - origin - scale * decades)) > 1:
        raise ValueError("Unexpected axis calibration")

    def cost(y, channel, col, half_width):
        if y is None:
            return None
        rows = y + np.arange(-3, 4)
        r, g, b = rgb[rows, col - half_width : col + half_width + 1].mean(axis=1).T
        # Channel differences reject the gray grid and the black total.
        contrast = {"red": r - g, "blue": b - r, "yellow": g - b}[channel]
        center = np.average(rows, weights=np.maximum(contrast, 0))
        return 10 ** ((origin - center) / scale)

    for stage, col, yr, yb, yy in (
        ("first", x0, red0, blue0, yellow0),
        ("last", x_end, red_end, blue_end, yellow_end),
    ):
        # Use only the first column for the initial cost where the trace is steep.
        width = int(stage == "last")
        r, g, b = rgb[top:bottom, col].T
        red = (r - b > 70) & (g < 85)
        counts = np.histogram(r[red], bins=[0, 162, 212, 256])[0][::-1]
        shares = counts / counts.sum() if figure >= 33 else (1.0, None, None)
        yield {
            "figure": f"3.{figure}",
            "stage": stage,
            "pressure": cost(yr, "red", col, width),
            "blue": cost(yb, "blue", col, width),
            "constraint": cost(yy, "yellow", col, width),
            "pixel_factor": 10 ** (1 / scale),
            "pressure_fraction": red.mean(),
            "pressure_w1": shares[0],
            "pressure_w2": shares[1],
            "pressure_w3": shares[2],
        }


def single_well(pages, figure, blue):
    """Fit the 30 published nodes, varying only the final lag of the grid."""
    first = {4: 0.001, 6: 0.01, 7: 0.00001}[figure]
    x, y = derivative(pages, figure, 0, 0)  # log10 hours and log10 derivative

    def project(end):
        grid = np.linspace(np.log10(first), np.log10(end), 30)
        basis = np.column_stack([np.interp(x, grid, row) for row in np.eye(30)])
        z, _, rank, _ = np.linalg.lstsq(basis, y, rcond=None)
        if rank < 30:
            raise ValueError("Under-supported single-well grid")
        return np.sqrt(np.mean((basis @ z - y) ** 2)), grid, z

    fit = minimize_scalar(lambda end: project(end)[0], bounds=(13000, 13700), method="bounded")
    if not fit.success:
        raise RuntimeError(fit.message)
    rms, grid, z = project(fit.x)
    slopes = np.r_[1, np.diff(z) / np.diff(grid)]
    turns = np.diff(slopes)
    # The difference operator uses natural logarithms in both axes.
    operator = np.diff(np.eye(30), axis=0) / np.diff(grid[:, None] * np.log(10), axis=0)
    curvature = np.vstack([operator[0], np.diff(operator, axis=0)])
    frob2 = np.sum(curvature**2)
    candidates = {
        "slope": turns @ turns,
        "no_start": turns[1:] @ turns[1:],
        "angle": np.sum(np.diff(np.arctan(slopes)) ** 2),
        "frobenius": (turns @ turns) / frob2,
    }
    row = {
        "figure": f"3.{figure}",
        "first_h": first,
        "end_h": fit.x,
        "rms_log10": rms,
        "first_slope": slopes[1],
        "blue": blue,
        "frob_sq": frob2,
    }
    for name, value in candidates.items():
        row[name + "_sq"] = value
        row[name + "_multiplier"] = blue / (0.001 * value)
    return row


def write(file, rows):
    with file.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.7g}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != SHA256:
        parser.error("Expected the original Imperial PDF identified in docs/thesis-pressure.md")
    reader = PdfReader(args.pdf)
    chart = [row for fig in sorted(CHARTS) for row in panel(reader, fig)]
    final = {row["figure"]: row["blue"] for row in chart if row["stage"] == "last"}
    with pdfplumber.open(args.pdf, pages=[39, 42]) as pdf:
        pages = {page.page_number: page for page in pdf.pages}
        fits = [single_well(pages, i, final[f"3.{i}"]) for i in (4, 6, 7)]
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / "cumming_calibration.csv", fits)
    write(args.out / "cumming_start.csv", chart)


if __name__ == "__main__":
    main()
