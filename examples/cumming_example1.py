"""Synthetic forward experiment inspired by SPE 166458-PA and 195271-MS Example 1.

All pressures are synthetic. Sampling, skin and storage are assumptions.
See docs/cumming-example1.md for the discrepancies with the paper plots.
"""

from pathlib import Path

import numpy as np

from wellresponse.forward import ClosedRectangle, simulate

OUT = Path(__file__).resolve().parents[1] / "results"
SIZE = (10000, 20000)
WELLS = ((5000, 500), (5000, 10000), (500, 19500))  # ft from southwest corner
FLOW = ((0, 1000), (500, 1500), (750, 1250))  # hours, in well order
END = 2000
P0 = 5000.0


def models():
    """Return the [gauge][source] array of unit responses, in W1, W2, W3 order."""
    k, h, phi, ct, rw = 167.0, 30.0, 0.1, 3e-6, 0.3
    mu, B = 1.0, 1.0
    storage, skin = 0.001, 0.0  # RB/psi and dimensionless, assumed for all three wells
    alpha = 0.0002637 * k / (phi * mu * ct)
    scale = 141.2 * mu * B / (k * h)
    cd = 24 * storage * scale * alpha / (B * rw**2)
    return [
        [
            ClosedRectangle(
                SIZE, src, rec, rw, alpha, scale, cd if i == j else 0.0, skin if i == j else 0.0
            )
            for j, src in enumerate(WELLS)
        ]
        for i, rec in enumerate(WELLS)
    ]


def schedule():
    """Rate levels in STB/day, positive for production. Shut-ins are exact."""
    starts = np.unique(FLOW)
    active = [(starts >= on) & (starts < off) for on, off in FLOW]
    return starts, 1000.0 * np.column_stack(active)


def experiment():
    """Return hours, absolute psia with missing readings, rate starts and levels."""
    starts, q = schedule()
    # An invented grid matching the published counts. Each local period,
    # including initial observation with no production, gets 38 extra samples.
    coarse = np.arange(10, END + 1, 10)
    early = np.geomspace(0.001, 5.0, 38)
    times = np.unique(np.r_[coarse, (starts[:, None] + early).ravel()])
    pressure = simulate(times, starts, q, models(), p0=P0)
    for j, (on, off) in enumerate(FLOW):
        local = np.unique([0, on, off])
        observed = np.r_[coarse, (local[:, None] + early).ravel()]
        pressure[~np.isin(times, observed), j] = np.nan
    return times, pressure, starts, q


def main():
    OUT.mkdir(exist_ok=True)
    t, p, s, q = experiment()
    for name, header, time, data in (
        ("schedule", "hour,q1_stbd,q2_stbd,q3_stbd", s, q),
        ("pressure", "hour,p1_psia,p2_psia,p3_psia", t, p),
    ):
        np.savetxt(
            OUT / f"cumming_example1_{name}.csv",
            np.column_stack([time, data]),
            delimiter=",",
            header=header,
            comments="",
            fmt="%.13g",
        )
    print(f"{len(t)} distinct hours, {np.isfinite(p).sum(axis=0)} synthetic readings per well")


if __name__ == "__main__":
    main()
