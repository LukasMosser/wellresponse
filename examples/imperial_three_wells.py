"""Closed rectangle based on Razminia (2021), section 3.2.1.

The operating history is read from Fig. 3.32. Pressures here are new
synthetic data. See docs/three-wells.md for approximations and units.
"""

import itertools
from pathlib import Path

import numpy as np

from wellresponse.forward import ClosedRectangle, simulate

OUT = Path(__file__).resolve().parents[1] / "results"
WELLS = ((29000, 2000), (19000, 1300), (1000, 600))
SKINS = (2, 0, 5)
SIZE = (35000, 2500)
HISTORY = (
    ((0, 500), (550, 0), (600, 1000), (3000, 0), (3200, 750), (9000, 0), (9200, 1500), (13000, 0)),
    ((0, 0), (100, 1000), (3000, 0), (3100, 2000), (8000, 0), (8600, 1750), (13100, 0)),
    ((0, 1500), (2000, 0), (2200, 1000), (8000, 0), (8100, 1500), (13100, 0)),
)
END = (13400, 13300, 13200)


def models():
    k, h, phi, ct, rw, C = 200.0, 100.0, 0.2, 1e-5, 0.354, 0.01
    mu, B = 1.0, 1.0  # Assumed. Table 3.3 omits both.
    alpha = 0.0002637 * k / (phi * mu * ct)
    scale = 141.2 * mu * B / (k * h)
    cd = 24 * C * scale * alpha / (B * rw**2)
    return [
        [
            ClosedRectangle(
                SIZE, src, rec, rw, alpha, scale, cd if i == j else 0.0, SKINS[i] if i == j else 0.0
            )
            for j, src in enumerate(WELLS)
        ]
        for i, rec in enumerate(WELLS)
    ]


def schedule():
    starts = np.unique([u for well in HISTORY for u, _ in well])
    rates = []
    for data in HISTORY:
        s, q = np.asarray(data).T
        rates.append(q[np.searchsorted(s, starts, side="right") - 1])
    return starts, np.column_stack(rates)


def experiment():
    starts, q = schedule()
    edges = np.r_[starts, max(END)]
    # This logarithmic sampling grid is our own, with readings before
    # each change and extra density immediately afterwards.
    times = np.unique(
        np.r_[
            0.0,
            END,
            np.concatenate(
                [a + np.geomspace(0.001, b - a, 24) for a, b in itertools.pairwise(edges)]
            ),
        ]
    )
    pressure = simulate(times, starts, q, models(), p0=5000.0)
    pressure[times[:, None] > np.asarray(END)] = np.nan
    return times, pressure, starts, q


def main():
    OUT.mkdir(exist_ok=True)

    def save(name, header, values):
        np.savetxt(
            OUT / f"three_wells_{name}.csv",
            values,
            delimiter=",",
            header=header,
            comments="",
            fmt="%.13g",
        )

    t, p, s, q = experiment()
    save("schedule", "hour,q1_stbd,q2_stbd,q3_stbd", np.column_stack([s, q]))
    save("pressure", "hour,p1_psia,p2_psia,p3_psia", np.column_stack([t, p]))
    links = models()
    lag = np.unique(np.r_[np.geomspace(0.001, 1e5, 241), 7000.0, 10000.0])
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    print(f"{len(s)} rate intervals, {len(t)} sample times, {np.isfinite(p).sum()} gauge readings")
    for name, prefix in (("step", "P"), ("derivative", "D")):
        values = np.column_stack([getattr(links[i][j], name)(lag) for i, j in pairs])
        save(
            name,
            "hour," + ",".join(f"{prefix}{i + 1}{j + 1}" for i, j in pairs),
            np.column_stack([lag, values]),
        )
        if name == "derivative":
            for hours in [7000, 10000, 100000]:
                row = values[np.searchsorted(lag, hours)]
                print(f"{hours} hours", row, "D12/D22", row[3] / row[1])


if __name__ == "__main__":
    main()
