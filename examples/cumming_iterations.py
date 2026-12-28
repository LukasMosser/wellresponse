"""Count accepted trust-region steps for both starting guesses on the thesis case.

Record the trajectory without changing the minimizer or stopping the solve.
No published derivative is needed to run this comparison.
"""

import argparse
from pathlib import Path

import numpy as np
import pdfplumber
from scipy.optimize import brentq

from wellresponse import averaged_step

if __package__:
    from .cumming_reproduction import OUT, PDF, observations, reconstruct, write_csv
else:
    from cumming_reproduction import OUT, PDF, observations, reconstruct, write_csv


def trajectory(inputs, initial):
    history = []

    def save(curves, costs):
        history.append((curves[2, 0].copy(), costs))

    result = reconstruct(*inputs, initial=initial, on_iteration=save)
    grid = result.grid_for(2, 0)
    power = result.power[2, 0]
    np.testing.assert_array_equal(result.log_derivative[2, 0], history[-1][0])
    start_norm = previous = np.sqrt(sum(history[0][1].values()))
    for update, (z, costs) in enumerate(history):

        def residual(hour, nodes=z):
            return 1000 * averaged_step(hour, grid, nodes, 0.0, power=power) - 1.0

        hour = brentq(residual, 0, 13200) if residual(13200) >= 0 else None
        objective = sum(costs.values())
        norm = np.sqrt(objective)
        yield {
            "initial": initial or "previous",
            "update": update,
            "hour_1psi": hour,
            "log_D_1h": z[0],
            "objective": objective,
            "norm_drop_over_initial": (previous - norm) / start_norm if update else None,
            "pressure_fraction": costs["pressure"] / objective,
            **costs,
        }
        previous = norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with pdfplumber.open(args.pdf, pages=[64, 70, 71]) as doc:
        measurements = observations({p.page_number: p for p in doc.pages})
    rows = []
    for seed in ("plateau", None):
        trace = list(trajectory(measurements, seed))
        rows.extend(trace)
        print(trace[-1]["initial"], "accepted updates", len(trace) - 1)
        for point in (trace[0], *trace[50:51], trace[-1]):
            print(point["update"], point["hour_1psi"], point["objective"])
    write_csv(args.out / "cumming_iterations.csv", rows)


if __name__ == "__main__":
    main()
