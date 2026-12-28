"""Compare the published equations with the earlier three-well fit.

Run from the project root. Only scoring reads the recovered response in
Fig. 3.37. Versions and assumptions are recorded in docs/cumming-papers.md.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from wellresponse import averaged_step

if __package__:
    from .cumming_reproduction import (
        OUT,
        PDF,
        compare,
        inputs,
        models,
        read_paths,
        reconstruct,
        score,
        write_csv,
    )
else:
    from cumming_reproduction import (
        OUT,
        PDF,
        compare,
        inputs,
        models,
        read_paths,
        reconstruct,
        score,
        write_csv,
    )


def variants():
    # Change one item at a time through 'scaled'. Keep the old effective
    # curvature coefficients fixed to avoid calibrating on the answer.
    line = {"initial": "line_source"}
    gap = dict(line, pressure_target=1.0)
    shape = {"late_mode": "terminal", "constraint_scaling": "cumming"}
    scaled = dict(gap, shape=shape)
    return {
        "v05": {},
        "line_only": line,
        "gap": gap,
        "terminal": dict(gap, shape={"late_mode": "terminal"}),
        "scaled": scaled,
        "reference": dict(scaled, shape=dict(shape, late_mode="reference")),
        "target5": dict(scaled, pressure_target=5.0),
        "target_minus1": dict(scaled, pressure_target=-1.0),
        "flat_gap": dict(scaled, initial="plateau"),
        "delay_2x": dict(scaled, line_source_time=40.0),
        "weaker_shape": dict(scaled, shape=dict(shape, weight=0.0001)),
        "no_slope_bounds": dict(scaled, shape=dict(shape, slopes=False)),
        "relaxed_late": dict(scaled, shape=dict(shape, late_epsilon=0.001)),
        "frobenius": dict(scaled, a=0.001, b=0.02, curvature="normalized_slope"),
        "raw": dict(scaled, a=0.001, b=0.02),
    }


def trace_rows(result, log, case):
    grid = result.grid_for(2, 0)
    for update, (z, terms) in enumerate(log):

        def level(hour, curve=z):
            return 1000 * averaged_step(hour, grid, curve, 0.0, power=20.0) - 1.0

        hour = brentq(level, 0, 13200) if level(13200) >= 0 else None
        yield dict(
            case=case,
            update=update,
            hour_1psi=hour,
            log_D_1h=z[0],
            objective=sum(terms.values()),
            **terms,
        )


def run(label, data, case, options, paths, knots, pairs, trace):
    t, p, s, q = data
    log = []

    def record(z, terms):
        log.append((z[2, 0], terms))

    result = reconstruct(t, p, s, q, on_iteration=record, **options)
    simulator = None if label == "thesis" else models()[2][0]
    row = compare(result, t, p, paths["13"], simulator)
    first = log[0][1]
    if label == "thesis" and case in ("scaled", "flat_gap", "reference", "frobenius", "v05"):
        trace.extend(trace_rows(result, log, case))
    row.update(
        pressure_gap_squared=result.pressure_divisor if "pressure_target" in options else None,
        gamma=result.constraint_weight,
        slope_rows=result.constraint_rows[0],
        value_rows=result.constraint_rows[1],
        initial_pressure=first["pressure"],
        initial_curvature=first["curvature"],
        initial_shape=sum(first.get(k, 0.0) for k in ("slopes", "crossing", "late")),
        updates=len(log) - 1,
    )
    if case in ("scaled", "frobenius"):
        for i, j in zip(*np.triu_indices(3)):
            pair = f"{i + 1}{j + 1}"
            lag = np.geomspace(max(0.001, 10 ** paths[pair][0][0]), 13200.0, 201)
            pairs.append(
                dict(data=label, case=case, pair=pair, **score(result, paths[pair], lag, i, j))
            )
            for n, u in enumerate(result.grid_for(i, j)):
                knots.append(
                    {
                        "data": label,
                        "case": case,
                        "pair": pair,
                        "hour": u,
                        "initial": result.initial_derivative[i, j, n],
                        "derivative": result.derivative[i, j, n],
                        "pressure": result.unit_pressure[i, j, n],
                    }
                )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {pair: (x, y) for pair, style, _, x, y in read_paths(args.pdf) if style == "solid"}
    fits, knots, pairs, trace = [], [], [], []
    for label, data in inputs(args.pdf):
        for case, options in variants().items():
            if label != "thesis" and case not in ("scaled", "frobenius"):
                continue
            try:
                row = run(label, data, case, options, paths, knots, pairs, trace)
            except RuntimeError as exc:
                row = {"status": str(exc)}
            fits.append({"data": label, "case": case} | {"status": "ok"} | row)
            print(
                label,
                case,
                row.get("status", "ok"),
                row.get("hour_1psi"),
                row.get("pressure_pct"),
                row.get("derivative_pct"),
                row.get("pressure_fraction"),
                row.get("updates"),
                flush=True,
            )
    for suffix, rows in (("fits", fits), ("knots", knots), ("pairs", pairs), ("trace", trace)):
        write_csv(args.out / f"paper_{suffix}.csv", rows)


if __name__ == "__main__":
    main()
