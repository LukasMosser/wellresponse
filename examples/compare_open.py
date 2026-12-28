"""Cross-check fixed-rate single-well fits against two external Python projects.

The README gives the pinned checkouts and protocol. No external code is
bundled or downloaded. Run from the source tree with the field extra (pandas).
"""

import argparse
import csv
import importlib.util
import sys
import warnings
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from wellresponse import SmoothingTrial, averaged_step, fit, forward
from wellresponse.forward import FAMILIES, make_case

ROOT = Path(__file__).resolve().parents[1]
N = 31
NU = 0.01
FIRST = 0.001
SCENARIOS = ("clean", "noisy", "noisy_free_p0")
# Reevaluate the same forward solution on the solver knots as well as
# on the finer, independent grid supplied by make_case.
PHYSICS = {
    "line_source": forward.LineSource,
    "finite_radius": forward.RadialWell,
    "storage_skin": forward.RadialWell,
    "sealing_fault": forward.PlaneBoundary,
    "parallel_faults": forward.ParallelFaults,
    "closed": forward.RadialFV,
    "constant_pressure": forward.RadialFV,
    "dual_porosity": forward.RadialWell,
    "uniform_fracture": forward.UniformFluxFracture,
    "bilinear_fracture": forward.BilinearFracture,
}


def load_file(name, path):
    """Load a pinned entry point without importing either GUI."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_solvers(pta_root, workbench_root):
    pta = load_file("pta_reference", pta_root / "src/welltest_pta/analysis/deconvolution.py")
    engine = workbench_root / "engine"
    load_file("workbench_reference", engine / "__init__.py")
    workbench = load_file("workbench_reference.deconv", engine / "deconv.py")
    return pta, workbench


@dataclass
class Response:
    """Expose each implementation's own step interpolation on positive lags."""

    name: str
    smoothing: float
    p0: float
    step: Callable
    fitted: np.ndarray
    status: str
    notes: tuple[str, ...] = ()
    path: tuple[SmoothingTrial, ...] = ()
    roughness: float | None = None


def reconvolve(model, t, starts, rates):
    p = np.full(t.shape, model.p0, dtype=float)
    for start, jump in zip(starts, np.diff(rates, prepend=0), strict=True):
        active = t > start
        p[active] -= jump * model.step(t[active] - start)
    return p


def our_fit(t, p, starts, rates, datum, grid, smoothness):
    result = fit(t, p, starts, rates, grid, p0=datum, smoothness=smoothness)

    def step(lag):
        return averaged_step(lag, result.grid, result.log_derivative, 0)

    return Response(
        "WellResponse",
        result.smoothness,
        result.p0,
        step,
        result.predicted,
        "success",
        result.warnings,
        result.smoothing_path,
        result.terms["regularization"] / result.smoothness,
    )


def pta_fit(pta, t, p, starts, rates, datum, grid):
    import pandas as pd

    # Pass raw observations without an event detector or a smoothing filter.
    event = SimpleNamespace(data=pd.DataFrame({"elapsed_hr": t, "p_smooth": p}))
    result = pta.deconvolve(
        [event],
        rate_history={"t_hr": starts, "q": rates},
        nu=NU,
        n_response_nodes=N,
        t_response_min=grid[0],
        t_response_max=grid[-1],
        p_initial=datum,
        fit_p_initial=datum is None,
    )

    def step(lag):
        return np.interp(np.log(lag), np.log(result.t), result.pu)

    return Response(
        "welltest-pta",
        NU,
        result.p_initial,
        step,
        result.fit_pressure,
        "success" if result.converged else "nonconvergence",
    )


def workbench_fit(wb, t, p, starts, rates, datum, grid, lam, *, linear):
    schedule = list(zip(starts, rates, strict=True))
    if linear:
        result = wb.deconvolve(schedule, t, p, pi=datum, n_bins=N - 1, lam=lam, t_min=grid[0])

        # g is cumulative drawdown at RIGHT edges. t holds the bin centers.
        def step(lag):
            return np.interp(np.log(lag), np.log(grid), np.r_[0, result["g"]])

        name, status = "Workbench linear", "unreported"
    else:
        result = wb.deconvolve_nonlinear(
            schedule, t, p, pi=datum, n_nodes=N, lam=lam, t_min=grid[0], max_nfev=300
        )

        def step(lag):
            return wb._g_eval(lag, np.log(result["t"]), np.log(result["deriv"]), result["g"][0])

        name = "Workbench nonlinear"
        status = "budget_reached" if result["nfev"] >= 300 else "unreported"
    return Response(name, lam, result["pi_est"], step, result["fit"], status)


def fit_all(pta, wb, t, p, starts, rates, datum):
    """Align the interior squared second-difference coefficient, then try defaults."""
    grid = np.geomspace(FIRST, t[-1], N)
    h = np.log(grid[-1] / grid[0]) / (N - 1)
    data = t, p, starts, rates, datum, grid
    yield "aligned", our_fit(*data, NU * h**2)
    yield "aligned", pta_fit(pta, *data)  # nu=0.01 is also this solver's default
    yield "aligned", workbench_fit(wb, *data, np.sqrt(NU / len(t)) / 0.0125, linear=False)
    yield "default", workbench_fit(wb, *data, 0.5, linear=True)
    yield "default", our_fit(*data, 1.0)
    yield "default", workbench_fit(wb, *data, 0.5, linear=False)
    yield "auto", our_fit(*data, "auto")


def error_pct(error, reference):
    return 100 * np.linalg.norm(error) / np.linalg.norm(reference)


def with_diagnostics(fits):
    """Associate warnings with the fit that produced them, including trial steps."""
    while True:
        with warnings.catch_warnings(record=True) as signals:
            warnings.simplefilter("always", RuntimeWarning)
            item = next(fits, None)
        if item is None:
            return
        setting, model = item
        messages = [str(signal.message) for signal in signals]
        yield setting, model, " | ".join(dict.fromkeys([*model.notes, *messages]))


def derivative_error(model, edges, truth):
    """Compare interval averages of dU/dln(t), independent of node labels."""
    width = np.diff(np.log(edges))
    inside = (edges[:-1] >= 0.5) & (edges[1:] <= edges[-1] / 2)
    derivative = (np.diff(truth) / width)[inside]
    estimated = (np.diff(model.step(edges)) / width)[inside]
    return error_pct(estimated - derivative, derivative)


def score(model, t, p, case, knots, at_knots):
    # An adapter that cannot reconstruct a solver's own fitted pressures
    # must not be used for an unseen rate schedule.
    reproduced = reconvolve(model, t, case.true_starts, case.true_rates)
    np.testing.assert_allclose(reproduced, model.fitted, rtol=0, atol=1e-8)
    vt = case.validation_t[1:]
    truth = case.validation_pressure[1:]
    predicted = reconvolve(model, vt, case.validation_starts, case.validation_rates)

    return {
        "train_rms": np.sqrt(np.mean((model.fitted - p) ** 2)),
        "test_pct": error_pct(predicted - truth, case.p0 - truth),
        "derivative_pct": derivative_error(model, case.lags, case.unit_pressure),
        "bin_derivative_pct": derivative_error(model, knots, at_knots),
        "p0_abs_error": abs(model.p0 - case.p0),
        "replay_max_abs": np.max(abs(reproduced - model.fitted)),
    }


def trials(pta, wb, seeds, paths):
    for family in FAMILIES:
        print(family, flush=True)
        for seed in range(31001, 31001 + seeds):
            # The generator separates pressure noise from rate noise. Keep
            # true rate levels and times even in the noisy pressure cases.
            case = make_case(family, "meter_noise", seed)
            knots = np.geomspace(FIRST, case.t[-1], N)
            simulator = PHYSICS[family](**case.parameters)
            np.testing.assert_allclose(simulator.step(case.lags), case.unit_pressure)
            at_knots = simulator.step(knots)
            for scenario in SCENARIOS:
                t = case.t[1:]  # Workbench omits time zero. Use the same mask everywhere.
                p = (case.true_pressure if scenario == "clean" else case.pressure)[1:]
                datum = None if scenario == "noisy_free_p0" else float(case.p0)
                fits = fit_all(pta, wb, t, p, case.true_starts, case.true_rates, datum)
                for setting, model, messages in with_diagnostics(fits):
                    key = {"family": family, "seed": seed, "scenario": scenario}
                    for point in model.path:
                        paths.append(
                            {
                                **key,
                                **asdict(point),
                                "selected": int(point.smoothness == model.smoothing),
                            }
                        )
                    scores = score(model, t, p, case, knots, at_knots)
                    if not np.isfinite(list(scores.values())).all():
                        raise ValueError(f"Non-finite scores for {family} {seed} {model.name}")
                    yield {
                        **key,
                        "solver": model.name,
                        "setting": setting,
                        "smoothing": model.smoothing,
                        "roughness": model.roughness,
                        "status": model.status,
                        "warnings": messages,
                        **scores,
                    }


def summary(rows):
    """One row per solver and smoothing choice, using the same cases in every cell."""
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["solver"], row["setting"]]
        key = row["family"], int(row["seed"]), row["scenario"]
        if key in group:
            raise ValueError(f"Duplicate result for {key}")
        group[key] = row
    keys = set(next(iter(groups.values())))
    if any(group.keys() != keys for group in groups.values()):
        raise ValueError("Unpaired cases across solvers")
    for (solver, setting), group in groups.items():

        def median(scenario, metric, records=group):
            values = [float(r[metric]) for r in records.values() if r["scenario"] == scenario]
            if not values or not np.isfinite(values).all():
                raise ValueError("Missing or non-finite scores")
            return np.median(values)

        scores = [median(s, "test_pct") for s in SCENARIOS]
        scores.extend([median("noisy", "bin_derivative_pct"), median("noisy", "derivative_pct")])
        yield "| " + " | ".join([solver, setting, *(f"{v:.3g}%" for v in scores)]) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pta", type=Path, help="welltest-pta checkout")
    parser.add_argument("--workbench", type=Path, help="Workbench checkout")
    parser.add_argument(
        "--summary-only", action="store_true", help="Read the CSV without external solvers"
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "results/open_comparison.csv")
    args = parser.parse_args()
    if args.summary_only:
        with args.out.open(newline="") as file:
            print(*summary(csv.DictReader(file)), sep="\n")
        return
    if not args.pta or not args.workbench:
        parser.error("Provide --pta and --workbench, or use --summary-only")
    if args.seeds <= 0:
        parser.error("--seeds must be positive")
    paths = []
    rows = list(trials(*load_solvers(args.pta, args.workbench), args.seeds, paths))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((args.out, rows), (args.out.with_name(args.out.stem + "_gcv.csv"), paths)):
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(len(rows), "fits saved to", args.out)
    print(*summary(rows), sep="\n")


if __name__ == "__main__":
    main()
