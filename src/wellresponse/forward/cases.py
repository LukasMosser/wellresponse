"""Repeatable dimensionless synthetic experiments, independent of estimation."""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analytic import LineSource, ParallelFaults, PlaneBoundary, UniformFluxFracture
from .history import simulate
from .laplace import BilinearFracture, RadialWell
from .radial import RadialFV

FAMILIES = (
    "line_source",
    "finite_radius",
    "storage_skin",
    "sealing_fault",
    "parallel_faults",
    "closed",
    "constant_pressure",
    "dual_porosity",
    "uniform_fracture",
    "bilinear_fracture",
)
SCENARIOS = ("clean", "meter_noise", "missing", "clock", "drift")


@dataclass
class Case:
    """Training input, known truth and a distinct experiment from equilibrium."""

    family: str
    scenario: str
    seed: int
    parameters: dict
    p0: float
    t: np.ndarray
    pressure: np.ndarray
    starts: np.ndarray
    rates: np.ndarray
    sigma_p: float
    sigma_q: float
    true_pressure: np.ndarray
    true_starts: np.ndarray
    true_rates: np.ndarray
    validation_t: np.ndarray
    validation_pressure: np.ndarray
    validation_starts: np.ndarray
    validation_rates: np.ndarray
    lags: np.ndarray
    unit_pressure: np.ndarray
    derivative: np.ndarray

    def export(self, directory):
        """Write solver inputs separately from answers. Destination must be new."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        answers = directory / "answers"
        answers.mkdir()

        def save(file, header, *cols):
            np.savetxt(
                file, np.column_stack(cols), delimiter=",", header=header, comments="", fmt="%.17g"
            )

        save(directory / "pressure.csv", "time,pressure", self.t, self.pressure)
        save(directory / "rates.csv", "start,rate", self.starts, self.rates)
        save(
            directory / "validation_rates.csv",
            "start,rate",
            self.validation_starts,
            self.validation_rates,
        )
        save(directory / "validation_times.csv", "time", self.validation_t)
        save(
            answers / "response.csv",
            "lag,step,derivative",
            self.lags,
            self.unit_pressure,
            self.derivative,
        )
        save(answers / "clean_pressure.csv", "time,pressure", self.t, self.true_pressure)
        save(answers / "true_rates.csv", "start,rate", self.true_starts, self.true_rates)
        save(
            answers / "validation_pressure.csv",
            "time,pressure",
            self.validation_t,
            self.validation_pressure,
        )
        meta = {
            "family": self.family,
            "scenario": self.scenario,
            "seed": self.seed,
            "parameters": self.parameters,
            "p0": self.p0,
            "pressure_noise_scale": self.sigma_p,
            "rate_noise_scale": self.sigma_q,
        }
        (answers / "case.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


def _model(family, rng):
    def loguniform(low, high):
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    if family == "line_source":
        return LineSource, {"radius": loguniform(0.5, 1.5)}
    if family == "finite_radius":
        return RadialWell, {"storage": 0.0, "skin": 0.0}
    if family == "storage_skin":
        return RadialWell, {"storage": loguniform(0.15, 8.0), "skin": rng.uniform(0.3, 6.0)}
    if family == "sealing_fault":
        return PlaneBoundary, {"distance": loguniform(6.0, 26.0)}
    if family == "parallel_faults":
        return ParallelFaults, {"left": loguniform(4.0, 16.0), "right": loguniform(7.0, 24.0)}
    if family in ("closed", "constant_pressure"):
        return RadialFV, {
            "outer_radius": loguniform(18.0, 60.0),
            "boundary": family,
            "storage": loguniform(0.2, 3.0),
            "skin": rng.uniform(0.3, 3.0),
            "cells": 112,
        }
    if family == "dual_porosity":
        return RadialWell, {
            "omega": loguniform(0.02, 0.15),
            "exchange": loguniform(0.001, 0.008),
            "storage": 0.05,
            "skin": 0.25,
        }
    if family == "uniform_fracture":
        return UniformFluxFracture, {"half_length": loguniform(1.0, 5.0)}
    if family == "bilinear_fracture":
        return BilinearFracture, {"conductivity": loguniform(0.25, 3.0)}
    raise ValueError(f"unknown family {family}")


def _schedule(rng, end, pattern, n):
    duration = rng.uniform(0.6, 1.4, len(pattern))
    edges = np.r_[0.0, np.cumsum(duration)]
    edges = end * (edges / edges[-1])
    q = rng.uniform(0.65, 2.2, len(pattern)) * pattern
    t = np.concatenate(
        [a + np.geomspace(0.01, 0.98 * (b - a), n) for a, b in itertools.pairwise(edges)]
    )
    return edges[:-1], q, np.r_[0.0, t, end]


def make_case(family="storage_skin", scenario="meter_noise", seed=0):
    """Generate a reproducible case. Varying only scenario preserves the physics.

    Non-clean cases use a 0.1% RMS pressure noise scale and 2% RMS
    flowing-rate scale. The first flowing level is a calibrated anchor.
    """
    if family not in FAMILIES or scenario not in SCENARIOS:
        raise ValueError(f"unknown family or scenario, choose from {FAMILIES} and {SCENARIOS}")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    streams = np.random.SeedSequence([int(seed), FAMILIES.index(family)]).spawn(4)
    model_rng, flow, noise, stress = map(np.random.default_rng, streams)
    builder, params = _model(family, model_rng)
    model = builder(**params)
    p0 = float(flow.uniform(240.0, 370.0))
    end = float(flow.uniform(4500.0, 9500.0))
    starts, q, t = _schedule(flow, end, [1, 0, 1, 1, 0, 1, 0, 1, 0], 24)
    sv, qv, tv = _schedule(flow, end, [1, 1, 0, 1, 0, 1], 21)
    clean = simulate(t, starts, q, model, p0=p0)
    target = simulate(tv, sv, qv, model, p0=p0)
    sigma_p = 0.001 * np.sqrt(np.mean((p0 - clean) ** 2))
    sigma_q = 0.02 * np.sqrt(np.mean(q[q != 0] ** 2))
    pressure = clean.copy()
    measured = q.copy()
    event = starts.copy()
    if scenario != "clean":
        pressure += noise.normal(0, sigma_p, len(t))
        free = (q != 0) & (starts != 0)
        measured[free] += noise.normal(0, sigma_q, free.sum())
    if scenario == "missing":
        keep = stress.random(len(t)) >= 0.25
        a = stress.uniform(0.1, 0.8) * end
        keep &= ~((t > a) & (t < a + 0.10 * end))
        keep[[0, -1]] = True
        t, clean, pressure = t[keep], clean[keep], pressure[keep]
    elif scenario == "clock":
        event[1:] += stress.uniform(-0.5, 0.5, len(event) - 1)
    elif scenario == "drift":
        pressure += stress.choice([-1, 1]) * 10 * sigma_p * t / end
    lags = np.geomspace(0.01, end, 181)
    return Case(
        family,
        scenario,
        int(seed),
        params,
        p0,
        t,
        pressure,
        event,
        measured,
        float(sigma_p),
        float(sigma_q),
        clean,
        starts,
        q,
        tv,
        target,
        sv,
        qv,
        lags,
        model.step(lags),
        model.derivative(lags),
    )
