"""Independent model verification and superposition invariants."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import kv

from wellresponse import forward as fw

ROOT = Path(__file__).resolve().parents[1]


def test_simulator_never_imports_inverse_operators():
    for path in (ROOT / "src/wellresponse/forward").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level <= 1
                assert not (node.module or "").startswith("wellresponse")
            if isinstance(node, ast.Import):
                assert not any(item.name.startswith("wellresponse") for item in node.names)


def test_assignment_two_analytical_inverse_and_real_axis_weights():
    np.testing.assert_array_equal(fw.stehfest_weights(4), [-2, 26, -48, 24])
    u = np.geomspace(0.01, 1.0e4, 121)
    m = fw.LineSource()
    transform = lambda s: kv(0, np.sqrt(s)) / s
    p = fw.invert_laplace(transform, u)
    dp = fw.invert_laplace(transform, u, derivative=True)
    np.testing.assert_allclose(p, m.step(u), atol=4.0e-11, rtol=1.0e-11)
    np.testing.assert_allclose(dp, m.derivative(u), atol=6.0e-11, rtol=1.0e-11)
    est = fw.invert_laplace(transform, u, method="stehfest", order=10)
    assert max(abs(est - m.step(u))) < 2.0e-4
    assert fw.LineSource(radius=3).step(9.0) == pytest.approx(m.step(1.0))
    with pytest.raises(ValueError):
        fw.stehfest_weights(11)


def test_agarwal_type_curve_storage_skin_and_late_limit():
    # The original unscaled notebook transform is safe in this moderate range.
    for cd, skin in [(6620, 0.2), (662, 1.4), (66.2, 2.5), (0.662, 4.8), (6.62e-6, 10.6)]:
        s = np.geomspace(0.001, 10.0, 20)
        u = np.sqrt(s)
        term = kv(0, u) + skin * u * kv(1, u)
        np.testing.assert_allclose(
            fw.RadialWell(cd, skin).transform(s),
            term / (s * (u * kv(1, u) + s * cd * term)),
            rtol=1.0e-13,
        )
    well = fw.RadialWell(storage=100.0, skin=5.0)
    assert well.step(1.0e-5) == pytest.approx(1.0e-7, rel=1.0e-6)
    assert well.derivative(1.0e9) == pytest.approx(0.5, rel=1.0e-5)
    assert np.isfinite(fw.RadialWell(6.62e-6, 10.6).step(6.62e-7))
    assert fw.GringartenApproximation().step(1.0e4) == pytest.approx(
        0.5 * (np.log(1.0e8) + 0.80907), rel=0.004
    )
    with pytest.raises(ValueError):
        fw.GringartenApproximation().step(1.0e-8)


def test_sealing_fault_against_twenty_one_digitized_nodes():
    ref = np.genfromtxt(ROOT / "digitized/imperial/2001_nodes.csv", delimiter=",", names=True)
    model = fw.RadialWell(storage=100, skin=5, fault_distance=300)
    diff = model.derivative(ref["time"]) / ref["fig1_model"] - 1
    assert max(abs(diff)) < 0.008
    assert np.sqrt(np.mean(diff**2)) < 0.002


def test_large_complex_arguments_have_finite_early_time_limits():
    # Two early Talbot nodes for which unscaled K0 can return NaN.
    s = (np.array([683.70576177 + 3142.94466308j, 681.7017487 + 1492.7186127j]) / 600) ** 2
    isolated = fw.RadialWell(storage=100, skin=5)
    fault = fw.RadialWell(storage=100, skin=5, fault_distance=300)
    # The remote image is negligible, and a finite wing behaves as an infinite one.
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(fault.transform(s), isolated.transform(s), rtol=1e-14)
        high = s * 1.0e16
        expected = np.pi / (high * np.sqrt(2 * np.sqrt(high)))
        np.testing.assert_allclose(fw.BilinearFracture().transform(high), expected, rtol=1e-14)


def test_annular_solver_against_laplace_with_storage_and_skin():
    t = np.geomspace(0.01, 50, 80)
    fv = fw.RadialFV(outer_radius=180.0, boundary="closed", storage=1.0, skin=2.0, cells=256)
    ref = fw.RadialWell(storage=1.0, skin=2.0)
    np.testing.assert_allclose(fv.step(t), ref.step(t), rtol=3.0e-4)
    np.testing.assert_allclose(fv.derivative(t), ref.derivative(t), rtol=0.001)


def test_images_and_flow_regimes():
    seal = fw.PlaneBoundary(distance=12.0)
    const = fw.PlaneBoundary(12.0, "constant_pressure")
    np.testing.assert_allclose(seal.derivative(1.0e8), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(const.step(1.0e8), np.log(24), atol=1.0e-6)
    np.testing.assert_allclose(seal.step(3.0) + const.step(3.0), 2 * fw.LineSource().step(3.0))
    channel = fw.ParallelFaults(4.0, 10.0)
    times = np.geomspace(0.05, 1.0e5, 57)
    np.testing.assert_allclose(
        channel.step(times), fw.ParallelFaults(10.0, 4.0).step(times), rtol=1.0e-12
    )
    assert channel.derivative(1.0e5) / channel.derivative(1.0e4) == pytest.approx(
        np.sqrt(10.0), rel=0.001
    )
    dual = fw.RadialWell(omega=0.02, exchange=1.0e-5)
    assert dual.derivative(1.0e4) < 0.08
    assert dual.derivative(100) > 0.42 and dual.derivative(1.0e8) > 0.49


def test_fractures_against_spatial_integral_and_limiting_slopes():
    fracture = fw.UniformFluxFracture()
    for t in [0.01, 1.0, 30.0]:
        expected = quad(lambda x, t=t: fw.LineSource(radius=x).step(t), 0.0, 1.0, epsabs=1.0e-11)[0]
        assert fracture.step(t) == pytest.approx(expected, rel=1.0e-10)
    assert fracture.derivative(1.0e-6) / fracture.step(1.0e-6) == pytest.approx(0.5)
    finite = fw.BilinearFracture()
    assert finite.derivative(1.0e-8) / finite.step(1.0e-8) == pytest.approx(0.25, rel=1.0e-6)
    assert finite.derivative(1.0e8) / finite.step(1.0e8) == pytest.approx(0.5, rel=1.0e-4)


@pytest.mark.parametrize(
    "model",
    [
        fw.LineSource(),
        fw.RadialWell(1.0, 4.0),
        fw.RadialWell(omega=0.05, exchange=0.002),
        fw.BilinearFracture(),
        fw.UniformFluxFracture(),
        fw.PlaneBoundary(7.0),
        fw.PlaneBoundary(7.0, "constant_pressure"),
        fw.ParallelFaults(8.0, 12.0),
        fw.RadialFV(cells=64),
        fw.GringartenApproximation(),
    ],
)
def test_causal_log_derivative(model):
    t = np.geomspace(0.2, 1.0e3, 17)
    for fn in [model.step, model.derivative]:
        np.testing.assert_array_equal(fn([-1.0, 0.0]), [0.0, 0.0])
        assert np.shape(fn(0.3)) == ()
        assert fn(t[:, None]).shape == (len(t), 1)
    h = 2.0e-4 if not isinstance(model, fw.GringartenApproximation) else 0.003
    fd = (model.step(t * np.exp(h)) - model.step(t * np.exp(-h))) / (2 * h)
    np.testing.assert_allclose(model.derivative(t), fd, atol=3.0e-6, rtol=5.0e-5)


def test_direct_superposition_injection_shutins_and_no_leak():
    well = fw.LineSource()
    t = np.array([0.0, 0.25, 1.0, 1.25, 4.0])
    q = np.array([[1.0, 0.0], [0.0, -3.0], [2.0, 0.0]])
    links = [[well, None], [fw.LineSource(radius=2), well]]
    out = fw.simulate(t, [0.0, 1.0, 3.0], q, links, p0=[100.0, 90.0])
    np.testing.assert_allclose(
        out[:, 0], 100 - well.step(t) + well.step(t - 1) - 2 * well.step(t - 3)
    )
    np.testing.assert_allclose(
        out[:, 1],
        90
        - well.step(t / 4)
        + well.step((t - 1) / 4)
        - 2 * well.step((t - 3) / 4)
        + 3 * well.step(t - 1)
        - 3 * well.step(t - 3),
    )
    np.testing.assert_allclose(out[:, 0], fw.simulate(t, [0.0, 1.0, 3.0], q[:, 0], well, p0=100.0))
    np.testing.assert_allclose(
        out[:4], fw.simulate(t[:4], [0.0, 1.0], q[:2], links, p0=[100.0, 90.0])
    )
    with pytest.raises(ValueError):
        fw.simulate(t, [0.0, 0.0], [1.0, 2.0], well)
    with pytest.raises(ValueError):
        fw.simulate(t, [0.0, 1.0, 3.0], q, [[well]])


@pytest.mark.parametrize("family", fw.FAMILIES)
def test_forward_cases_reproducible_physics_under_paired_noise(family):
    a = fw.make_case(family, "clean", 42)
    b = fw.make_case(family, "meter_noise", 42)
    c = fw.make_case(family, "clock", 42)
    np.testing.assert_array_equal(a.pressure, b.true_pressure)
    np.testing.assert_array_equal(a.validation_pressure, b.validation_pressure)
    np.testing.assert_array_equal(b.pressure, c.pressure)
    assert np.any(b.starts != c.starts) and np.array_equal(b.rates, c.rates)
    assert a.rates[0] == b.rates[0]
    assert np.all(b.rates[a.rates == 0] == 0.0)
    assert np.all(np.diff(a.unit_pressure) >= -1.0e-10)
    assert np.all(a.derivative >= -1.0e-9)


def test_export_separates_fit_inputs_and_answers(tmp_path):
    out = tmp_path / "replay"
    case = fw.make_case("closed", "missing", 22003)
    case.export(out)
    assert json.loads((out / "answers/case.json").read_text())["seed"] == 22003
    assert (out / "pressure.csv").read_text().splitlines()[0] == "time,pressure"
    with pytest.raises(FileExistsError):
        case.export(out)
