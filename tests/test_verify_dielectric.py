"""Offline controls for the verification harness; no simulated-device claims."""

import cmath
import json
import math

import pytest

from footonics.fdtd.scattering import discrete_kx
from footonics.fdtd.verify_dielectric import CASES, _evaluate, main, prepare


@pytest.mark.parametrize("case", tuple(CASES.values()), ids=lambda c:c.name)
def test_refinement_keeps_physical_geometry(case):
    plans = [prepare(case, cpw, 60, 20) for cpw in (16,32,64)]
    previous = None
    for plan in plans:
        g = plan.grid
        assert plan.window_steps*g.dt*case.frequency_hz == pytest.approx(20)
        assert plan.settle_steps*g.dt*case.frequency_hz == pytest.approx(60)
        assert g.dx*plan.source_index < g.dx*plan.left_index < case.entrance_m
        assert case.exit_m < g.dx*plan.near_index < g.dx*plan.far_index
        # A buffer between monitor/source/device and all PML strips.
        assert plan.pml_cells+1 < plan.source_index
        assert plan.far_index < g.nx-plan.pml_cells-1
        assert case.ky*g.ny*g.dy == pytest.approx(0 if case.ky == 0 else 2*math.pi)
        samples = case.material().sample(g, case.mode, edge_sampling="pml")
        for array in samples.values():
            assert array[0,0] == case.n_incident**2
            assert array[-1,0] == case.n_exit**2
        if previous is not None:
            assert g.nx == previous.grid.nx*2
            assert g.ny == previous.grid.ny*2
            assert g.dx == pytest.approx(previous.grid.dx/2)
            assert g.dy == pytest.approx(previous.grid.dy/2)
            assert g.dt == pytest.approx(previous.grid.dt/2)
            for name in ("pml_cells","source_index","left_index","near_index","far_index"):
                assert getattr(plan,name) == 2*getattr(previous,name)
        previous = plan


@pytest.mark.parametrize("name", ["normal-s","brewster-p","tir-s","slab-high-p"])
def test_synthetic_calibrated_phasors_round_trip(name):
    """Known analytic reference injected at monitor planes, not a solver run."""
    case = CASES[name]
    layout = prepare(case, 16, 60, 20)
    reference = case.analytic_reference()
    kx_in = discrete_kx(layout.grid, case.frequency_hz, case.ky, case.n_incident)
    kx_out = discrete_kx(layout.grid, case.frequency_hz, case.ky, case.n_exit)
    distance_in = case.entrance_m-layout.left_index*layout.grid.dx
    distance_out = layout.near_index*layout.grid.dx-case.exit_m
    # The incident amplitude is one at entrance, not at monitor.
    inc = cmath.exp(-1j*kx_in*distance_in)
    refl = reference.reflection*cmath.exp(1j*kx_in*distance_in)
    trans = reference.transmission*cmath.exp(1j*kx_out*distance_out)
    baseline = .002j
    reference_windows = {
        "left": {"forward_e": inc, "backward_e": baseline,
                 "forward_power": 2.0, "backward_power": 2.0*abs(baseline)**2},
    }
    device_windows = {
        "left": {"forward_e": inc, "backward_e": refl+baseline},
        "near": {"forward_e": trans, "raw_e": trans},
        "far": {"raw_power": 2*reference.transmittance,
                "net_power": 2*reference.transmittance},
    }
    measured, diagnostics = _evaluate(case, layout, reference_windows, device_windows)
    assert measured.reflection == pytest.approx(reference.reflection)
    assert measured.transmission == pytest.approx(reference.transmission)
    assert measured.reflectance == pytest.approx(reference.reflectance)
    assert measured.transmittance == pytest.approx(reference.transmittance)
    assert diagnostics["calibration_passed"]
    assert diagnostics["reference_errors"]["passes_single_grid"]
    assert diagnostics["evanescent_exit"] == name.startswith("tir")


def test_prepare_cli_writes_no_results(capsys):
    assert main(["--case","tir-p","--cells-per-lambda0","16",
                 "--settle-cycles","60","--measure-cycles","20","--prepare-only"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "prepared_not_measured"
    assert "windows" not in result
    assert result["kx_exit_rad_per_m"][1] > 0
    assert result["expected"]["transmittance"] == 0
    assert result["layout"]["approx_cell_updates"] > 0


@pytest.mark.parametrize("name", ["normal-s", "tir-p"])
def test_source_pml_monitor_adapter_two_steps(name):
    """Tiny real-component contract smoke, not a propagation/scattering result."""
    from footonics.fdtd.verify_dielectric import _build_run
    from footonics.measurements import PlaneMonitor
    case = CASES[name]
    layout = prepare(case, 16, 1, 1)
    solver, pml, source = _build_run(case, layout, homogeneous=False)
    monitor = PlaneMonitor(solver, layout.near_index, epsilon_r=case.n_exit**2)
    state = pml.initial_state()
    for _ in range(2):
        before = state
        hc, ec = source.corrections(before)
        state = pml.step(before, magnetic_correction=hc, electric_correction=ec)
        monitor.record(before, state)
    raw = monitor.raw_spectrum([case.frequency_hz], transverse_k=case.ky)
    # No light has travelled to the far-side monitor in just two timesteps.
    assert raw.tangential_e_v_m[0] == 0
    assert raw.collocated_power_w_m[0] == 0
    assert state.step_index == 2
