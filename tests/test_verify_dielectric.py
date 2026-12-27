"""Offline controls for the verification harness; no simulated-device claims."""

import cmath
import json
import math
from types import SimpleNamespace

import numpy as np

import pytest

from footonics.fdtd import C0, EPSILON0, MU0, Grid2D, Yee2D, YeeState
from footonics.fdtd.scattering import discrete_kx
from footonics.fdtd.verify_dielectric import CASES, _collocated_power_factor, _evaluate, main, prepare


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
    # Construct raw and modal powers separately from the independent
    # staggered averaging cosine factors, retaining the same physics.
    temporal = math.cos(math.pi*case.frequency_hz*layout.grid.dt)
    cin = math.cos(kx_in.real*layout.grid.dx/2)*temporal
    cout = (None if kx_out.imag else
            math.cos(kx_out.real*layout.grid.dx/2)*temporal)
    p_raw = 2*cin*reference.transmittance
    reference_windows = {
        "left": {"forward_e": inc, "backward_e": baseline,
                 "forward_power": 2.0, "backward_power": 2.0*abs(baseline)**2,
                 "raw_power": 2*cin*(1-abs(baseline)**2)},
    }
    device_windows = {
        "left": {"forward_e": inc, "backward_e": refl+baseline},
        "near": {"forward_e": trans, "raw_e": trans},
        "far": {"raw_power": p_raw,
                "net_power": (None if cout is None else p_raw/cout)},
    }
    measured, diagnostics = _evaluate(case, layout, reference_windows, device_windows)
    assert measured.reflection == pytest.approx(reference.reflection)
    assert measured.transmission == pytest.approx(reference.transmission)
    assert measured.reflectance == pytest.approx(reference.reflectance)
    assert measured.transmittance == pytest.approx(reference.transmittance)
    assert diagnostics["calibration_passed"]
    assert diagnostics["reference_errors"]["passes_single_grid"]
    assert diagnostics["evanescent_exit"] == name.startswith("tir")
    assert diagnostics["collocation_power_factors"]["incident"] == pytest.approx(cin)
    if cout is None:
        assert diagnostics["modal_power_diagnostic"]["transmittance"] is None
    else:
        assert diagnostics["modal_power_diagnostic"]["transmittance"] == pytest.approx(
            reference.transmittance*cin/cout)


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


@pytest.mark.parametrize("mode,n,ky_mode", [
    ("TM_z",1.0,0),("TM_z",1.5,1),("TE_z",1.0,1),("TE_z",1.5,0),
])
def test_independent_staggered_power_factor(mode,n,ky_mode):
    """Directly sample analytic two-way harmonics on staggered E/H positions."""
    from footonics.measurements import PlaneMonitor
    dx=dy=1e-7
    dt=.5*dx/C0
    g=Grid2D(8,6,dx,dy,dt)
    f=1/(12*dt)
    omega=2*math.pi*f
    ky=2*math.pi*ky_mode/(g.ny*dy)
    # Independent rectangular-grid Yee dispersion for dx=dy, S=.5.
    sin_half_x=math.sqrt((2*n*math.sin(math.pi/12))**2-math.sin(ky*dy/2)**2)
    kx=2*math.asin(sin_half_x)/dx
    omega_eff=2*math.sin(math.pi/12)/dt
    kx_eff=2*sin_half_x/dx
    Y=(kx_eff/(MU0*omega_eff) if mode=="TM_z" else
       EPSILON0*n*n*omega_eff/kx_eff)
    A,B=1+.3j,.2-.1j
    solver=Yee2D(g,mode,n*n)
    monitor=PlaneMonitor(solver,3,epsilon_r=n*n)
    x=np.arange(g.nx)[:,None]*dx
    y=(np.arange(g.ny)[None,:]+(.5 if mode=="TE_z" else 0))*dy
    E=A*np.exp(1j*kx*x)+B*np.exp(-1j*kx*x)
    H=Y*(A*np.exp(1j*kx*(x+dx/2))-B*np.exp(-1j*kx*(x+dx/2)))
    def state(step):
        e=np.real(E*np.exp(1j*ky*y-1j*omega*step*dt))
        h=np.real(H*np.exp(1j*ky*y-1j*omega*(step-.5)*dt))
        if mode=="TM_z":
            fields={"Ez":e,"Hy":-h,"Hx":np.zeros_like(e)}
        else:
            fields={"Ey":e,"Hz":h,"Ex":np.zeros_like(e)}
        return YeeState(fields,step)
    for step in range(12):
        monitor.record(state(step),state(step+1))
    data=monitor.spectrum([f],transverse_k=ky)
    # Raw discrete collocated flux from the four separately sampled H values:
    # averaging x neighbors yields sqrt(1-sin^2(kx*dx/2)); averaging times
    # gives cos(pi/12). The E/H cross interference terms are imaginary.
    factor=math.sqrt(1-sin_half_x**2)*math.cos(math.pi/12)
    modal=.5*g.ny*dy*Y*(abs(A)**2-abs(B)**2)
    assert _collocated_power_factor(g,f,complex(kx)) == pytest.approx(factor)
    assert data.net_power_w_m[0] == pytest.approx(modal,rel=1e-12)
    assert data.collocated_power_w_m[0] == pytest.approx(factor*modal,rel=1e-12)


def test_run_lifecycle_uses_resolved_grid_and_two_contiguous_windows(monkeypatch):
    """Regression for a runner-only NameError found by the cloud pilot."""
    from footonics.fdtd import verify_dielectric as runner
    from footonics import measurements
    case=CASES["normal-s"]
    layout=prepare(case,16,1,1)
    class FakePML:
        def initial_state(self):
            return SimpleNamespace(step_index=0)
        def step(self,state,**kwargs):
            return SimpleNamespace(step_index=state.step_index+1)
    source=SimpleNamespace(corrections=lambda state: ({},{}))
    solver=object()
    monkeypatch.setattr(runner,"_build_run",lambda *args,**kwargs: (solver,FakePML(),source))
    class FakeMonitor:
        def __init__(self,*args,**kwargs):
            self.steps=[]
        def record(self,before,after):
            assert after.step_index==before.step_index+1
            self.steps.append(before.step_index)
    monkeypatch.setattr(measurements,"PlaneMonitor",FakeMonitor)
    def extract(monitors,received_case,grid):
        assert grid is layout.grid
        assert received_case is case
        assert set(monitors)=={"left","near","far"}
        return monitors["left"].steps
    monkeypatch.setattr(runner,"_extract",extract)
    windows=runner._run(case,layout,homogeneous=False)
    assert windows[0]==list(range(layout.settle_steps,
                                  layout.settle_steps+layout.window_steps))
    assert windows[1]==list(range(layout.settle_steps+layout.window_steps,
                                  layout.settle_steps+2*layout.window_steps))


def test_wider_pml_reproduces_peak_preserved_control_geometry():
    from dataclasses import replace
    case=CASES["brewster-p"]
    wide=replace(case,pml_wavelengths=4)
    assert wide.pml_target == pytest.approx(1e-20,rel=1e-14,abs=0)
    assert case.pml_target == pytest.approx(1e-10,rel=1e-14,abs=0)
    for cpw in (16,32,64):
        a=prepare(case,cpw,240,40)
        b=prepare(wide,cpw,240,40)
        assert b.grid.dx==a.grid.dx and b.grid.dy==a.grid.dy and b.grid.dt==a.grid.dt
        assert b.grid.nx==a.grid.nx+4*cpw
        assert b.grid.ny==a.grid.ny
        assert b.pml_cells==2*a.pml_cells
        for name in ("source_index","left_index","near_index","far_index"):
            assert getattr(b,name)==getattr(a,name)+2*cpw
        assert b.settle_steps==a.settle_steps and b.window_steps==a.window_steps
        assert wide.entrance_m-case.entrance_m==pytest.approx(a.pml_cells*a.grid.dx)
        assert wide.exit_m-case.exit_m==pytest.approx(wide.entrance_m-case.entrance_m)
        assert wide.analytic_reference()==case.analytic_reference()
        # Nominal peak damping proportional to -ln(target)/physical L.
        assert -math.log(wide.pml_target)/(b.pml_cells*b.grid.dx)==pytest.approx(
            -math.log(case.pml_target)/(a.pml_cells*a.grid.dx))
