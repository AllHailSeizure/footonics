"""Prepared fixed-geometry planar-interface/slab validation runs.

Run one case/resolution at a time only after source/monitor and PML
validation. Use --prepare-only to inspect the exact physical settings
and workload without tracing. Output directories must be new; raw
measurements and diagnostics stay outside Git. One result is not
convergence verification; compare all three fixed-geometry resolutions.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import time

from .materials import PlanarDielectric
from .scattering import (
    PlaneMeasurement, compare_reference, discrete_kx, reference_planes,
)
from .yee import C0, Grid2D, Yee2D

LAMBDA0_M = 1.55e-6
COURANT_FACTOR = 0.8
PML_POWER_TARGET = 1e-10
PML_GRADING_ORDER = 3
STEADY_ABS_TOL = 1e-3
INCIDENT_REL_TOL = 1e-3
BASELINE_REFLECTED_POWER_TOL = 1e-4


@dataclass(frozen=True)
class Case:
    name: str
    polarization: str
    n_incident: float
    n_exit: float
    theta_rad: float
    frequency_factor: float = 1.0
    n_layer: float | None = None
    brewster: bool = False
    pml_wavelengths: int = 2

    @property
    def frequency_hz(self):
        return self.frequency_factor*C0/LAMBDA0_M

    @property
    def mode(self):
        return "TM_z" if self.polarization == "s" else "TE_z"

    @property
    def ky(self):
        return (2*math.pi*self.frequency_hz/C0*self.n_incident
                * math.sin(self.theta_rad))

    @property
    def entrance_m(self):
        return (4+self.pml_wavelengths)*LAMBDA0_M

    @property
    def pml_target(self):
        # Hold peak damping when strip thickness changes. The
        # continuum normal round-trip target is squared for 2 -> 4 lambda0.
        return PML_POWER_TARGET**(self.pml_wavelengths/2)

    @property
    def exit_m(self):
        return self.entrance_m + (LAMBDA0_M if self.n_layer is not None else 0)

    def material(self):
        if self.n_layer is None:
            return PlanarDielectric((self.entrance_m,), (self.n_incident, self.n_exit))
        return PlanarDielectric((self.entrance_m, self.exit_m),
                                (self.n_incident, self.n_layer, self.n_exit))

    def analytic_reference(self):
        from footonics.reference.planar import fresnel, dielectric_slab
        if self.n_layer is None:
            return fresnel(self.n_incident, self.n_exit, self.theta_rad,
                           self.polarization)
        return dielectric_slab(
            self.n_incident, self.n_layer, self.n_exit, self.theta_rad,
            self.polarization, self.frequency_hz, self.exit_m-self.entrance_m,
        )


CASES = {
    case.name: case for case in (
        Case("normal-s", "s", 1, 1.5, 0),
        Case("normal-p", "p", 1, 1.5, 0),
        Case("oblique-s", "s", 1, 1.5, math.pi/4),
        Case("oblique-p", "p", 1, 1.5, math.pi/4),
        Case("brewster-p", "p", 1, 1.5, math.atan(1.5), brewster=True),
        Case("tir-s", "s", 1.5, 1, math.pi/4),
        Case("tir-p", "p", 1.5, 1, math.pi/4),
        Case("slab-low-s", "s", 1, 1, math.pi/6, .91, 1.5),
        Case("slab-low-p", "p", 1, 1, math.pi/6, .91, 1.5),
        Case("slab-high-s", "s", 1, 1, math.pi/6, 1.13, 1.5),
        Case("slab-high-p", "p", 1, 1, math.pi/6, 1.13, 1.5),
    )
}


@dataclass(frozen=True)
class Layout:
    grid: Grid2D
    pml_cells: int
    source_index: int
    left_index: int
    near_index: int
    far_index: int
    settle_steps: int
    window_steps: int
    cells_per_lambda0: int

    def metadata(self):
        data = asdict(self)
        data["physical_x_m"] = self.grid.nx*self.grid.dx
        data["physical_y_m"] = self.grid.ny*self.grid.dy
        data["pml_thickness_m"] = self.pml_cells*self.grid.dx
        data["approx_cell_updates"] = (
            2*(self.settle_steps+2*self.window_steps)*self.grid.nx*self.grid.ny
        )
        return data


def prepare(case: Case, cells_per_lambda0: int, settle_cycles: int,
            measure_cycles: int) -> Layout:
    """Same physical domain and geometry, exactly halved dx and dy."""
    cpw = cells_per_lambda0
    if case.pml_wavelengths not in (2, 4):
        raise ValueError("PML thickness must be 2 or 4 reference wavelengths")
    if cpw not in (16, 32, 64):
        raise ValueError("choose 16, 32 or 64 cells per reference wavelength")
    if any(isinstance(c, bool) or not isinstance(c, Integral) or c <= 0
           for c in (settle_cycles, measure_cycles)):
        raise ValueError("positive integer settling and measurement cycles required")
    # For oblique incidence fit exactly one transverse spatial period.
    # Choose base Ny once, then refine by powers of two, preserving Ly.
    ly = LAMBDA0_M if case.ky == 0 else 2*math.pi/abs(case.ky)
    refinement = cpw//16
    base_ny = math.ceil(ly/(LAMBDA0_M/16))
    ny = base_ny*refinement
    dx, dy = LAMBDA0_M/cpw, ly/ny
    # Round the *base* temporal sampling UP to an integer number of
    # timesteps per tone period. Then halve dt on refinement. This keeps
    # the Courant factor <= 0.8 and makes each rectangular-window Fourier
    # record contain exact full cycles (also for ky=0 real tones).
    dt_upper_base = COURANT_FACTOR/(C0*math.hypot(16/LAMBDA0_M, base_ny/ly))
    steps_per_period = math.ceil(1/(case.frequency_hz*dt_upper_base))*refinement
    dt = 1/(case.frequency_hz*steps_per_period)
    grid = Grid2D((9+2*case.pml_wavelengths)*cpw, ny, dx, dy, dt)
    near = round((case.exit_m/LAMBDA0_M+.25)*cpw)
    far = round((case.exit_m/LAMBDA0_M+2)*cpw)
    return Layout(
        grid=grid, pml_cells=case.pml_wavelengths*cpw,
        source_index=(1+case.pml_wavelengths)*cpw,
        left_index=(5+2*case.pml_wavelengths)*cpw//2,
        near_index=near, far_index=far,
        settle_steps=int(settle_cycles)*steps_per_period,
        window_steps=int(measure_cycles)*steps_per_period,
        cells_per_lambda0=cpw,
    )


def _complex_pair(value):
    return [float(complex(value).real), float(complex(value).imag)]


def _coefficient_dict(result):
    return {"reflection": _complex_pair(result.reflection),
            "transmission": _complex_pair(result.transmission),
            "reflectance": float(result.reflectance),
            "transmittance": float(result.transmittance)}


def _source_identity():
    import footonics
    root = Path(footonics.__file__).parent
    digest = hashlib.sha256()
    for source in sorted(root.rglob("*.py")):
        digest.update(str(source.relative_to(root).as_posix()).encode("utf-8")+b"\0")
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    return {"version": footonics.__version__, "python_source_sha256": digest.hexdigest()}


def _extract(monitors, case, grid):
    """Keep raw normal power even for a nonpropagating exit mode."""
    kx_out = discrete_kx(grid,
                         case.frequency_hz, case.ky, case.n_exit)
    result = {}
    frequency = [case.frequency_hz]
    for name, monitor in monitors.items():
        raw = monitor.raw_spectrum(frequency, transverse_k=case.ky)
        info = {"raw_e": complex(raw.tangential_e_v_m[0]),
                "raw_h": complex(raw.tangential_h_a_m[0]),
                "raw_power": float(raw.collocated_power_w_m[0])}
        if name == "left" or kx_out.imag == 0:
            directional = monitor.spectrum(frequency, transverse_k=case.ky)
            if not bool(directional.usable[0]):
                raise RuntimeError(f"calibrated signal below usable floor at {name}")
            info.update(
                forward_e=complex(directional.forward_e_v_m[0]),
                backward_e=complex(directional.backward_e_v_m[0]),
                forward_power=float(directional.incident_power_w_m[0]),
                backward_power=float(directional.reflected_power_w_m[0]),
                net_power=float(directional.net_power_w_m[0]),
            )
        result[name] = info
    return result


def _build_run(case, layout, *, homogeneous):
    from footonics.fdtd.pml import PML2D
    from footonics.sources import DirectionalSource

    grid = layout.grid
    material = (PlanarDielectric((), (case.n_incident,)) if homogeneous
                else case.material())
    solver = Yee2D(grid, case.mode, material.sample(
        grid, case.mode, edge_sampling="pml",
    ))
    pml = PML2D(solver, thickness_x=layout.pml_cells, thickness_y=0,
                target_reflection_power=case.pml_target,
                grading_order=PML_GRADING_ORDER)
    source = DirectionalSource.harmonic(
        solver, frequency_hz=case.frequency_hz, start=layout.source_index,
        transverse_k=case.ky, amplitude_v_m=1.0,
        epsilon_r=case.n_incident**2,
    )
    return solver, pml, source


def _run(case, layout, *, homogeneous):
    from footonics.measurements import PlaneMonitor

    solver, pml, source = _build_run(case, layout, homogeneous=homogeneous)
    state = pml.initial_state()

    def advance(current):
        hc, ec = source.corrections(current)
        return pml.step(current, magnetic_correction=hc, electric_correction=ec)

    for _ in range(layout.settle_steps):
        state = advance(state)
    windows = []
    for _ in range(2):
        monitors = {"left": PlaneMonitor(solver, layout.left_index,
                                         epsilon_r=case.n_incident**2)}
        if not homogeneous:
            monitors["near"] = PlaneMonitor(solver, layout.near_index,
                                             epsilon_r=case.n_exit**2)
            monitors["far"] = PlaneMonitor(solver, layout.far_index,
                                            epsilon_r=case.n_exit**2)
        for _ in range(layout.window_steps):
            previous = state
            state = advance(previous)
            for monitor in monitors.values():
                monitor.record(previous, state)
        windows.append(_extract(monitors, case, layout.grid))
    return windows


def _encode_observations(observations):
    return {name: {key: _complex_pair(value) if isinstance(value, complex) else value
                   for key, value in obs.items()}
            for name, obs in observations.items()}


def _collocated_power_factor(grid, frequency_hz, kx):
    """Convert peak traveling-mode power to the signed collocated estimator.

    A half-cell H spatial average multiplies a propagating harmonic by
    cos(kx dx/2); averaging the preceding/following half-time H samples
    multiplies by cos(omega dt/2). E is already at the sample point.
    Hence 1/2 Re(E H*) has this product, with no square or fitted scale.
    Apply to each homogeneous medium separately. It differs at a
    dielectric interface; using uncollocated modal power to normalize
    a collocated power (especially evanescent TIR) is inconsistent.
    """
    if kx.imag != 0 or kx.real <= 0:
        raise ValueError("collocated traveling-mode power requires a real positive kx")
    return math.cos(kx.real*grid.dx/2)*math.cos(math.pi*frequency_hz*grid.dt)


def _evaluate(case, layout, reference, device):
    ref, left, near, far = reference["left"], device["left"], device["near"], device["far"]
    incident = ref["forward_e"]
    reflected = left["backward_e"]-ref["backward_e"]
    modal_inc = ref["forward_power"]
    if abs(incident) == 0 or modal_inc <= 0:
        raise ValueError("homogeneous incident calibration is unusable")
    # Same incident and reflected modal admittance. Subtract *phasors*,
    # then square, rather than subtracting reflected powers incoherently.
    modal_reflected = -modal_inc*abs(reflected/incident)**2
    kx_in = discrete_kx(layout.grid, case.frequency_hz, case.ky, case.n_incident)
    kx_out = discrete_kx(layout.grid, case.frequency_hz, case.ky, case.n_exit)
    evanescent = kx_out.imag > 0
    continuum_evanescent = case.n_incident*math.sin(case.theta_rad) > case.n_exit
    if evanescent != continuum_evanescent:
        raise ValueError("discrete grid does not resolve continuum outgoing branch")
    factor_in = _collocated_power_factor(layout.grid, case.frequency_hz, kx_in)
    factor_out = (None if evanescent else
                  _collocated_power_factor(layout.grid, case.frequency_hz, kx_out))
    # Uniform signed collocated estimator (same time and space averaging)
    # for every power in the acceptance ratios. For an evanescent exit
    # use its measured raw collocated normal flux, not modal admittance.
    p_inc = modal_inc*factor_in
    p_reflected = modal_reflected*factor_in
    modal_transmitted = None if evanescent else far["net_power"]
    p_transmitted = (far["raw_power"] if evanescent
                     else modal_transmitted*factor_out)
    measurement = PlaneMeasurement(
        incident_e=incident, reflected_e=reflected,
        transmitted_e=near["raw_e"] if evanescent else near["forward_e"],
        incident_power_w_m=p_inc, reflected_power_w_m=p_reflected,
        transmitted_power_w_m=p_transmitted,
        left_plane_m=layout.left_index*layout.grid.dx,
        transmitted_e_plane_m=layout.near_index*layout.grid.dx,
        transmitted_power_plane_m=layout.far_index*layout.grid.dx,
    )
    measured = reference_planes(
        measurement, entrance_m=case.entrance_m, exit_m=case.exit_m,
        kx_incident=kx_in, kx_exit=kx_out,
    )
    diagnostics = compare_reference(measured, case.analytic_reference(), brewster=case.brewster,
                                    evanescent_exit=evanescent)
    consistency = abs(left["forward_e"]/incident-1)
    noise = ref["backward_power"]/modal_inc
    return measured, {
        "coefficients": _coefficient_dict(measured), "reference_errors": diagnostics,
        "power_estimator": "signed collocated power with coherent reflected subtraction",
        "collocation_power_factors": {"incident": factor_in, "exit": factor_out},
        "modal_power_diagnostic": {
            "incident_w_m": modal_inc, "reflected_w_m": modal_reflected,
            "transmitted_w_m": modal_transmitted,
            "reflectance": -modal_reflected/modal_inc,
            "transmittance": (None if evanescent else modal_transmitted/modal_inc),
            "energy_balance_abs_error": (None if evanescent else
                abs((modal_transmitted-modal_reflected)/modal_inc-1)),
        },
        "raw_far_over_raw_reference_net": (
            far["raw_power"]/ref["raw_power"] if ref["raw_power"] != 0 else None
        ),
        "incident_relative_discrepancy": consistency,
        "baseline_reflected_power_fraction": noise,
        "evanescent_exit": evanescent,
        "calibration_passed": (
            consistency <= INCIDENT_REL_TOL and noise <= BASELINE_REFLECTED_POWER_TOL
        ),
        "measurement": {
            **{key: value for key, value in asdict(measurement).items()
               if key not in ("incident_e", "reflected_e", "transmitted_e")},
            "incident_e": _complex_pair(measurement.incident_e),
            "reflected_e": _complex_pair(measurement.reflected_e),
            "transmitted_e": _complex_pair(measurement.transmitted_e),
        },
        "reference_raw": _encode_observations(reference),
        "device_raw": _encode_observations(device),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--cells-per-lambda0", type=int, choices=(16,32,64), required=True)
    parser.add_argument("--pml-wavelengths", type=int, choices=(2,4), default=2,
                        help="strip thickness in lambda0; 4 preserves peak damping")
    parser.add_argument("--settle-cycles", type=int, required=True)
    parser.add_argument("--measure-cycles", type=int, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    case = replace(CASES[args.case], pml_wavelengths=args.pml_wavelengths)
    layout = prepare(case, args.cells_per_lambda0, args.settle_cycles, args.measure_cycles)
    kx_in = discrete_kx(layout.grid, case.frequency_hz, case.ky, case.n_incident)
    kx_out = discrete_kx(layout.grid, case.frequency_hz, case.ky, case.n_exit)
    report = {
        "status": "prepared_not_measured", "case": asdict(case),
        "frequency_hz": case.frequency_hz, "ky_rad_per_m": case.ky,
        "entrance_m": case.entrance_m, "exit_m": case.exit_m,
        "layout": layout.metadata(), "expected": _coefficient_dict(case.analytic_reference()),
        "kx_incident_rad_per_m": _complex_pair(kx_in),
        "kx_exit_rad_per_m": _complex_pair(kx_out),
        "pml": {"target_reflection_power": case.pml_target,
                "order": PML_GRADING_ORDER,
                "peak_damping_preserved_relative_to_2lambda0": True},
        "thresholds": {"steady_window_abs": STEADY_ABS_TOL,
                       "incident_relative": INCIDENT_REL_TOL,
                       "baseline_reflected_power": BASELINE_REFLECTED_POWER_TOL},
        "half_cell_reference_plane_phase_sensitivity_rad": {
            "reflection": abs(kx_in.real)*layout.grid.dx,
            "transmission": .5*(abs(kx_in.real)+abs(kx_out.real))*layout.grid.dx,
            "meaning": "Sensitivity to hypothetical half-cell plane shift, not a fitted correction or extra tolerance.",
        },
        "source": _source_identity(),
    }
    if args.prepare_only:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    if args.output_dir is None or args.output_dir.exists():
        parser.error("actual run requires a fresh --output-dir")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/"prepared.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8",
    )
    started = time.perf_counter()
    ref_windows = _run(case, layout, homogeneous=True)
    report["reference_wall_seconds"] = time.perf_counter()-started
    started = time.perf_counter()
    device_windows = _run(case, layout, homogeneous=False)
    report["device_wall_seconds"] = time.perf_counter()-started
    evaluations = [_evaluate(case, layout, ref, dev)
                   for ref, dev in zip(ref_windows, device_windows)]
    early, late = (value[0] for value in evaluations)
    drift = {name: abs(getattr(late, name)-getattr(early, name))
             for name in ("reflection", "transmission", "reflectance", "transmittance")}
    report["windows"] = [value[1] for value in evaluations]
    report["late_window_abs_drift"] = drift
    report["steady_windows_passed"] = all(v <= STEADY_ABS_TOL for v in drift.values())
    report["passes_single_grid"] = (
        report["steady_windows_passed"]
        and all(window["calibration_passed"] for window in report["windows"])
        and report["windows"][-1]["reference_errors"]["passes_single_grid"]
    )
    report["status"] = "single_grid_measured_not_convergence_verified"
    (args.output_dir/"comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8",
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passes_single_grid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
