"""Independent source/monitor acceptance and interface validation."""

import math

import numpy as np
import pytest

from footonics.fdtd import C0, EPSILON0, MU0, Grid2D, Yee2D, YeeState
from footonics.measurements import PlaneMonitor
from footonics.sources import DirectionalSource, plane_wave_mode
from scripts.validate_sources import independent_reference, pulse_calibration, tone_calibration


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
@pytest.mark.parametrize("oblique", [False, True])
def test_calibrated_narrowband_phase_power_and_scaling(polarization, oblique):
    report = tone_calibration(polarization, oblique=oblique)
    assert report["passed"], report


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
def test_pulse_from_zero_and_two_plane_delay_without_wrap(polarization):
    report = pulse_calibration(polarization)
    assert report["passed"], report["errors"]
    assert report["config"]["steps"] < report["config"]["minimum_wrap_steps"]
    assert len([row for row in report["raw_spectrum"] if row["usable"]]) >= 5


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
def test_homogeneous_dielectric_explicit_permittivity(polarization):
    # This is still a homogeneous reference, not an interface/scattering gate.
    report = tone_calibration(polarization, oblique=False, epsilon_r=2.25)
    assert report["passed"], report["low"]["errors"]


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
def test_directional_decomposition_known_two_way_phasors(polarization):
    grid = Grid2D(64, 40, 1 / 16, 1 / 20, 1 / (32 * C0))
    solver = Yee2D(grid, polarization)
    monitor = PlaneMonitor(solver, 9)
    ky = math.pi
    kx, _, fraction, _ = independent_reference(grid, C0, ky)
    impedance = math.sqrt(MU0 / EPSILON0)
    admittance = fraction / impedance if polarization == "TM_z" else 1 / (fraction * impedance)
    # Independent synthetic known forward and reflected tangential electric
    # phasors; exact staggering in x, y, and t, no solver or source update.
    forward = 1.7 * np.exp(0.4j)
    backward = 0.6 * np.exp(-1.2j)
    expected_forward = forward * np.exp(1j * kx * monitor.plane_x_m)
    expected_backward = backward * np.exp(-1j * kx * monitor.plane_x_m)
    e_name, h_name, h_sign, y_half = (
        ("Ez", "Hy", -1, 0.0) if polarization == "TM_z" else ("Ey", "Hz", 1, 0.5)
    )
    x_e = np.arange(grid.nx)[:, None] * grid.dx
    x_h = (np.arange(grid.nx)[:, None] + 0.5) * grid.dx
    y = (np.arange(grid.ny)[None, :] + y_half) * grid.dy
    omega = 2 * math.pi * C0

    def sample(n):
        field = {name: np.zeros(grid.shape(name)) for name in solver.components}
        field[e_name] = np.real(
            (forward * np.exp(1j * kx * x_e) + backward * np.exp(-1j * kx * x_e))
            * np.exp(1j * (ky * y - omega * n * grid.dt))
        )
        field[h_name] = h_sign * admittance * np.real(
            (forward * np.exp(1j * kx * x_h) - backward * np.exp(-1j * kx * x_h))
            * np.exp(1j * (ky * y - omega * (n - 0.5) * grid.dt))
        )
        return YeeState(field, n)

    for n in range(64):
        monitor.record(sample(n), sample(n + 1))
    result = monitor.spectrum([C0], transverse_k=ky)
    assert result.usable[0]
    np.testing.assert_allclose(result.forward_e_v_m[0], expected_forward, rtol=1e-12)
    np.testing.assert_allclose(result.backward_e_v_m[0], expected_backward, rtol=1e-12)
    power_factor = grid.ny * grid.dy * admittance / 2
    assert result.incident_power_w_m[0] == pytest.approx(power_factor * abs(forward)**2, rel=1e-12)
    assert result.reflected_power_w_m[0] == pytest.approx(power_factor * abs(backward)**2, rel=1e-12)
    assert result.reflected_fraction[0] == pytest.approx(abs(backward / forward)**2, rel=1e-12)
    raw_factor = math.cos(kx * grid.dx / 2) * math.cos(omega * grid.dt / 2)
    assert result.collocated_power_w_m[0] == pytest.approx(result.net_power_w_m[0] * raw_factor)
    assert np.mean(monitor.instantaneous_power_w_m) == pytest.approx(result.collocated_power_w_m[0])


def test_evanescent_raw_phasor_without_inventing_directional_power():
    grid = Grid2D(64, 40, 1 / 16, 1 / 20, 1 / (32 * C0))
    solver = Yee2D(grid, "TM_z")
    monitor = PlaneMonitor(solver, 9)
    ky = 3 * math.pi  # transverse mode above the propagating cutoff
    x_e = np.arange(grid.nx)[:, None] * grid.dx
    x_h = (np.arange(grid.nx)[:, None] + 0.5) * grid.dx
    y = np.arange(grid.ny)[None, :] * grid.dy
    omega = 2 * math.pi * C0
    alpha = math.sqrt(ky**2 - (omega / C0)**2)

    def sample(n):
        e = np.real(np.exp(-alpha * x_e + 1j * (ky * y - omega * n * grid.dt)))
        # A quadrature magnetic phasor has no time-averaged normal power.
        h = np.real(1j * np.exp(-alpha * x_h + 1j * (ky * y - omega * (n - 0.5) * grid.dt)))
        return YeeState({"Ez": e, "Hx": np.zeros_like(e), "Hy": h}, n)

    for n in range(64):
        monitor.record(sample(n), sample(n + 1))
    raw = monitor.raw_spectrum([C0], transverse_k=ky)
    assert raw.tangential_e_v_m[0] == pytest.approx(math.exp(-alpha * monitor.plane_x_m))
    assert abs(raw.collocated_power_w_m[0]) < 1e-15
    with pytest.raises(ValueError, match="propagating"):
        monitor.spectrum([C0], transverse_k=ky)


def test_increment_hook_preserves_h_then_e_order_and_validates_shapes():
    grid = Grid2D(6, 4, 1, 1, 1e-9)
    solver = Yee2D(grid, "TM_z")
    state = solver.initial_state()
    dh = np.zeros(grid.shape("Hy"))
    dh[2, :] = 0.12
    de = np.zeros(grid.shape("Ez"))
    de[1, :] = 0.25
    advanced = solver.step(state, magnetic_correction={"Hy": dh}, electric_correction={"Ez": de})
    expected_e = de.copy()
    expected_e[2, :] += grid.dt / EPSILON0 * 0.12
    expected_e[3, :] -= grid.dt / EPSILON0 * 0.12
    np.testing.assert_allclose(advanced.fields["Ez"], expected_e, atol=1e-14)
    np.testing.assert_array_equal(advanced.fields["Hy"], dh)
    assert not np.any(state.fields["Ez"]) and not np.any(state.fields["Hy"])
    with pytest.raises(ValueError, match="keys"):
        solver.step(state, magnetic_correction={"Ez": de})
    with pytest.raises(ValueError, match="shape"):
        solver.step(state, electric_correction={"Ez": np.ones((2, 2))})
    with pytest.raises(ValueError, match="finite"):
        solver.step(state, electric_correction={"Ez": np.full(grid.shape("Ez"), np.nan)})
    pec = Yee2D(Grid2D(6, 4, 1, 1, 1e-9, boundary="pec"), "TM_z")
    with pytest.raises(ValueError, match="PEC"):
        pec.step(pec.initial_state(), electric_correction={"Ez": np.ones(pec.grid.shape("Ez"))})


def test_validation_and_incident_floor():
    grid = Grid2D(32, 40, 1 / 16, 1 / 20, 1 / (32 * C0))
    solver = Yee2D(grid, "TM_z")
    with pytest.raises(ValueError, match="transverse Fourier"):
        DirectionalSource.harmonic(solver, frequency_hz=C0, start=4, transverse_k=0.1)
    with pytest.raises(ValueError, match="propagating"):
        DirectionalSource.harmonic(solver, frequency_hz=C0, start=4, transverse_k=3 * math.pi)
    with pytest.raises(ValueError, match="Nyquist"):
        plane_wave_mode(grid, 1 / grid.dt)
    with pytest.raises(ValueError, match="positive finite"):
        DirectionalSource.pulse(solver, center_frequency_hz=C0, sigma_frequency_hz=C0,
                                delay_s=1 / C0, start=4)
    with pytest.raises(ValueError, match="two cells"):
        DirectionalSource.harmonic(solver, frequency_hz=C0, start=4, stop=5)
    with pytest.raises(ValueError, match="homogeneous"):
        DirectionalSource.harmonic(solver, frequency_hz=C0, start=4, epsilon_r=2.25)
    with pytest.raises(ValueError, match="homogeneous"):
        PlaneMonitor(solver, 7, epsilon_r=2.25)
    source = DirectionalSource.harmonic(solver, frequency_hz=C0, start=4)
    with pytest.raises(ValueError, match="closed"):
        source.initial_state()
    monitor = PlaneMonitor(solver, 7)
    state = solver.initial_state()
    with pytest.raises(ValueError, match="adjacent"):
        monitor.record(state, state)
    monitor.record(state, solver.step(state))
    with pytest.raises(ValueError, match="adjacent"):
        monitor.record(state, solver.step(state))
    state = solver.step(state)
    monitor.record(state, solver.step(state))
    result = monitor.spectrum([C0])
    assert result.incident_power_w_m[0] == 0
    assert not result.usable[0]
    assert np.isnan(result.reflected_fraction[0])
