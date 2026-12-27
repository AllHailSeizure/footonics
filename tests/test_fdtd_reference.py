"""Independent closed-form verification of 2-D staggered, source-free fields.

The fixtures use analytic discrete Fourier/cavity eigenvectors, not the
production stepping, shape, curl, divergence or energy helpers. SI units.
"""

import json
import math

import numpy as np
import pytest

from footonics.fdtd import Grid2D, Yee2D

# SI constants independently specified (same 2018 CODATA mu_0 convention).
C = 299_792_458.0
MU = 1.25663706212e-6
EPS = 1 / (MU * C**2)
OFFSETS = {"Ez": (0, 0), "Hx": (0, .5), "Hy": (.5, 0),
           "Ex": (.5, 0), "Ey": (0, .5), "Hz": (.5, .5)}
TM = ("Ez", "Hx", "Hy")
TE = ("Ex", "Ey", "Hz")


def _coords(nx, ny, dx, dy, name, *, pec=False):
    ox, oy = OFFSETS[name]
    sx = nx + int(pec and ox == 0)
    sy = ny + int(pec and oy == 0)
    return (np.arange(sx)[:, None] + ox) * dx, (np.arange(sy)[None, :] + oy) * dy


def _dispersion(kx, ky, dx, dy, dt, er):
    """Independent eigenfrequency of the spatial and temporal central differences."""
    kdx = 2 * math.sin(kx * dx / 2) / dx
    kdy = 2 * math.sin(ky * dy / 2) / dy
    omega_d = C / math.sqrt(er) * math.hypot(kdx, kdy)
    omega = 2 * math.asin(omega_d * dt / 2) / dt
    return kdx, kdy, omega_d, omega


def _grid(nx, ny, lx, ly, er, courant, boundary="periodic"):
    dx, dy = lx / nx, ly / ny
    # courant is the fraction of the rectangular theoretical CFL limit.
    dt = courant * math.sqrt(er) / (C * math.hypot(1 / dx, 1 / dy))
    return Grid2D(nx, ny, dx, dy, dt, boundary=boundary)


def _periodic(g, polarization, modes, er, n):
    nx, ny, dx, dy, dt = g.nx, g.ny, g.dx, g.dy, g.dt
    kx, ky = (2 * math.pi * modes[0] / (nx * dx),
              2 * math.pi * modes[1] / (ny * dy))
    kdx, kdy, om_d, omega = _dispersion(kx, ky, dx, dy, dt, er)
    if polarization == "TM_z":
        amplitudes = {"Ez": 1, "Hx": kdy / (MU * om_d), "Hy": -kdx / (MU * om_d)}
    else:
        # Unit peak Hz, with transverse E amplitudes from Ampere's law.
        amplitudes = {"Hz": 1, "Ex": -kdy / (EPS * er * om_d),
                      "Ey": kdx / (EPS * er * om_d)}
    fields = {}
    for name, amp in amplitudes.items():
        x, y = _coords(nx, ny, dx, dy, name)
        time = (n - .5 if name.startswith("H") else n) * dt
        fields[name] = amp * np.cos(kx * x + ky * y - omega * time + .31)
    return fields, omega, C / math.sqrt(er) * math.hypot(kx, ky)


def _assert_fields(actual, expected, scale_fields):
    for name in expected:
        scale = max(float(np.max(np.abs(scale_fields[name]))), 1e-30)
        np.testing.assert_allclose(actual[name] / scale, expected[name] / scale,
                                   rtol=0, atol=3e-12, err_msg=name)


def _measured_frequency(solver, modes, er, steps=48):
    g = solver.grid
    pol = solver.polarization
    start, reference, continuum = _periodic(g, pol, modes, er, 0)
    state = solver.initial_state(**start)
    name = "Ez" if pol == "TM_z" else "Hz"
    x, y = _coords(g.nx, g.ny, g.dx, g.dy, name)
    kx = 2 * math.pi * modes[0] / (g.nx * g.dx)
    ky = 2 * math.pi * modes[1] / (g.ny * g.dy)
    basis = np.exp(-1j * (kx * x + ky * y))
    samples = []
    for n in range(steps + 1):
        # Measure phase directly from the numerical field at every step.
        samples.append(np.mean(state.fields[name] * basis))
        if n in (0, 1, steps):
            expected, _, _ = _periodic(g, pol, modes, er, n)
            _assert_fields(state.fields, expected, start)
        if n < steps:
            state = solver.step(state)
    phases = np.unwrap(np.angle(samples))
    measured = -np.polyfit(np.arange(len(phases)), phases, 1)[0] / g.dt
    return float(measured), reference, continuum


def _report(kind, **values):
    # Retain inspectable measurements in a pytest -s transcript, without arrays.
    print("FDTD_REFERENCE " + json.dumps({"kind": kind, **values}, sort_keys=True))


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
@pytest.mark.parametrize("modes", [(1, 0), (1, 1), (2, 1), (3, -2)])
@pytest.mark.parametrize("courant", [.25, .75])
def test_discrete_periodic_frequency(polarization, modes, courant):
    # Rectangular cells exercise unequal directional finite differences.
    g = _grid(36, 28, 3.6e-6, 3.6e-6, 2.25, courant)
    measured, reference, continuum = _measured_frequency(Yee2D(g, polarization, 2.25),
                                                          modes, 2.25)
    error = abs(measured / reference - 1)
    _report("dispersion", polarization=polarization, modes=modes, courant=courant,
            nx=g.nx, ny=g.ny, dx_m=g.dx, dy_m=g.dy, dt_s=g.dt, epsilon_r=2.25,
            measured_rad_s=measured, discrete_rad_s=reference,
            continuum_rad_s=continuum, relative_error=error)
    assert error <= 1e-3


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
@pytest.mark.parametrize("modes", [(1, 0), (1, 1)])
def test_fixed_domain_phase_convergence(polarization, modes):
    errors = []
    # A fixed physical 1-um square domain and fixed elapsed physical time T.
    # Axial mode has n cells/wavelength; diagonal has n/sqrt(2).
    for n in (16, 32, 64):
        g = _grid(n, n, 1e-6, 1e-6, 1., .5)
        steps = 12*n
        measured, discrete, continuum = _measured_frequency(Yee2D(g, polarization), modes,
                                                             1., steps=steps)
        time = steps * g.dt
        errors.append(abs(measured - continuum) * time)
        _report("convergence", polarization=polarization, modes=modes,
                cells_per_wavelength=n / math.hypot(*modes), nx=n, ny=n,
                courant=.5, epsilon_r=1., steps=steps,
                dx_m=g.dx, dt_s=g.dt, elapsed_s=time, phase_error_rad=errors[-1],
                measured_rad_s=measured, discrete_rad_s=discrete, continuum_rad_s=continuum)
    assert errors[-1] > 0
    assert errors[0] / errors[1] >= 3
    assert errors[1] / errors[2] >= 3


def _gauss_independent(fields, pol, dx, dy, er):
    if pol == "TM_z":
        a, b = MU * fields["Hx"], MU * fields["Hy"]
        # Difference along each component's own nodal direction at cell centres.
        div = (np.diff(np.concatenate((a, a[:1, :]), axis=0), axis=0) / dx +
               np.diff(np.concatenate((b, b[:, :1]), axis=1), axis=1) / dy)
    else:
        a, b = EPS * er * fields["Ex"], EPS * er * fields["Ey"]
        # Periodic normal flux into the dual vertex control volume.
        div = (np.diff(np.concatenate((a[-1:, :], a), axis=0), axis=0) / dx +
               np.diff(np.concatenate((b[:, -1:], b), axis=1), axis=1) / dy)
    return div


def _energy_independent(fields, next_fields, g, er):
    # Cross-time H(n-1/2)*H(n+1/2), computed from two successive actual states,
    # not by inviting the production energy function to perform another curl.
    terms = []
    for name, a in fields.items():
        term = EPS * er * a*a if name.startswith("E") else MU*a*next_fields[name]
        terms.append(float(np.sum(term)))
    return .5 * g.dx * g.dy * math.fsum(terms)


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
def test_periodic_gauss_and_energy_over_1000_steps(polarization):
    er = 1.44
    g = _grid(28, 24, 2.8e-6, 2.4e-6, er, .8)
    solver = Yee2D(g, polarization, er)
    # Superpose independent, noncollinear eigenvectors so the energy test is not
    # vacuous for a single plane wave with spatially constant summed amplitude.
    start, _, _ = _periodic(g, polarization, (2, 1), er, 0)
    other, _, _ = _periodic(g, polarization, (-1, 3), er, 0)
    start = {name: start[name] + .37*other[name] for name in start}
    state = solver.initial_state(**start)
    initial_gauss = _gauss_independent(start, polarization, g.dx, g.dy, er)
    vector_names = ("Hx", "Hy") if polarization == "TM_z" else ("Ex", "Ey")
    factor = MU if polarization == "TM_z" else EPS * er
    norm = factor * math.hypot(*(float(np.max(np.abs(start[name]))) / spacing
                                for name, spacing in zip(vector_names, (g.dx, g.dy))))
    assert norm > 0
    initial_energy = None
    max_energy_error = max_gauss_error = max_absolute_gauss = 0.
    for n in range(1001):
        assert state.step_index == n
        next_state = solver.step(state)
        gauss = _gauss_independent(state.fields, polarization, g.dx, g.dy, er)
        energy = _energy_independent(state.fields, next_state.fields, g, er)
        if initial_energy is None:
            initial_energy = energy
            assert initial_energy > 0
        max_energy_error = max(max_energy_error, abs(energy/initial_energy - 1))
        max_gauss_error = max(max_gauss_error, float(np.max(np.abs(gauss-initial_gauss)))/norm)
        max_absolute_gauss = max(max_absolute_gauss, float(np.max(np.abs(gauss)))/norm)
        # Public diagnostics must agree with independently calculated quantities.
        np.testing.assert_allclose(solver.gauss_residual(state)/norm, gauss/norm,
                                   atol=2e-14, rtol=0)
        assert abs(solver.energy(state)/energy - 1) <= 2e-14
        state = next_state
    _report("invariants", polarization=polarization, nx=g.nx, ny=g.ny,
            dx_m=g.dx, dy_m=g.dy, dt_s=g.dt, courant=.8, epsilon_r=er,
            steps=1000, modes=[[2, 1], [-1, 3]], energy_J_per_m=initial_energy,
            max_relative_energy_drift=max_energy_error,
            max_normalized_gauss_drift=max_gauss_error,
            max_normalized_absolute_gauss=max_absolute_gauss)
    assert max_energy_error <= 1e-10
    assert max_gauss_error <= 1e-10
    assert max_absolute_gauss <= 1e-10


def _cavity(g, pol, modes, er, n):
    kx = math.pi * modes[0] / (g.nx * g.dx)
    ky = math.pi * modes[1] / (g.ny * g.dy)
    kdx, kdy, om_d, omega = _dispersion(kx, ky, g.dx, g.dy, g.dt, er)
    fields = {}
    for name in TM if pol == "TM_z" else TE:
        x, y = _coords(g.nx, g.ny, g.dx, g.dy, name, pec=True)
        time = (n - .5 if name.startswith("H") else n) * g.dt
        sx, sy = np.sin(kx*x), np.sin(ky*y)
        cx, cy = np.cos(kx*x), np.cos(ky*y)
        ct, st = math.cos(omega*time), math.sin(omega*time)
        if name == "Ez":
            a = sx*sy*ct
            a[[0, -1], :] = 0
            a[:, [0, -1]] = 0
        elif name == "Hx":
            a = -kdy/(MU*om_d) * sx*cy*st
            a[[0, -1], :] = 0
        elif name == "Hy":
            a = kdx/(MU*om_d) * cx*sy*st
            a[:, [0, -1]] = 0
        elif name == "Hz":
            a = cx*cy*ct
        elif name == "Ex":
            a = -kdy/(EPS*er*om_d) * cx*sy*st
            a[:, [0, -1]] = 0
        else:
            a = kdx/(EPS*er*om_d) * sx*cy*st
            a[[0, -1], :] = 0
        fields[name] = a
    return fields, omega


@pytest.mark.parametrize("polarization", ["TM_z", "TE_z"])
def test_independent_rectangular_pec_cavity(polarization):
    g = _grid(31, 24, 3.1e-6, 2.4e-6, 1.0, .7, "pec")
    modes = (2, 3)
    solver = Yee2D(g, polarization)
    start, omega = _cavity(g, polarization, modes, 1.0, 0)
    scale, _ = _cavity(g, polarization, modes, 1.0, 7)
    # Avoid the electric TE fields' initial temporal node by normalizing to
    # both two separated reference states rather than to roundoff at t=0.
    scales = {name: np.array([max(np.max(np.abs(start[name])),
                                          np.max(np.abs(scale[name])))]) for name in start}
    state = solver.initial_state(**start)
    maximum = 0.
    for n in range(121):
        expected, _ = _cavity(g, polarization, modes, 1., n)
        _assert_fields(state.fields, expected, scales)
        maximum = max(maximum, *(float(np.max(np.abs(state.fields[name]-expected[name]))) /
                                  float(scales[name][0]) for name in expected))
        if n < 120:
            state = solver.step(state)
    _report("pec_cavity", polarization=polarization, modes=modes, nx=g.nx, ny=g.ny,
            dx_m=g.dx, dy_m=g.dy, dt_s=g.dt, courant=.7, steps=120,
            discrete_rad_s=omega, max_normalized_field_error=maximum)
