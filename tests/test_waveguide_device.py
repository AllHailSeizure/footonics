"""Independent supermode and physical scattering controls (M2 device gate)."""

import math

import numpy as np
import pytest

from footonics.fdtd import C0, Grid2D, Yee2D
from footonics.reference.coupled import coupled_supermode_betas
from footonics.waveguide_ports import guide_permittivity
from footonics.waveguide_device import (
    ideal_coupler_scan,
    device_s_matrix,
    device_permittivity,
)

WL = 1.55e-6
F = C0 / WL


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
@pytest.mark.parametrize("cpw", [16, 24, 32])
def test_independent_parallel_coupler_beat(pol, cpw):
    dx = WL / cpw
    width = 3 * cpw // 8
    gap = cpw // 8
    clad = 4 * cpw
    er = np.r_[
        np.ones(clad),
        np.full(width, 2.25),
        np.ones(gap),
        np.full(width, 2.25),
        np.ones(clad),
    ]
    be, bo = coupled_supermode_betas(1, 1.5, width * dx, gap * dx, F, pol)
    length = math.pi / (be - bo)
    a = cpw
    planes = tuple(a + round(frac * length / dx) for frac in [0, 0.5, 1, 2])
    nx = planes[-1] + cpw
    g = Grid2D(nx, len(er), dx, dx, 1 / (F * round(2.8 * cpw)))
    sol = Yee2D(g, pol, guide_permittivity(g, pol, er))
    rows = ideal_coupler_scan(
        sol, er, frequency_hz=F, planes=planes, start=2, stop=nx - 2
    )
    for row in rows:
        expected = math.sin((be - bo) * row.distance_m / 2) ** 2
        assert abs(row.cross_power_fraction - expected) <= 0.05
        assert row.guided_power_w_m == pytest.approx(1, rel=0.01)
    first, last = rows[0], rows[-1]
    phase = np.angle((last.even / last.odd) / (first.even / first.odd))
    delta = (
        phase
        + 2 * math.pi * round(((be - bo) * last.distance_m - phase) / (2 * math.pi))
    ) / last.distance_m
    measured = math.pi / delta
    assert abs(measured - length) / length <= 0.05
    assert rows[0].cross_power_fraction < 0.01
    assert rows[2].cross_power_fraction > 0.95
    assert rows[-1].cross_power_fraction < 0.05
    print(
        f"{pol} {cpw=} beat_ref_WL={length / WL:.9g} beat_measured_WL={measured / WL:.9g} cross={[r.cross_power_fraction for r in rows]}"
    )


def _step_fixture(cpw, kind="step", extra_cladding=0):
    # Fixed geometry in wavelengths; explicit integer-aligned widths.
    nx = 14 * cpw
    ny = (20 + 2 * extra_cladding) * cpw
    dx = WL / cpw
    g = Grid2D(nx, ny, dx, dx, 1 / (F * round(2.8 * cpw)))
    cells = np.ones((nx, ny))
    wide = 3 * cpw // 8
    narrow = cpw // 4
    for i in range(nx):
        if kind == "straight":
            w = wide
        elif kind == "taper":
            w = round(wide + (narrow - wide) * np.clip((i - 6 * cpw) / (2 * cpw), 0, 1))
        else:
            w = wide if i < 7 * cpw else narrow
        lo = (ny - w) // 2
        cells[i, lo : lo + w] = 2.25
    params = dict(
        left_plane=4 * cpw,
        right_plane=10 * cpw,
        source_index=3 * cpw,
        thickness_x=2 * cpw,
        thickness_y=2 * cpw,
        frequency_hz=F,
        steps=round(80 / (F * g.dt)),
    )
    return g, cells, params


def verify_device(cpw, kind="step", extra_cladding=0):
    g, cells, params = _step_fixture(cpw, kind, extra_cladding)
    result = device_s_matrix(g, "TM_z", cells, **params)
    assert result.ports == (("left", 0), ("right", 0))
    s = result.s
    reciprocity = abs(s[0, 1] - s[1, 0])
    assert reciprocity <= 0.02
    for col in result.columns:
        assert col.spurious_incoming_guided_fraction <= 0.01
        assert col.raw_balance_error <= 0.02
        assert abs(col.corrected_guided_plus_raw_radiation - 1) <= 0.02
        assert col.final_field_energy_fraction < 0.005
        assert col.aperture_discarded_fraction <= 1e-6
    if kind == "straight":
        assert abs(abs(s[1, 0]) ** 2 - 1) <= 0.01
        assert abs(s[0, 0]) ** 2 <= 0.01
    else:
        # Distinguish physical radiation from the signed x nonmodal residual.
        assert max(c.lateral_raw_fraction for c in result.columns) > 1e-5
        assert abs(s[0, 0]) ** 2 > 1e-5
    print(
        f"{kind} {cpw=} {extra_cladding=} S={s.tolist()} reciprocity={reciprocity:.12g}"
    )
    print(result.columns)
    return result


def test_physical_step_scattering_reciprocity():
    verify_device(16)


def test_device_permittivity_grid_and_seam():
    g = Grid2D(4, 4, 1e-7, 1e-7, 1e-16)
    a = np.arange(1, 17, dtype=float).reshape(4, 4)
    eps = device_permittivity(g, "TM_z", a)["Ez"]
    assert eps[1, 1] == pytest.approx((a[0, 0] + a[0, 1] + a[1, 0] + a[1, 1]) / 4)
    seam = device_permittivity(g, "TM_z", a, x_pml_seam=True)["Ez"]
    assert seam[0, 1] == pytest.approx((a[0, 0] + a[0, 1]) / 2)
    te = device_permittivity(g, "TE_z", a, x_pml_seam=True)
    assert te["Ey"][0, 1] == a[0, 1]
    assert te["Ex"][1, 1] == pytest.approx((a[1, 0] + a[1, 1]) / 2)


@pytest.mark.parametrize("pol", ["TM_z", "TE_z"])
def test_independent_contour_plane_wave_flux(pol):
    from types import SimpleNamespace
    from footonics.fdtd import MU0
    from footonics.waveguide_device import ContourMonitor

    # Homogeneous axial unit E wave, analytically discrete phase.
    dx = WL / 20
    dt = 1 / (60 * F)
    g = Grid2D(14, 12, dx, dx, dt)
    omega = 2 * math.pi * F
    beta = 2 * math.asin(math.sin(omega * dt / 2) * dx / (C0 * dt)) / dx
    impedance = MU0 * C0
    monitor = ContourMonitor(g, pol, 3, 10, 2, 9, F)

    def state(n):
        x = np.arange(g.nx) * dx
        e = np.broadcast_to(
            np.cos(beta * x - omega * n * dt)[:, None], (g.nx, g.ny)
        ).copy()
        h = (
            np.broadcast_to(
                np.cos(beta * (x + dx / 2) - omega * (n - 0.5) * dt)[:, None],
                (g.nx, g.ny),
            ).copy()
            / impedance
        )
        zeros = np.zeros_like(e)
        fields = (
            {"Ez": e, "Hy": -h, "Hx": zeros}
            if pol == "TM_z"
            else {"Ey": e, "Hz": h, "Ex": zeros}
        )
        return SimpleNamespace(fields=fields, step_index=n)

    for n in range(60):
        monitor.record(state(n), state(n + 1))
    flux = monitor.spectrum()
    expected = (
        0.5 / impedance * math.cos(beta * dx / 2) * math.cos(omega * dt / 2) * 7 * dx
    )
    assert flux.left_plus_x == pytest.approx(expected, rel=1e-12)
    assert flux.right_plus_x == pytest.approx(expected, rel=1e-12)
    assert flux.bottom_plus_y == pytest.approx(0.0, abs=1e-18)
    assert flux.top_plus_y == pytest.approx(0.0, abs=1e-18)
    assert flux.outward == pytest.approx(0.0, abs=1e-18)
