"""Grid-aligned finite waveguide device scattering, with independent flux contour.

Power-normalized modal S entries are measured with a zero-start Yee packet,
one input at a time. Reverse incidence mirrors the cell geometry and maps
the physical reference planes back (tangential E coordinates are unchanged).
The separately measured closed, undamped contour integrates raw staggered
Poynting flux; its lateral flux is not inferred from 1-|S|². Raw unassigned
x flux remains signed and distinct from calibrated guided power.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .fdtd import Yee2D, MU0, EPSILON0
from .fdtd.pml import PML2D
from .sources import _positive
from .waveguide_ports import (
    discrete_guide_basis,
    guided_phase_gauge,
    GuidedSource,
    GuidedMonitor,
    GuidedPMLDrive,
)


def device_permittivity(grid, polarization, cells, *, x_pml_seam=False):
    """Grid-aligned cell-centred dielectric, arithmetic dual-volume sampling.

    Periodic Yee vertices average adjacent cells along each normal direction.
    For TM_z, Ez at both vertices gets the four-cell dual-volume average.
    No subcell snapping, curved-interface or tensor dielectric claim.
    The explicit x_pml_seam policy samples x=0 from the adjacent left
    cell, hiding an artificial wrap discontinuity behind both absorbers.
    """
    a = np.asarray(cells)
    if (
        grid.boundary != "periodic"
        or a.shape != (grid.nx, grid.ny)
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or np.any(a < 1)
    ):
        raise ValueError("periodic grid and finite positive cell epsilon_r required")
    a = np.array(a, dtype=float, copy=True)
    x = 0.5 * a + 0.5 * np.roll(a, 1, axis=0)
    if x_pml_seam:
        x[0] = a[0]  # artificial discontinuity behind both x-PMLs
    y = 0.5 * a + 0.5 * np.roll(a, 1, axis=1)
    if polarization == "TM_z":
        return {"Ez": 0.5 * x + 0.5 * np.roll(x, 1, axis=1)}
    if polarization == "TE_z":
        return {"Ex": y, "Ey": x}
    raise ValueError("polarization must be TM_z or TE_z")


@dataclass(frozen=True)
class RectangleFlux:
    left_plus_x: float
    right_plus_x: float
    bottom_plus_y: float
    top_plus_y: float

    @property
    def outward(self):
        return (
            self.right_plus_x - self.left_plus_x + self.top_plus_y - self.bottom_plus_y
        )

    @property
    def lateral_outward(self):
        return self.top_plus_y - self.bottom_plus_y


class ContourMonitor:
    """Frequency-window Poynting flux on a closed undamped rectangle.

    E is sampled at t_n; H averaged from n±1/2 and adjacent normal half-cells.
    TM_z uses vertex trapezoid weights, TE_z uses cell-centre rectangle
    weights. Complex peak phasors use the identical finite rectangular
    window as GuidedMonitor. Raw finite-resolution flux, not de-embedded S.
    """

    def __init__(self, grid, polarization, left, right, bottom, top, frequency_hz):
        if not (1 <= left < right < grid.nx - 1 and 1 <= bottom < top < grid.ny - 1):
            raise ValueError("contour must lie inside grid and have positive area")
        if polarization not in ("TM_z", "TE_z") or not 0 < frequency_hz * grid.dt < 0.5:
            raise ValueError("unsupported polarization or frequency")
        self.grid = grid
        self.polarization = polarization
        self.planes = (left, right, bottom, top)
        self.f = float(frequency_hz)
        # Each edge keeps colocated complex E and signed H.
        self._e = []
        self._h = []
        self._weights = []
        for count, spacing in [(top - bottom, grid.dy)] * 2 + [
            (right - left, grid.dx)
        ] * 2:
            w = np.ones(count + (polarization == "TM_z")) * spacing
            if polarization == "TM_z":
                w[[0, -1]] *= 0.5
            self._weights.append(w)
            self._e.append(np.zeros(w.size, complex))
            self._h.append(np.zeros(w.size, complex))
        self._n = 0
        self._last = None

    def record(self, before, after):
        n = before.step_index
        if after.step_index != n + 1 or (
            self._last is not None and n != self._last + 1
        ):
            raise ValueError("contour requires contiguous full steps")
        left, right, bottom, top = self.planes
        tm = self.polarization == "TM_z"
        for k, i in enumerate(self.planes):
            axis = 0 if k < 2 else 1
            if axis == 0:
                seg = slice(bottom, top + int(tm))
                e, h, sign = ("Ez", "Hy", -1) if tm else ("Ey", "Hz", 1)

                def get(s, f, j):
                    return s.fields[f][j, seg]
            else:
                seg = slice(left, right + int(tm))
                e, h, sign = ("Ez", "Hx", 1) if tm else ("Ex", "Hz", -1)

                def get(s, f, j):
                    return s.fields[f][seg, j]

            ep = get(before, e, i)
            hp = (
                sign
                * 0.25
                * sum(get(s, h, j) for s in (before, after) for j in (i - 1, i))
            )
            w = np.exp(2j * math.pi * self.f * n * self.grid.dt)
            self._e[k] += w * ep
            self._h[k] += w * hp
        self._last = n
        self._n += 1

    def spectrum(self):
        if self._n < 2:
            raise ValueError("insufficient contour record")
        factor = 2 / self._n
        values = [
            float(0.5 * factor**2 * np.real(np.vdot(h * w, e)))
            for e, h, w in zip(self._e, self._h, self._weights)
        ]
        if not np.isfinite(values).all():
            raise ValueError("nonfinite contour flux")
        return RectangleFlux(*values)


@dataclass(frozen=True)
class DeviceColumn:
    incident_port: str
    incident_order: int
    reflected: np.ndarray
    transmitted: np.ndarray
    input_orders: tuple[int, ...]
    output_orders: tuple[int, ...]
    incident_power: float
    incident_raw_power: float
    spurious_incoming_guided_fraction: float
    lateral_raw_fraction: float
    unassigned_x_raw_fraction: float
    raw_balance_error: float
    corrected_guided_plus_raw_radiation: float
    aperture_discarded_fraction: float
    final_field_energy_fraction: float


def _raw_modes(basis, spectrum):
    return sum(
        math.cos(m.beta_rad_m * basis.grid.dx / 2)
        * math.cos(math.pi * m.frequency_hz * basis.grid.dt)
        * (spectrum.forward_power_w_m[i] - spectrum.backward_power_w_m[i])
        for i, m in enumerate(basis.modes)
    )


def _port_profile(cells, i):
    if not np.array_equal(cells[i], cells[i - 1]):
        raise ValueError("physical port must lie in an x-invariant guide")
    return cells[i].copy()


def scatter_column(
    grid,
    polarization,
    cells,
    *,
    left_plane,
    right_plane,
    source_index,
    thickness_x,
    thickness_y,
    frequency_hz,
    order,
    incident_port="left",
    sigma_hz=None,
    delay_s=None,
    steps,
    incident_floor_w_m=1e-5,
    tones=41,
):
    """Measure one actual device input with two guided references and contour.

    For right incidence the entire cell geometry is mirrored (not an
    assumed reciprocal S). Port reference planes are mapped exactly.
    A finite Gaussian spectrum requires an observation shorter than recurrence;
    report nonzero residual fields and incoming modal leakage.
    """
    cells = np.asarray(cells)
    if incident_port not in ("left", "right"):
        raise ValueError("bad incident port")
    if not (
        thickness_x
        < source_index
        < left_plane
        < right_plane
        < grid.nx - thickness_x - 1
    ):
        raise ValueError("source and physical planes must be ordered outside PML")
    if incident_port == "right":
        cells = cells[::-1].copy()
        left_plane, right_plane = grid.nx - right_plane, grid.nx - left_plane
        if source_index >= left_plane:
            raise ValueError("mirrored source is not before port")
    er_in = _port_profile(cells, left_plane)
    er_out = _port_profile(cells, right_plane)
    if not np.array_equal(_port_profile(cells, source_index), er_in):
        raise ValueError("source and incident port material must match")
    sol = Yee2D(
        grid,
        polarization,
        device_permittivity(grid, polarization, cells, x_pml_seam=True),
    )
    pml = PML2D(
        sol, thickness_x=thickness_x, thickness_y=thickness_y, allow_stratified_x=True
    )
    f = _positive(frequency_hz, "frequency_hz")
    sigma = f * 0.03 if sigma_hz is None else _positive(sigma_hz, "sigma_hz")
    delay = 32 / f if delay_s is None else _positive(delay_s, "delay_s")
    incident_floor_w_m = _positive(incident_floor_w_m, "incident_floor_w_m")
    if (
        isinstance(tones, bool)
        or not isinstance(tones, int)
        or tones < 3
        or tones % 2 != 1
    ):
        raise ValueError("tones must be odd integer >=3")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError("at least two integer Yee steps required")
    if steps * grid.dt >= 1 / (12 * sigma / (tones - 1)):
        raise ValueError("observation reaches spectral recurrence")
    source = GuidedSource.pulse(
        sol,
        er_in,
        order=order,
        frequency_hz=f,
        sigma_hz=sigma,
        delay_s=delay,
        start=source_index,
        tones=tones,
    )
    drive = GuidedPMLDrive(source, pml)
    bi = discrete_guide_basis(grid, polarization, er_in, f)
    bo = discrete_guide_basis(grid, polarization, er_out, f)
    bi.select(order)
    mi = GuidedMonitor(sol, bi, left_plane)
    mo = GuidedMonitor(sol, bo, right_plane)
    low = thickness_y + 1
    high = grid.ny - thickness_y - 1
    contour = ContourMonitor(grid, polarization, left_plane, right_plane, low, high, f)
    state = pml.initial_state()
    peak = 0.0

    # Positive field norm is a residual-completion indicator, NOT the
    # stagger-aware energy invariant or an absorption/power measurement.
    def field_norm(s):
        return sum(
            float(
                np.sum(
                    abs(a) ** 2
                    * (EPSILON0 * sol.epsilon_r[k] if k.startswith("E") else MU0)
                )
            )
            for k, a in s.fields.items()
        )

    for n in range(steps):
        nxt = drive.step(state)
        mi.record(state, nxt)
        mo.record(state, nxt)
        contour.record(state, nxt)
        if n % 32 == 0:
            peak = max(peak, field_norm(nxt))
        state = nxt
    final_ratio = field_norm(state) / max(peak, np.finfo(float).tiny)
    a, b = mi.spectrum(), mo.spectrum()
    idx = a.mode_orders.index(order)
    inc = a.forward[idx]
    p = abs(inc) ** 2
    if p < incident_floor_w_m:
        raise ValueError("incident mode below declared floor")
    cf = math.cos(bi.select(order).beta_rad_m * grid.dx / 2) * math.cos(
        math.pi * f * grid.dt
    )
    raw_inc = cf * p
    flux = contour.spectrum()
    raw_in = _raw_modes(bi, a)
    raw_out = _raw_modes(bo, b)
    # Signed x residual of the *independent* contour planes, with lateral
    # flux measured separately; not individually nonnegative radiation modes.
    x_res = ((flux.right_plus_x - raw_out) - (flux.left_plus_x - raw_in)) / raw_inc
    lat = flux.lateral_outward / raw_inc
    ref = a.backward / inc
    trans = b.forward / inc
    other = (
        np.sum(np.delete(a.forward_power_w_m, idx)) + np.sum(b.backward_power_w_m)
    ) / p
    return DeviceColumn(
        incident_port,
        order,
        ref,
        trans,
        a.mode_orders,
        b.mode_orders,
        p,
        raw_inc,
        float(other),
        float(lat),
        float(x_res),
        abs(flux.outward / raw_inc),
        float(np.sum(abs(ref) ** 2) + np.sum(abs(trans) ** 2) + lat + x_res),
        drive.max_discarded_fraction,
        final_ratio,
    )


@dataclass(frozen=True)
class DeviceSMatrix:
    ports: tuple[tuple[str, int], ...]
    s: np.ndarray
    columns: tuple[DeviceColumn, ...]


def device_s_matrix(grid, polarization, cells, **kwargs):
    """Measure all qualified guided inputs at the two declared reference planes."""
    cells = np.asarray(cells)
    left_profile = _port_profile(cells, kwargs["left_plane"])
    right_profile = _port_profile(cells, kwargs["right_plane"])
    f = kwargs["frequency_hz"]
    lb = discrete_guide_basis(grid, polarization, left_profile, f)
    rb = discrete_guide_basis(grid, polarization, right_profile, f)
    ids = tuple(("left", m.order) for m in lb.modes) + tuple(
        ("right", m.order) for m in rb.modes
    )
    if not lb.modes or not rb.modes:
        raise ValueError("device needs qualified modes on both sides")
    s = np.empty((len(ids), len(ids)), complex)
    cols = []
    for j, (port, order) in enumerate(ids):
        col = scatter_column(
            grid, polarization, cells, incident_port=port, order=order, **kwargs
        )
        values = (
            np.r_[col.reflected, col.transmitted]
            if port == "left"
            else np.r_[col.transmitted, col.reflected]
        )
        s[:, j] = values
        cols.append(col)
    return DeviceSMatrix(ids, s, tuple(cols))


@dataclass(frozen=True)
class CouplerSample:
    distance_m: float
    bar_power_fraction: float
    cross_power_fraction: float
    guided_power_w_m: float
    even: complex
    odd: complex


def ideal_coupler_scan(solver, epsilon_r, *, frequency_hz, planes, start, stop):
    """Actual Yee propagation through a uniform symmetric parallel coupler.

    Launch equal-power even/odd supermodes with phases aligned at first
    measurement plane; their sum/difference defines localized unitary channel
    coordinates. No claim that these are separate isolated-guide ports inside
    the coupled section. No tapers or transition losses are hidden in this
    ideal control. A complete two-plane masked steady reference is used,
    while device scattering uses independent zero-start pulses.
    """
    g = solver.grid
    pol = solver.polarization
    basis = discrete_guide_basis(g, pol, epsilon_r, frequency_hz)
    if len(basis.modes) != 2:
        raise ValueError("ideal control requires exactly two qualified supermodes")
    er = np.asarray(epsilon_r)
    if not np.array_equal(er, er[::-1]):
        raise ValueError("ideal pair requires symmetric guide geometry")
    planes = tuple(planes)
    if (
        not planes
        or any(a >= b for a, b in zip(planes, planes[1:]))
        or not start + 2 <= planes[0] <= planes[-1] <= stop - 2
    ):
        raise ValueError("ordered planes must be inside both TFSF stencils")
    a = planes[0]
    # Ensure signs correspond to the same physical lobe on one side.
    core = (er > er[0]) & (np.arange(er.size) < er.size / 2)
    signs = []
    sources = []
    for j, m in enumerate(basis.modes):
        z = m.electric.real
        reflected = np.roll(z[::-1], 1) if pol == "TM_z" else z[::-1]
        if np.linalg.norm(z - (-1) ** j * reflected) > 1e-6 * np.linalg.norm(z):
            raise ValueError("supermode parity is not even/odd")
        sign = 1 if np.sum(z[core]) > 0 else -1
        signs.append(sign)
        # The requested physical lobe sign is expressed in the raw basis.
        # GuidedSource now accepts canonical coefficients; convert exactly
        # once, otherwise independently gauged odd/even modes may swap bars.
        gauge = guided_phase_gauge((basis,), m.order)[0]
        amp = (
            sign
            * np.exp(-1j * m.beta_rad_m * (a - start) * g.dx)
            / (math.sqrt(2) * gauge)
        )
        sources.append(
            GuidedSource.harmonic(
                solver,
                epsilon_r,
                order=m.order,
                frequency_hz=frequency_hz,
                start=start,
                stop=stop,
                amplitude=amp,
            )
        )
    fields = [s.initial_state().fields for s in sources]
    state = solver.initial_state(
        **{k: fields[0][k] + fields[1][k] for k in solver.components}
    )
    monitors = [GuidedMonitor(solver, basis, i) for i in planes]
    period_steps = round(1 / (frequency_hz * g.dt))
    if abs(period_steps * frequency_hz * g.dt - 1) > 1e-10:
        raise ValueError("ideal control requires an integer-step optical period")
    for _ in range(2 * period_steps):
        h0, e0 = sources[0].corrections(state)
        h1, e1 = sources[1].corrections(state)
        nxt = solver.step(
            state,
            magnetic_correction={k: h0[k] + h1[k] for k in h0},
            electric_correction={k: e0[k] + e1[k] for k in e0},
        )
        for monitor in monitors:
            monitor.record(state, nxt)
        state = nxt
    out = []
    for i, monitor in zip(planes, monitors):
        sp = monitor.spectrum()
        ae, ao = sp.forward * np.asarray(signs)
        total = abs(ae) ** 2 + abs(ao) ** 2
        out.append(
            CouplerSample(
                (i - a) * g.dx,
                float(abs(ae + ao) ** 2 / (2 * total)),
                float(abs(ae - ao) ** 2 / (2 * total)),
                float(total),
                ae,
                ao,
            )
        )
    return tuple(out)
