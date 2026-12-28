"""Graded split-field perfectly matched layers for the periodic Yee kernel.

Berenger's directional split (JCP 114, 185-200, 1994) is represented
explicitly: the longitudinal field is the sum of x- and y-driven
subfields. For each directional derivative, electric and magnetic
conductivity satisfy sigma_e/epsilon = sigma_m/mu = a_axis. This is
impedance matching, not a scalar conductivity sponge. Damping rates
are sampled at each Yee component's own staggered coordinate and
advanced with the trapezoidal factor (1-a*dt/2)/(1+a*dt/2).

Opposing strips terminate at the periodic seam behind both lossy
layers. The untouched transverse axis may remain periodic (for
plane-wave tests). A periodic terminal seam is not transparent by
itself: convergence of measured reflection/transmission is required.
The analytic target is a normal-incidence continuum round-trip power
estimate, not a numerical reflection guarantee. Finite-grid, finite
thickness, glancing incidence and evanescent fields can give mismatch.
Only linear isotropic lossless nonmagnetic media are supported. By default
material must be homogeneous in each active strip and its adjacent samples.
The opt-in allow_stratified_x extension permits a grid-aligned y-varying
profile that is invariant along x throughout each x-normal strip and its
adjacent samples, with compatible isotropic Yee material sampling. The
active y strips must still be homogeneous, including corners. No interface
normal to an active strip may enter that strip. Left/right x strips may
have different profiles; any artificial periodic seam is behind both
absorbers. Direct source corrections must vanish in all active layers.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
import math

import numpy as np

from .yee import C0, MU0, Yee2D, YeeState, _backward, _forward, _real_array

# (x,y) position in cell units for periodic unique samples.
_OFFSETS = {
    "Ez": (0., 0.), "Hx": (0., .5), "Hy": (.5, 0.),
    "Hz": (.5, .5), "Ex": (.5, 0.), "Ey": (0., .5),
}


@dataclass(frozen=True)
class PMLState(YeeState):
    """Physical Yee fields plus restart-critical split longitudinal fields."""

    split: Mapping[str, np.ndarray] = field(default_factory=dict)


def _cells(value, n, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < 0 or (value and (value < 2 or 2*value+2 >= n))):
        raise ValueError(f"{name} must be zero or >=2 cells with at least three interior cells")
    return int(value)


class PML2D:
    """Directional graded PML around a periodic :class:`Yee2D` reference grid.

    thickness_x and thickness_y are cells per side (zero disables the
    axis). target_reflection_power is the continuum *power* estimate of
    a normal-incidence round trip at vacuum light speed. Actual reflection
    must be measured against a larger-domain reference. For a uniform
    polynomial a(d)=a_max*(d/L)**m, the estimate is
    exp(-4*a_max*L/((m+1)*c)); hence a_max = -(m+1)c*ln(R)/(4L).
    Physical thickness stays fixed under grid refinement by increasing
    the cell count. The underlying dielectric solver retains its CFL.
    """

    def __init__(self, solver: Yee2D, *, thickness_x: int, thickness_y: int,
                 target_reflection_power: float = 1e-10, grading_order: int = 3,
                 allow_stratified_x: bool = False):
        if not isinstance(solver, Yee2D) or solver.grid.boundary != "periodic":
            raise ValueError("PML requires a periodic Yee2D sampling grid")
        if (isinstance(grading_order, (bool, np.bool_)) or not isinstance(grading_order, Integral)
                or not 2 <= grading_order <= 8):
            raise ValueError("grading_order must be an integer in [2, 8]")
        if (isinstance(target_reflection_power, (bool, np.bool_))
                or not isinstance(target_reflection_power, Real)
                or not np.isfinite(target_reflection_power)
                or not 0 < target_reflection_power < 1):
            raise ValueError("target_reflection_power must be finite and strictly between zero and one")
        self.solver = solver
        self.grid = g = solver.grid
        self.polarization = solver.polarization
        self.components = solver.components
        self.thickness = (_cells(thickness_x, g.nx, "thickness_x"),
                          _cells(thickness_y, g.ny, "thickness_y"))
        self.target_reflection_power = float(target_reflection_power)
        self.grading_order = int(grading_order)
        self._longitudinal = "Ez" if self.polarization == "TM_z" else "Hz"
        if not isinstance(allow_stratified_x, (bool, np.bool_)):
            raise ValueError("allow_stratified_x must be boolean")
        self.allow_stratified_x = bool(allow_stratified_x)
        self._validate_material_strips()
        self._rate = {}
        self._coeff = {}
        self._layer = {}
        for component in self.components:
            rates = []
            for axis, (n, spacing, count) in enumerate(zip(
                    (g.nx, g.ny), (g.dx, g.dy), self.thickness)):
                if count:
                    length = count*spacing
                    amax = -(grading_order+1)*C0*math.log(self.target_reflection_power)/(4*length)
                    x = (np.arange(n)+_OFFSETS[component][axis])*spacing
                    distance = np.minimum(x,n*spacing-x)
                    rate = amax*np.clip(1-distance/length,0,1)**grading_order
                else:
                    rate = np.zeros(n)
                rate = rate[:,None] if axis == 0 else rate[None,:]
                z = .5*g.dt*rate
                if not np.all(np.isfinite(z)) or np.any(z > 1):
                    raise ValueError("PML grading too steep for dt; increase thickness or reduce dt")
                denom = solver._epsilon[component] if component.startswith("E") else MU0
                self._rate[component,axis] = rate
                self._coeff[component,axis] = ((1-z)/(1+z), (g.dt/denom)/(1+z))
                rates.append(rate)
            self._layer[component] = (rates[0] > 0) | (rates[1] > 0)

    def _validate_material_strips(self):
        # Requiring homogeneous full strips (not just damping cells) makes
        # the supported environment explicit and excludes unvalidated
        # material-normal/evanescent PML geometries.
        eps = self.solver.epsilon_r
        for axis,count in enumerate(self.thickness):
            if not count:
                continue
            for right in (False,True):
                if axis == 0 and self.allow_stratified_x:
                    profiles = {}
                    for name, a in eps.items():
                        side = a[-count-1:] if right else a[:count+1]
                        if not np.all(side == side[0]):
                            raise ValueError("material must be x-invariant in each stratified x PML strip and adjacent samples")
                        profiles[name] = side[0]
                    # For TE_z, Ey is at a y centre and Ex at a y vertex.
                    # Only documented arithmetic-dual-volume Yee sampling
                    # of an isotropic y-cell profile is admitted here.
                    if self.polarization == "TE_z":
                        ey = profiles["Ey"]
                        if not np.array_equal(profiles["Ex"], .5*ey + .5*np.roll(ey, 1)):
                            raise ValueError("stratified x PML requires compatible isotropic Yee material sampling")
                    continue
                samples = []
                for a in eps.values():
                    a = np.moveaxis(a,axis,0)
                    side = a[-count-1:] if right else a[:count+1]
                    if not np.all(side == side.flat[0]):
                        raise ValueError("material must be homogeneous in each PML strip and adjacent samples")
                    samples.append(side.flat[0])
                if any(x != samples[0] for x in samples):
                    raise ValueError("electric-component permittivities must agree in each PML strip")

    def profile(self, component: str, axis: int) -> np.ndarray:
        """Copy of the matched electric/magnetic damping rate (s^-1)."""
        if (component,axis) not in self._rate:
            raise ValueError("unknown component or axis")
        return np.broadcast_to(self._rate[component,axis],self.grid.shape(component)).copy()

    def active_mask(self, component: str) -> np.ndarray:
        """Copy of active damping samples at a component's own Yee locations."""
        if component not in self._layer:
            raise ValueError("unknown PML component")
        return self._layer[component].copy()

    def initial_state(self, **fields) -> PMLState:
        """Create a step-zero state with no fields inside the damping strips.

        Equal initial longitudinal splits in the undamped region are a
        deterministic representation of the physical field. Nonzero initial
        fields in a PML would need consistent auxiliary initialization and
        are deliberately rejected.
        """
        physical = self.solver.initial_state(**fields)
        for name,a in physical.fields.items():
            if np.any(a[self._layer[name]] != 0):
                raise ValueError("initial fields must be zero inside active PML")
        long = physical.fields[self._longitudinal]
        sx=.5*long
        split = {"x":sx,"y":long-sx}
        return PMLState(physical.fields,physical.step_index,split)

    def _correction(self, corrections, allowed):
        """Additional field increments after the relevant H/E curl stage."""
        if corrections is None:
            return {}
        if not isinstance(corrections,Mapping) or set(corrections)-set(allowed):
            raise ValueError(f"corrections must map components among {allowed}")
        result={}
        for name,value in corrections.items():
            a=_real_array(value,self.grid.shape(name),name)
            if np.any(a[self._layer[name]] != 0):
                raise ValueError("source corrections must be outside active PML")
            result[name]=a
        return result

    def _update(self, name, axis, old, derivative):
        decay,curl=self._coeff[name,axis]
        return decay*old+curl*derivative

    def step(self, state: PMLState, *, magnetic_correction=None, electric_correction=None) -> PMLState:
        """Advance H then E with directional PML and optional source increments.

        Array corrections (already in A/m or V/m, not current densities)
        are additive after their stage and must vanish in all active layers.
        A correction to a longitudinal component is divided equally between
        its two split subfields in the undamped region.
        """
        if not isinstance(state,PMLState):
            raise TypeError("PML stepping requires PMLState with explicit split fields")
        f=self.solver._validated(state)
        if set(state.split)!={"x","y"}:
            raise ValueError("PML split fields must contain exactly x and y")
        shape=self.grid.shape(self._longitudinal)
        sx=_real_array(state.split["x"],shape,"split x")
        sy=_real_array(state.split["y"],shape,"split y")
        if not np.array_equal(sx+sy,f[self._longitudinal]):
            raise ValueError("PML physical longitudinal field must equal its split fields")
        e_names=tuple(k for k in self.components if k.startswith("E"))
        h_names=tuple(k for k in self.components if k.startswith("H"))
        hc=self._correction(magnetic_correction,h_names)
        ec=self._correction(electric_correction,e_names)
        g=self.grid
        if self.polarization=="TM_z":
            ez=f["Ez"]
            hx=self._update("Hx",1,f["Hx"],-_forward(ez,1,g.dy))
            hy=self._update("Hy",0,f["Hy"],_forward(ez,0,g.dx))
            hx+=hc.get("Hx",0.)
            hy+=hc.get("Hy",0.)
            sx=self._update("Ez",0,sx,_backward(hy,0,g.dx))
            sy=self._update("Ez",1,sy,-_backward(hx,1,g.dy))
            if "Ez" in ec:
                sx+=.5*ec["Ez"]
                sy+=.5*ec["Ez"]
            f={"Ez":sx+sy,"Hx":hx,"Hy":hy}
        else:
            ex,ey=f["Ex"],f["Ey"]
            sx=self._update("Hz",0,sx,-_forward(ey,0,g.dx))
            sy=self._update("Hz",1,sy,_forward(ex,1,g.dy))
            if "Hz" in hc:
                sx+=.5*hc["Hz"]
                sy+=.5*hc["Hz"]
            hz=sx+sy
            ex=self._update("Ex",1,ex,_backward(hz,1,g.dy))
            ey=self._update("Ey",0,ey,-_backward(hz,0,g.dx))
            ex+=ec.get("Ex",0.)
            ey+=ec.get("Ey",0.)
            f={"Ex":ex,"Ey":ey,"Hz":hz}
        if not all(np.all(np.isfinite(a)) for a in (*f.values(),sx,sy)):
            raise FloatingPointError("nonfinite field after PML update")
        return PMLState(f,int(state.step_index)+1,{"x":sx,"y":sy})
