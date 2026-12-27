"""Planar x-normal dielectric material sampling for the Yee reference grid."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from .yee import Grid2D


@dataclass(frozen=True)
class PlanarDielectric:
    """Piecewise-constant isotropic index in x, interfaces in metres.

    Each layer is nonmagnetic, lossless, nondispersive, and n >= 1.
    Interfaces must fall on interior x-cell faces. E_x is sampled at the
    x-cell centre (one layer); tangential E_z and E_y are sampled at the
    x vertices with arithmetic permittivity averaging across the normal
    dual volume of an interior interface. This is not an averaging rule
    for curved, oblique or subcell interfaces.

    For a periodic grid, the default uses a wrapped arithmetic average
    at x=0 (the periodic seam itself may be a second material interface).
    The explicit 'pml' seam policy instead samples the adjacent interior
    layer at the computational seam for an x-absorbing PML, which
    requires each end strip to be in its own homogeneous medium. The
    artificial wrap discontinuity must then lie behind absorbing layers;
    this policy is not a physical periodic material boundary.
    """

    interfaces_m: tuple[float, ...]
    indices: tuple[float, ...]

    def __post_init__(self):
        interfaces = tuple(self.interfaces_m)
        indices = tuple(self.indices)
        if len(indices) != len(interfaces) + 1:
            raise ValueError("one index is required for each layer")
        for x in interfaces:
            if (isinstance(x, (bool, np.bool_)) or not isinstance(x, Real)
                    or not math.isfinite(x) or x <= 0):
                raise ValueError("interfaces must be positive finite metres")
        for i, x in enumerate(interfaces[1:], 1):
            if x <= interfaces[i-1]:
                raise ValueError("interfaces must be strictly increasing")
        for n in indices:
            if (isinstance(n, (bool, np.bool_)) or not isinstance(n, Real)
                    or not math.isfinite(n) or n < 1
                    or n > math.sqrt(np.finfo(float).max)):
                raise ValueError("indices must be finite, >= 1 with finite n squared")
        object.__setattr__(self, "interfaces_m", tuple(float(x) for x in interfaces))
        object.__setattr__(self, "indices", tuple(float(n) for n in indices))

    def cell_permittivity(self, grid: Grid2D) -> np.ndarray:
        """Relative permittivity on the x cell centres (no silent snapping)."""
        edges = [0]
        for location in self.interfaces_m:
            scaled = location/grid.dx
            if not math.isfinite(scaled):
                raise ValueError("interface lies outside finite grid")
            edge = round(scaled)
            # Permit only floating-point roundoff of the same physical face.
            if (not 0 < edge < grid.nx or not math.isclose(
                    scaled, edge, rel_tol=0,
                    abs_tol=32*np.finfo(float).eps*max(1, abs(scaled)))):
                raise ValueError("interface must coincide with an interior x-cell face")
            if edge <= edges[-1]:
                raise ValueError("distinct interfaces must occupy distinct cell faces")
            edges.append(edge)
        edges.append(grid.nx)
        cells = np.empty(grid.nx, dtype=np.float64)
        for left, right, index in zip(edges[:-1], edges[1:], self.indices):
            cells[left:right] = index*index
        return cells

    def sample(self, grid: Grid2D, polarization: str, *,
               edge_sampling: str = "periodic") -> dict[str, np.ndarray]:
        """Return independently writable E-component arrays of epsilon_r."""
        if polarization not in ("TM_z", "TE_z"):
            raise ValueError("polarization must be 'TM_z' or 'TE_z'")
        if edge_sampling not in ("periodic", "pml"):
            raise ValueError("edge_sampling must be 'periodic' or 'pml'")
        if edge_sampling == "pml" and grid.boundary != "periodic":
            raise ValueError("pml seam policy is for the periodic outer grid")
        cells = self.cell_permittivity(grid)
        # Average with two half terms to avoid overflow for finite large er.
        internal = 0.5*cells[:-1] + 0.5*cells[1:]
        if grid.boundary == "pec":
            nodal = np.concatenate(([cells[0]], internal, [cells[-1]]))
        else:
            seam = (cells[0] if edge_sampling == "pml"
                    else 0.5*cells[-1] + 0.5*cells[0])
            nodal = np.concatenate(([seam], internal))
        names = ("Ez",) if polarization == "TM_z" else ("Ex", "Ey")
        return {
            name: np.broadcast_to(
                (cells if name == "Ex" else nodal)[:, None], grid.shape(name)
            ).copy()
            for name in names
        }
