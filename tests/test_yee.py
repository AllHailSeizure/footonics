"""Independent hand-computed Yee steps and contract checks."""

import numpy as np
import pytest

from footonics.fdtd import C0, MU0, Grid2D, Yee2D, YeeState
from footonics.fdtd.yee import CFL_SAFETY_FACTOR

Z0 = MU0 * C0


def test_rectangular_periodic_tm_step():
    # dx=2, dy=3 m, c*dt=0.6 m, er=2: dimensionless curl factors
    # (0.3,0.2), with H'=Z0 H. Entries calculated by hand with wraparound.
    solver = Yee2D(Grid2D(3, 2, 2, 3, 0.6/C0), "TM_z", 2)
    state = solver.initial_state(
        Ez=[[1, 3], [2, -1], [4, 0]],
        Hx=np.array([[.5, 0], [1, 2], [-1, 3]])/Z0,
        Hy=np.array([[0, 1], [-2, 3], [1, 0]])/Z0,
    )
    before = {k: v.copy() for k, v in state.fields.items()}
    actual = solver.step(state)
    # For example Hx'(0,0)=.5-.2*(3-1)=.1;
    # Hy'(0,0)=0+.3*(2-1)=.3; wrapping gives Hy'(2,0)=.1.
    # Ez(0,0)=1+(.3*(.3-.1)-.2*(.1-.4))/2=1.06.
    np.testing.assert_allclose(actual.fields["Hx"]*Z0,
                               [[.1, .4], [1.6, 1.4], [-.2, 2.2]], atol=1e-14)
    np.testing.assert_allclose(actual.fields["Hy"]*Z0,
                               [[.3, -.2], [-1.4, 3.3], [.1, .9]], atol=1e-14)
    np.testing.assert_allclose(actual.fields["Ez"],
                               [[1.06, 2.805], [1.725, -.455], [4.465, -.6]], atol=1e-14)
    assert actual.step_index == 1
    for name in before:
        assert np.array_equal(state.fields[name], before[name])
        assert actual.fields[name].dtype == np.float64


def test_rectangular_periodic_te_step():
    # Distinct epsilon samples at Ex/Ey exercise separate material coefficients.
    solver = Yee2D(Grid2D(3, 2, 2, 3, 0.6/C0), "TE_z",
                   {"Ex": 2, "Ey": 3})
    state = solver.initial_state(
        Ex=[[1, 3], [2, -1], [4, 0]], Ey=[[0, 1], [-2, 3], [1, 0]],
        Hz=np.array([[.5, 0], [1, 2], [-1, 3]])/Z0,
    )
    actual = solver.step(state)
    # Hz'(0,0)=.5+.2*(3-1)-.3*(-2-0)=1.5;
    # Ex(0,0)=1+.2*(1.5-(-1))/2=1.25;
    # Ey(0,0)=0-.3*(1.5-(-1.5))/3=-.3.
    np.testing.assert_allclose(actual.fields["Hz"]*Z0,
                               [[1.5, -1], [-.5, 3.5], [-1.5, 3.5]], atol=1e-14)
    np.testing.assert_allclose(actual.fields["Ex"],
                               [[1.25, 2.75], [1.6, -.6], [3.5, .5]], atol=1e-14)
    np.testing.assert_allclose(actual.fields["Ey"],
                               [[-.3, 1.45], [-1.8, 2.55], [1.1, 0]], atol=1e-14)


@pytest.mark.parametrize("mode", ["TM_z", "TE_z"])
def test_pec_boundary_geometry_and_invariants(mode):
    grid = Grid2D(3, 2, 2, 3, 0.6/C0, "pec")
    solver = Yee2D(grid, mode)
    rng = np.random.default_rng(123)
    fields = {name: rng.normal(size=grid.shape(name)) for name in solver.components}
    if mode == "TM_z":
        assert [grid.shape(c) for c in solver.components] == [(4, 3), (4, 2), (3, 3)]
        fields["Ez"][[0, -1], :] = 0
        fields["Ez"][:, [0, -1]] = 0
        for name in ("Hx", "Hy"):
            fields[name] /= Z0
    else:
        assert [grid.shape(c) for c in solver.components] == [(3, 3), (4, 2), (3, 2)]
        fields["Ex"][:, [0, -1]] = 0
        fields["Ey"][[0, -1], :] = 0
        fields["Hz"] /= Z0
    state = solver.initial_state(**fields)
    gauss, energy = solver.gauss_residual(state), solver.energy(state)
    assert energy > 0
    for _ in range(10):
        state = solver.step(state)
    assert solver.energy(state) == pytest.approx(energy, rel=1e-13)
    np.testing.assert_allclose(solver.gauss_residual(state), gauss,
                               atol=np.max(np.abs(gauss))*1e-13)
    if mode == "TM_z":
        assert np.all(state.fields["Ez"][[0, -1], :] == 0)
        assert np.all(state.fields["Ez"][:, [0, -1]] == 0)
        # The normal magnetic flux cannot change at PEC boundary.
        np.testing.assert_array_equal(state.fields["Hx"][[0,-1],:], fields["Hx"][[0,-1],:])
        np.testing.assert_array_equal(state.fields["Hy"][:,[0,-1]], fields["Hy"][:,[0,-1]])
    else:
        assert np.all(state.fields["Ex"][:, [0, -1]] == 0)
        assert np.all(state.fields["Ey"][[0, -1], :] == 0)


@pytest.mark.parametrize("change", [
    {"nx": 1}, {"ny": 2.5}, {"nx": True}, {"dx": 0}, {"dy": -1},
    {"dx": float("inf")}, {"dt": float("nan")}, {"dt": False}, {"boundary": "open"},
])
def test_invalid_grid(change):
    kwargs = dict(nx=3, ny=4, dx=1.0, dy=2.0, dt=1e-10)
    kwargs.update(change)
    with pytest.raises(ValueError):
        Grid2D(**kwargs)


def test_material_and_cfl_validation():
    grid = Grid2D(3, 4, 1.0, 2.0, 1e-10)
    for invalid in (0, np.nan, np.inf, 1+2j, "1", True,
                    np.ones((3, 4)), {"Ez": np.ones((2, 4))}, {"Hx": 2}):
        with pytest.raises(ValueError):
            Yee2D(grid, "TM_z", invalid)
    with pytest.raises(ValueError):
        Yee2D(grid, "TE_z", {"Ex": 2})
    vacuum = Yee2D(grid, "TM_z")
    assert vacuum.cfl_limit == pytest.approx(1 / (C0*np.sqrt(1+1/4)))
    with pytest.raises(ValueError, match="CFL"):
        Yee2D(Grid2D(3, 4, 1, 2, vacuum.cfl_limit), "TM_z")
    with pytest.raises(ValueError, match="CFL"):
        Yee2D(Grid2D(3, 4, 1, 2, (CFL_SAFETY_FACTOR+.01)*vacuum.cfl_limit), "TM_z")
    slow = Yee2D(Grid2D(3, 4, 1, 2, vacuum.cfl_limit), "TM_z", 4)
    assert slow.cfl_limit == pytest.approx(2*vacuum.cfl_limit)
    array = np.full((3,4), 2.0)
    solver = Yee2D(grid, "TM_z", {"Ez": array})
    array[:] = 9
    solver.epsilon_r["Ez"][:] = 8
    assert np.all(solver.epsilon_r["Ez"] == 2)


def test_state_rejects_wrong_values_and_pec_violation():
    solver = Yee2D(Grid2D(3, 4, 1, 2, 1e-10, "pec"), "TM_z")
    for fields in ({"Ez": np.ones((4, 5))}, {"Ez": np.zeros((3,4))},
                   {"Hx": np.full((4,4), np.nan)}, {"Hz": np.zeros((3,4))}):
        with pytest.raises(ValueError):
            solver.initial_state(**fields)
    state = solver.initial_state()
    with pytest.raises(ValueError):
        solver.step(YeeState(state.fields, -1))
    state.fields["Ez"][0, 0] = 1
    with pytest.raises(ValueError, match="PEC"):
        solver.step(state)
