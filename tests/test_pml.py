"""Analytic lattice packet tests for matched directional damping."""
import math
import numpy as np
import pytest

from footonics.fdtd import C0, EPSILON0, MU0, Grid2D, Yee2D
from footonics.fdtd.pml import PML2D, PMLState


def _grid(nx=48,ny=48,dx=1e-7,dy=1.1e-7):
    return Grid2D(nx,ny,dx,dy,.7/(C0*math.hypot(1/dx,1/dy)),boundary="periodic")


@pytest.mark.parametrize("polarization",["TM_z","TE_z"])
def test_zero_thickness_matches_original_yee(polarization):
    base=Yee2D(_grid(12,10),polarization)
    wrapped=PML2D(base,thickness_x=0,thickness_y=0)
    rng=np.random.default_rng(330)
    fields={k:rng.normal(size=(12,10))* (1 if k.startswith("E") else 1/377)
            for k in base.components}
    plain=base.initial_state(**fields); pml=wrapped.initial_state(**fields)
    for _ in range(5):
        plain=base.step(plain); pml=wrapped.step(pml)
    for k in base.components:
        np.testing.assert_allclose(pml.fields[k],plain.fields[k],atol=1e-13,rtol=1e-12)


def test_profiles_match_staggering_and_validate_material():
    base=Yee2D(_grid(),"TM_z")
    pml=PML2D(base,thickness_x=12,thickness_y=0)
    e=pml.profile("Ez",0)[:,0]; h=pml.profile("Hy",0)[:,0]
    assert e[0]>h[0]>e[1]>h[1]>0
    assert e[12]==0 and h[12]==0
    assert np.all(pml.profile("Hx",1)==0)
    eps=np.ones((48,48)); eps[24:]=2.25
    PML2D(Yee2D(_grid(),"TM_z",epsilon_r={"Ez":eps}),thickness_x=12,thickness_y=0)
    eps[4,4]=2
    with pytest.raises(ValueError,match="homogeneous"):
        PML2D(Yee2D(_grid(),"TM_z",epsilon_r={"Ez":eps}),thickness_x=12,thickness_y=0)
    with pytest.raises(ValueError,match="steep"):
        PML2D(base,thickness_x=2,thickness_y=0)
    with pytest.raises(ValueError,match="zero inside"):
        pml.initial_state(Ez=np.ones((48,48)))
    corrections=np.zeros((48,48)); corrections[1,22]=1
    with pytest.raises(ValueError,match="outside"):
        pml.step(pml.initial_state(),electric_correction={"Ez":corrections})


def _packet(base, centre, kx0, ky, width):
    """Exact homogeneous Yee Fourier modes, not a solver-generated source.

    Every positive-kx spatial mode has its own discrete omega and
    impedance, including E integer/H preceding half-step and spatial
    staggering. An exponentially small tail is cropped outside a
    compact initial support, identically for reference and PML.
    """
    g=base.grid; x=np.arange(g.nx)*g.dx; y=np.arange(g.ny)*g.dy
    kx=2*np.pi*np.fft.fftfreq(g.nx,g.dx)
    amplitude=np.fft.fft(np.exp(-.5*((x-centre)/width)**2+1j*kx0*(x-centre)))
    amplitude[kx<=0]=0
    khx=2*np.sin(kx*g.dx/2)/g.dx; khy=2*np.sin(ky*g.dy/2)/g.dy
    omega=2/g.dt*np.arcsin(np.clip(.5*C0*g.dt*np.sqrt(khx**2+khy**2),0,1))
    wh=2*np.sin(omega*g.dt/2)/g.dt
    safe=np.where(wh>0,wh,1.)
    Z=math.sqrt(MU0/EPSILON0)
    def field(factor, ox, oy, magnetic):
        phase=np.exp(1j*(kx*ox*g.dx+(omega*g.dt/2 if magnetic else 0)))
        mode=np.fft.ifft(amplitude*factor*phase)
        value=np.real(mode[:,None]*np.exp(1j*ky*(y+oy*g.dy))[None,:])
        pos=x+ox*g.dx
        value[abs(pos-centre)>6*width,:]=0
        return value
    if base.polarization=="TM_z":
        return {"Ez":field(1,0,0,False),
                "Hx":field(khy/(MU0*safe),0,.5,True),
                "Hy":field(-khx/(MU0*safe),.5,0,True)}
    return {"Hz":field(1/Z,.5,.5,True),
            "Ex":field(-khy/(EPSILON0*safe*Z),.5,0,False),
            "Ey":field(khx/(EPSILON0*safe*Z),0,.5,False)}


def reflection_case(polarization, frequency_ratio=1., angle_deg=0., cells_per_lambda=24,
                    physical_thickness_lambda=1.5):
    """Independent larger-domain reference subtraction, amplitude->power.

    Longitudinal field at a fixed vacuum plane is projected on the
    periodic transverse mode and Fourier analyzed at the requested
    frequency. At the same angle in the same medium, opposite normal
    wavevector signs have equal admittance magnitude, so squared ratio
    of reflected to incident modal field amplitudes is a power ratio.
    """
    lambda0=1e-6; f0=C0/lambda0; frequency=frequency_ratio*f0
    dx=lambda0/cells_per_lambda
    theta=math.radians(angle_deg)
    ky=2*np.pi*frequency/C0*math.sin(theta)
    if ky:
        ly=2*np.pi/ky; ny=math.ceil(ly/dx); dy=ly/ny
    else:
        ny=4;dy=dx
    nx=32*cells_per_lambda; count=round(physical_thickness_lambda*cells_per_lambda)
    dt=.7/(C0*math.hypot(1/dx,1/dy))
    base=Yee2D(Grid2D(nx,ny,dx,dy,dt),polarization)
    pml=PML2D(base,thickness_x=count,thickness_y=0)
    wh=2*math.sin(math.pi*frequency*dt)/dt
    khy=2*math.sin(ky*dy/2)/dy
    khx=math.sqrt((wh/C0)**2-khy**2)
    kx=2/dx*math.asin(.5*khx*dx)
    # Compact pulse centred at 12 wavelengths, sigma=1.3 lambda0.
    initial=_packet(base,12*lambda0,kx,ky,1.3*lambda0)
    state=pml.initial_state(**initial)
    # The larger periodic reference cannot return from its seam during the
    # recorded window, and starts with bitwise equal sampled fields inside
    # the smaller domain, not a separately normalized source.
    ref=Yee2D(Grid2D(3*nx,ny,dx,dy,dt),polarization)
    refstate=ref.initial_state(**{k:np.pad(a,((nx,nx),(0,0))) for k,a in initial.items()})
    # Numerical group velocity of the chosen Fourier mode.
    vx=C0*C0*math.sin(kx*dx)/(dx*wh*math.cos(math.pi*frequency*dt))
    monitor=24*cells_per_lambda
    steps=math.ceil((2*(nx*dx-12*lambda0)+6*lambda0)/(vx*dt))
    component="Ez" if polarization=="TM_z" else "Hz"
    oy=.0 if polarization=="TM_z" else .5
    transverse=np.exp(-1j*ky*(np.arange(ny)+oy)*dy)/ny
    incident=0j; difference=0j
    for n in range(steps):
        state=pml.step(state)
        refstate=ref.step(refstate)
        sample=state.fields[component][monitor]@transverse
        baseline=refstate.fields[component][nx+monitor]@transverse
        phase=np.exp(2j*np.pi*frequency*dt*(n+1))
        incident+=baseline*phase
        difference+=(sample-baseline)*phase
    assert abs(incident)>1e-6
    return abs(difference/incident)**2


@pytest.mark.parametrize("polarization",["TM_z","TE_z"])
def test_reflection_normal_against_large_domain(polarization):
    assert reflection_case(polarization,1.,0.,20)<1e-4


@pytest.mark.parametrize("polarization",["TM_z","TE_z"])
def test_corner_pulse_long_time_bounded_and_decays(polarization):
    base=Yee2D(_grid(88,88,1e-7,1e-7),polarization)
    pml=PML2D(base,thickness_x=16,thickness_y=16)
    x,y=np.meshgrid(np.arange(88)-43.5,np.arange(88)-43.5,indexing="ij")
    r2=x*x+y*y
    pulse=(1-r2/32.)*np.exp(-r2/32.)
    pulse[r2>15**2]=0
    Z=math.sqrt(MU0/EPSILON0)
    longitudinal="Ez" if polarization=="TM_z" else "Hz"
    state=pml.initial_state(**{longitudinal:pulse if polarization=="TM_z" else pulse/Z})
    def norm(s):
        return sum(float(np.sum(a*a))*(1 if k.startswith("E") else Z*Z) for k,a in s.fields.items())
    initial=norm(state); peak=initial
    for step in range(1600):
        state=pml.step(state)
        energy=norm(state)
        peak=max(peak,energy)
        if step==799:
            tail=energy
    assert peak<2*initial
    assert norm(state)<1e-4*initial
    assert norm(state)<tail+1e-7*initial
    assert np.max(abs(state.split["x"]))<np.max(abs(pulse))*2
    assert np.max(abs(state.split["y"]))<np.max(abs(pulse))*2


def test_split_restart_and_stage_corrections():
    base=Yee2D(_grid(),"TM_z"); pml=PML2D(base,thickness_x=12,thickness_y=0)
    initial=pml.initial_state()
    kick=np.zeros((48,48)); kick[23,21]=1.
    state=pml.step(initial,electric_correction={"Ez":kick})
    np.testing.assert_array_equal(state.fields["Ez"],kick)
    np.testing.assert_array_equal(state.split["x"]+state.split["y"],kick)
    assert np.all(initial.fields["Ez"]==0)
    continued=pml.step(state)
    restored=PMLState({k:a.copy() for k,a in state.fields.items()},state.step_index,
                      {k:a.copy() for k,a in state.split.items()})
    restarted=pml.step(restored)
    for k in base.components:
        np.testing.assert_array_equal(continued.fields[k],restarted.fields[k])
    bad=PMLState(state.fields,state.step_index,{"x":np.zeros_like(kick),"y":np.zeros_like(kick)})
    with pytest.raises(ValueError,match="equal"):
        pml.step(bad)
