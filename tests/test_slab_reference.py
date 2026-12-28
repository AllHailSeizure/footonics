"""Continuum reference validation of the independently discrete slab solver."""
import math

import numpy as np
import pytest

from footonics.fdtd.yee import C0, EPSILON0, MU0
from footonics.reference.slab import slab_modes
from footonics.waveguide import solve_modes

WL = 1.55e-6
F = C0/WL
# Fixed across rungs; six-wavelength asymmetric cladding chosen from the
# continuum decay requirement (the 3-wavelength second p mode is unresolved).
CASES = (
    ("single",1.,1.5,1.,.375,3,1),
    ("multi",1.,1.5,1.,.875,3,2),
    ("asym",1.,1.5,1.33,1.125,6,2),
)


def _sample_case(case, cpw, pol, *, double=False):
    _,nl,nc,nr,width,clad,count=case
    c=int(clad*cpw)*(2 if double else 1)
    w=int(width*cpw)
    er=np.r_[np.full(c,nl**2),np.full(w,nc**2),np.full(c,nr**2)]
    dy=WL/cpw
    result=solve_modes(er,dy,F,pol)
    ref=slab_modes(nl,nc,nr,width*WL,F,pol)
    assert len(ref)==len(result.guided)==count
    assert not result.unresolved
    rows=[]
    for m,b in zip(result.guided,ref):
        x=(m.y_vertices_m if pol=="TM_z" else m.y_centres_m)-c*dy
        v=m.fields["Ez" if pol=="TM_z" else "Hz"]
        g=b.profile(x)
        wt=np.ones_like(x) if pol=="TM_z" else 1/er
        if pol=="TM_z":
            wt[[0,-1]]*=0.5 # endpoints are half dual cells
        overlap=abs(np.vdot(v*wt,g))/math.sqrt(np.vdot(v*wt,v).real*np.vdot(g*wt,g).real)
        # Independent continuum normalization projected on the sampling grid;
        # separately integrate the actual numerical forward Poynting flux.
        p=dy*np.sum(g*g*wt)*b.beta_rad_m/(4*math.pi*F*(MU0 if pol=="TM_z" else EPSILON0))
        if pol=="TM_z":
            p_num=-0.5*dy*np.vdot(m.fields["Hy"]*wt,v).real
        else:
            p_num=0.5*dy*np.vdot(v,m.fields["Ey"]).real
        # Independent physical nodes inside the core. Ignore exact-zero
        # samples at crossing; do not count sign changes in tiny tails.
        core=v[(x>0)&(x<b.width_m)].real
        core=core[abs(core)>1e-9*np.max(abs(core))]
        nodes=np.count_nonzero(core[1:]*core[:-1]<0)
        assert nodes==b.order
        assert m.parity==b.parity
        # Measure evanescent decay away from wall/core. Fine accuracy of
        # derivative slope is compared to physical continuum, not q from
        # the eigensolver. Use one-wavelength range, avoiding underflow.
        mask=(x>=-1.25*WL)&(x<=-.25*WL)
        right=(x>=b.width_m+.25*WL)&(x<=b.width_m+1.25*WL)
        left_rate=np.polyfit(x[mask],np.log(abs(v[mask])),1)[0]
        right_rate=-np.polyfit(x[right],np.log(abs(v[right])),1)[0]
        tail=max(abs(left_rate/b.decay_left_rad_m-1),abs(right_rate/b.decay_right_rad_m-1))
        rows.append({"order":b.order,"n_ref":b.effective_index,"n_numeric":m.effective_index,
                     "index_error":abs(m.effective_index-b.effective_index)/b.effective_index,
                     "overlap":float(overlap),"analytic_sampled_power":float(p),
                     "numeric_power":float(p_num),"max_tail_relative_error":float(tail)})
    if count==2:
        # Orthogonality in the physical scalar inner product used by the
        # continuum wave equation, checked directly on independently sampled
        # analytical profiles and discrete modes. Distinct beta modes.
        v0=result.guided[0].fields["Ez" if pol=="TM_z" else "Hz"]
        v1=result.guided[1].fields["Ez" if pol=="TM_z" else "Hz"]
        z0,z1=ref[0].profile(x),ref[1].profile(x)
        def normalized_overlap(a,b):
            return abs(np.vdot(wt*a,b))/math.sqrt(np.vdot(wt*a,a).real*np.vdot(wt*b,b).real)
        assert normalized_overlap(v0,v1)<1e-9
        if cpw==64 and double:
            assert normalized_overlap(z0,z1)<0.005
    return rows


@pytest.mark.parametrize("case",CASES,ids=[c[0] for c in CASES])
@pytest.mark.parametrize("pol",["TM_z","TE_z"])
def test_continuum_refinement_and_boundary(case,pol):
    rows={r:_sample_case(case,r,pol) for r in (16,32,64)}
    fine=rows[64]
    doubled=_sample_case(case,64,pol,double=True)
    for c,m,f,d in zip(rows[16],rows[32],fine,doubled):
        # All recorded numerical errors remain visible for verification.
        assert f["index_error"]<=0.002
        assert f["overlap"]>=0.995
        assert abs(f["numeric_power"]-1)<=0.005
        assert abs(f["analytic_sampled_power"]-1)<=0.005
        assert f["max_tail_relative_error"]<=0.02
        assert d["index_error"]<=0.002
        assert d["overlap"]>=0.995
        assert abs(f["n_numeric"]-d["n_numeric"])/d["n_ref"]<=0.0002
        assert f["index_error"]<c["index_error"] # no universal p claim
        assert f["index_error"]<m["index_error"]


@pytest.mark.parametrize("pol",["TM_z","TE_z"])
def test_symmetric_cutoff_and_near_cutoff_qualification(pol):
    cutoff=WL/(2*math.sqrt(1.5**2-1))
    assert len(slab_modes(1,1.5,1,cutoff*(1-1e-4),F,pol))==1
    assert len(slab_modes(1,1.5,1,cutoff,F,pol))==1
    assert len(slab_modes(1,1.5,1,cutoff*(1+1e-4),F,pol))==2
    # Fixed-grid example just above cutoff, short cladding cannot resolve the
    # second mode. Whether the PEC box loses it or returns it as unresolved,
    # it must never claim two usable bound modes.
    cpw=64; w=29; c=64
    er=np.r_[np.ones(c),np.full(w,2.25),np.ones(c)]
    ref=slab_modes(1,1.5,1,w*WL/cpw,F,pol)
    assert len(ref)==2
    assert ref[1].decay_right_rad_m*WL<5
    solution=solve_modes(er,WL/cpw,F,pol)
    assert len(solution.guided)<=1


@pytest.mark.parametrize("pol",["TM_z","TE_z"])
def test_asymmetric_three_layer_direct_interface_matching(pol):
    for mode in slab_modes(1.,1.5,1.33,1.125*WL,F,pol):
        h=mode.h_rad_m; d=mode.width_m; phi=mode.phase_left_rad
        # Direct boundary conditions, not the phase residual used by bisection.
        a=math.cos(phi)
        b=math.cos(h*d-phi)
        q_left=h*math.sin(phi)
        q_right=-h*math.sin(h*d-phi)
        ep_l,ep_c,ep_r=(1.,1.5**2,1.33**2) if pol=="TE_z" else (1.,1.,1.)
        assert q_left/ep_c==pytest.approx(mode.decay_left_rad_m*a/ep_l,rel=1e-12)
        assert q_right/ep_c==pytest.approx(-mode.decay_right_rad_m*b/ep_r,rel=1e-12)
        np.testing.assert_allclose(mode.profile([0,d]),mode.amplitude*np.array([a,b]))
