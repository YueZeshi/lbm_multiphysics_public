"""Role:
    Gate the capsule union cut-cell volume fraction against the analytic circle union and refinement.
Callers:
    Unit/helper validation (no Taichi, no solver).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'scripts'/'experiments'
sys.path.insert(0,str(EXP))

from capsule_cutcell import capsule_union_volume_fraction  # noqa: E402
from packed_disk_cutcell import circle_union_volume_fraction  # noqa: E402


def test_aspect_one_matches_the_analytic_circle_union():
    dx=5e-5; nx=ny=64; radius=4e-4
    centers=[(1.0e-3,1.0e-3),(2.0e-3,1.0e-3),(1.5e-3,1.8e-3)]
    angles=np.zeros(len(centers))
    exact=circle_union_volume_fraction(nx,ny,dx,radius,centers)
    approx=capsule_union_volume_fraction(nx,ny,dx,np.asarray(centers),angles,0.0,radius,sub=16)
    assert np.abs(approx-exact).max()<0.02
    assert abs(approx.mean()-exact.mean())<2e-3


def test_single_capsule_area_and_union_bounds_converge():
    dx=2e-5; nx=ny=100; radius=1e-4; half=4e-4
    centers=np.array([[1e-3,1e-3]]); angles=np.array([0.3])
    analytic=math.pi*radius**2+4*radius*half
    coarse=capsule_union_volume_fraction(nx,ny,dx,centers,angles,half,radius,sub=4)
    fine=capsule_union_volume_fraction(nx,ny,dx,centers,angles,half,radius,sub=16)
    assert coarse.shape==(nx,ny)
    assert coarse.max()<=1.0 and fine.max()<=1.0
    assert fine.sum()*dx*dx==pytest.approx(analytic,rel=0.05)
    # two well separated capsules: the union is the sum, never the double count
    pair=np.array([[1e-3,1e-3],[1e-3,1.5e-3]])
    zero=np.array([0.0,0.0])
    both=capsule_union_volume_fraction(nx,ny,dx,pair,zero,half,radius,sub=8)
    one=capsule_union_volume_fraction(nx,ny,dx,pair[:1],zero[:1],half,radius,sub=8)
    assert both.sum()==pytest.approx(2*one.sum(),rel=1e-12)
    overlapping=np.array([[1e-3,1e-3],[1e-3,1.05e-3]])
    merged=capsule_union_volume_fraction(nx,ny,dx,overlapping,zero,half,radius,sub=8)
    assert merged.sum()<2*one.sum()
    assert merged.sum()>one.sum()


def test_invalid_inputs_fail_loudly():
    with pytest.raises(ValueError,match='nx, ny and dx'):
        capsule_union_volume_fraction(0,10,5e-5,[],[],1e-4,1e-4)
    with pytest.raises(ValueError,match='radius'):
        capsule_union_volume_fraction(10,10,5e-5,[],[],1e-4,0.0)
    with pytest.raises(ValueError,match='same length'):
        capsule_union_volume_fraction(10,10,5e-5,[(1e-4,1e-4)],[0.0,1.0],1e-4,1e-4)
    with pytest.raises(ValueError,match='sub'):
        capsule_union_volume_fraction(10,10,5e-5,[],[],1e-4,1e-4,sub=0)
