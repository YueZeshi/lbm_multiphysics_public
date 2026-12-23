"""Role:
    Gate the 2D capsule (fibre-like) RSA generator and its area/perimeter bookkeeping.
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

from random_capsule_rsa import (  # noqa: E402
    capsule_area,
    capsule_half_segment,
    capsule_perimeter,
    random_sequential_adsorption_capsules,
    segment_distance,
)


def test_segment_distance_degenerate_and_crossing_cases():
    assert segment_distance((0.0,0.0),(0.0,0.0),(3.0,0.0),(3.0,0.0))==pytest.approx(3.0)
    assert segment_distance((0.0,0.0),(1.0,0.0),(0.5,-1.0),(0.5,1.0))==pytest.approx(0.0)
    assert segment_distance((0.0,0.0),(1.0,0.0),(0.0,2.0),(1.0,2.0))==pytest.approx(2.0)
    assert segment_distance((0.0,0.0),(0.0,1.0),(3.0,0.5),(4.0,0.5))==pytest.approx(3.0)


def test_capsule_measures_reduce_to_the_disk_at_aspect_one():
    r=1.5e-4
    assert capsule_half_segment(r,1.0)==0.0
    assert capsule_area(r,1.0)==pytest.approx(math.pi*r*r)
    assert capsule_perimeter(r,1.0)==pytest.approx(2*math.pi*r)
    with pytest.raises(ValueError,match='aspect ratio'):
        capsule_half_segment(r,0.5)
    # long-fibre limit: the two long sides dominate, so perimeter/area tends to 1/r
    ratio=capsule_perimeter(r,1000.0)/capsule_area(r,1000.0)
    assert ratio==pytest.approx(1.0/r,rel=1e-2)


def test_rsa_capsules_do_not_overlap_are_deterministic_and_domain_checked():
    w=h=2e-3;r=5e-5;aspect=5.0
    c1,a1,m1=random_sequential_adsorption_capsules(w,h,r,aspect,4000,seed=7,stall_attempts=0)
    c2,a2,m2=random_sequential_adsorption_capsules(w,h,r,aspect,4000,seed=7,stall_attempts=0)
    assert m1['count']>0
    assert np.array_equal(c1,c2) and np.array_equal(a1,a2)
    assert m1['realized_projected_fraction']==pytest.approx(m1['count']*capsule_area(r,aspect)/(w*h))
    half=capsule_half_segment(r,aspect)
    for i in range(len(c1)):
        for j in range(i):
            d=segment_distance((c1[i,0]-half*math.cos(a1[i]),c1[i,1]-half*math.sin(a1[i])),
                               (c1[i,0]+half*math.cos(a1[i]),c1[i,1]+half*math.sin(a1[i])),
                               (c1[j,0]-half*math.cos(a1[j]),c1[j,1]-half*math.sin(a1[j])),
                               (c1[j,0]+half*math.cos(a1[j]),c1[j,1]+half*math.sin(a1[j])))
            assert d>=2*r*(1-1e-9)
    with pytest.raises(ValueError,match='domain'):
        random_sequential_adsorption_capsules(4e-4,4e-4,r,aspect,100,seed=1)
