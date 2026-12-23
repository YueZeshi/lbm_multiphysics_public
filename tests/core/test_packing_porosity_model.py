"""Role:
    Gate the diameter/morphology-to-porosity model used by the particle-size variant generator.
Callers:
    Unit/helper validation (no Taichi, no solver).
"""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'scripts'/'experiments'
sys.path.insert(0,str(EXP))

from packing_porosity_model import (  # noqa: E402
    MIN_PROJECTED_FRACTION,
    RSA_PRACTICAL_MAX,
    projected_fraction,
)

D_REF=2.0e-4
F_REF=0.27980107080482663


def _pf(diameter,**kw):
    return projected_fraction(diameter,reference_diameter_m=D_REF,reference_fraction=F_REF,**kw)


def test_matched_model_is_scale_invariant_and_clipped():
    for d in (5e-5,1e-4,2e-4,5e-4):
        assert _pf(d)==pytest.approx(F_REF)
    assert _pf(1e-6,model='power',exponent=10.0)==pytest.approx(RSA_PRACTICAL_MAX)
    assert _pf(1e-2,model='power',exponent=10.0)==pytest.approx(MIN_PROJECTED_FRACTION)


def test_power_model_is_neutral_at_zero_and_monotone():
    for d in (1e-4,2e-4,3e-4):
        assert _pf(d,model='power',exponent=0.0)==pytest.approx(F_REF)
    small=_pf(1e-4,model='power',exponent=0.5)
    mid=_pf(2e-4,model='power',exponent=0.5)
    big=_pf(4e-4,model='power',exponent=0.5)
    assert small>mid>big
    # exact law below the practical ceiling
    assert _pf(1e-4,model='power',exponent=0.25)==pytest.approx(F_REF*2.0**0.25)


def test_table_model_interpolates_loglog_and_refuses_extrapolation():
    table=[(1e-4,0.32),(2e-4,F_REF),(4e-4,0.24)]
    assert _pf(1e-4,model='table',table=table)==pytest.approx(0.32)
    assert _pf(2e-4,model='table',table=table)==pytest.approx(F_REF)
    mid=_pf(math.sqrt(1e-4*2e-4),model='table',table=table)
    assert mid==pytest.approx(math.sqrt(0.32*F_REF))  # geometric mean in log-log space
    for d in (9e-5,5e-4):
        with pytest.raises(ValueError,match='outside the calibrated table'):
            _pf(d,model='table',table=table)
    with pytest.raises(ValueError,match='requires a diameter/fraction table'):
        _pf(2e-4,model='table')
    with pytest.raises(ValueError,match='at least two'):
        _pf(2e-4,model='table',table=[(1e-4,0.3)])


def test_morphology_aspect_term_is_neutral_by_default_and_monotone():
    assert _pf(2e-4,aspect_ratio=3.0)==pytest.approx(F_REF)
    assert _pf(2e-4,aspect_ratio=1.0,aspect_exponent=0.5)==pytest.approx(F_REF)
    loose=_pf(2e-4,aspect_ratio=3.0,aspect_exponent=0.5)
    assert loose<F_REF
    assert loose==pytest.approx(F_REF*3.0**-0.5)


def test_invalid_inputs_fail_loudly():
    with pytest.raises(ValueError,match='unknown porosity model'):
        _pf(2e-4,model='magic')
    for bad in (0.0,-1.0,float('nan'),float('inf')):
        with pytest.raises(ValueError):
            _pf(bad)
    with pytest.raises(ValueError,match='bounds'):
        _pf(2e-4,maximum=0.1,minimum=0.2)
    with pytest.raises(ValueError,match='aspect ratio'):
        _pf(2e-4,aspect_ratio=0.0)


def test_variant_generator_records_and_applies_the_porosity_model(tmp_path,monkeypatch):
    import generate_packed_bed_particle_size_variants as gen
    monkeypatch.setattr(gen,'OUT_CONFIG',tmp_path)
    case_path,packing_path,packing,case=gen.build_variant(250,porosity_model='power',porosity_exponent=1.0)
    meta=packing['packing']
    assert meta['porosity_model']=='power' and meta['porosity_exponent']==1.0
    expected=projected_fraction(250e-6,reference_diameter_m=meta['reference_diameter_m'],
        reference_fraction=meta['reference_realized_fraction'],model='power',exponent=1.0)
    area=(meta['x_bounds_m'][1]-meta['x_bounds_m'][0])*meta['domain_height_m']
    r=125e-6
    assert meta['requested_count']==round(expected*area/(math.pi*r*r))
    assert meta['target_matched_fraction']==pytest.approx(meta['requested_count']*math.pi*r*r/area)
    assert json.loads(case_path.read_text(encoding='utf-8'))['bed']['realized_projected_fraction']==pytest.approx(meta['target_matched_fraction'])
