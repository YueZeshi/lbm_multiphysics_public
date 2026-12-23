'''Role: pin why the capacity-gradient SOURCE cannot fix the interface enthalpy leak (audit 5.39).

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.39, scripts/experiments/
capacity_gradient_source_probe.py.

The proposal (P3 route A) was S_corr = D*grad(ln C).grad(T). Two facts make it unusable:
  1. ANALYTIC: across a fixed capacity jump with a fixed temperature gradient the discrete term
     grows as the mesh is refined instead of converging, so it cannot be a closure;
  2. MEASURED: on the archived park6 ax legs it is concentrated in the surface cells (p99/p50
     above 1e10) and its energy integral is 1e10 W against a measured transport of 10.9 J/s.
Route B (per-face capacity, an enthalpy-weighted diffusion stencil) is the remaining fix.
'''
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'experiments' / 'capacity_gradient_source_probe.py'
AX_LEGS = (ROOT / 'runs' / '_dens' / 'T783_ax5s' / 'ckpt',
           ROOT / 'runs' / '_dens' / 'T783_ax5s_dx0p80' / 'ckpt')


def _discrete_term(c_ratio, dx, d_lu=5.0e-4, jump_k=200.0):
    '''S_corr magnitude on the low-capacity side of a one-cell jump.'''
    return d_lu * (np.log(c_ratio) / dx) * (jump_k / dx) * dx


def test_the_source_grows_as_the_mesh_is_refined():
    '''A mesh-refinable closure must not diverge; this one does.'''
    coarse = abs(_discrete_term(10.0, 1.0e-3))
    fine = abs(_discrete_term(10.0, 5.0e-4))
    finer = abs(_discrete_term(10.0, 2.5e-4))
    assert fine > 1.5 * coarse, (coarse, fine)
    assert finer > 1.5 * fine, (fine, finer)


def test_the_term_dwarfs_the_affine_temperature_scale_at_the_shell():
    '''One step of the term is many times a whole step's temperature change (typical < 1 K).'''
    step_change = abs(_discrete_term(630.0, 1.0e-3, jump_k=5.0))
    assert step_change > 10.0, step_change


@pytest.mark.skipif(not all(p.exists() for p in AX_LEGS), reason='archived ax 5 s legs are not on disk')
def test_the_archived_legs_put_the_term_in_the_surface_cells(tmp_path):
    out = tmp_path / 'probe.txt'
    cmd = [sys.executable, str(SCRIPT),
           '--leg', 'ax1.0=%s:0.001:ax' % AX_LEGS[0],
           '--leg', 'ax0.8=%s:0.0008:ax' % AX_LEGS[1],
           '--out', str(out)]
    done = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding='utf-8')
    assert done.returncode == 0, done.stderr[-2000:]
    text = out.read_text(encoding='utf-8')
    assert text.count('p99/p50') == 2
    seen = 0
    for line in text.splitlines():
        if 'p50' in line and 'max' in line:
            parts = line.split()
            p50 = float(parts[parts.index('p50') + 1])
            p99 = float(parts[parts.index('p99') + 1])
            assert p50 < 1.0e-9, line
            assert p99 / p50 > 1.0e10, line
            seen += 1
    assert seen == 2, text
    assert '5.905e+09' in text, text


def test_the_probe_refuses_without_a_leg():
    done = subprocess.run([sys.executable, str(SCRIPT)], cwd=str(ROOT),
                          capture_output=True, text=True, encoding='utf-8')
    assert done.returncode == 2
    assert 'NO TEETH' in done.stdout
