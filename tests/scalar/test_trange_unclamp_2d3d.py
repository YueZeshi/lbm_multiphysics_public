"""Trange is a LINEAR MAP, not a clamp — 2D parity with ax .

Blueprint item (4) of the ax thermal-defects fix: an endothermic
source may drive the normalized temperature below 0 (physical T below
``T_lo``) and an exothermic one above 1 (``T`` above ``T_hi``) with **no
rectification**, and the source bookkeeping must stay closed (mean-S slope
equals the injected per-step source).

Pre- the 2D/3D macro recovery clamped S to ``[0, 1]`` every step
(21 lines across ``LBM2D/_step_sources.py``, ``LBM2D/_evolution.py``,
``LBM3D/_evolution.py``, ``LBM3D/_step_sources.py``, introduced 5ba79707):
a uniform sink pinned the field at exactly ``S = 0.0`` (T = 400.000 K) and
43% of the injected sink vanished into the clamp (slope −1.143e-3 vs the
injected −2.000e-3, probe ``_tmp/tclamp_2d3d_probe.py``).  In-band runs are
bitwise unchanged by the removal (probe sha legs, bbcfb08 vs the unclamp
commit).

**3D legs removed (same day, later)**: the 3D clamp removal is
BLOCKED by a pre-existing solid-radiation leak — without the 12 3D clamps
``configs/park_open_3d_fex.yaml`` NaNs at step 4 (radiation_surface smeared
into pure-fluid cells + rhos≈1e-26 divisor -> TS.dS=6678).  Root cause,
evidence and the prescribed fix order:
```` — the 12 3D
clamps are restored to the archived state; 3D re-unclamps after the
radiation_surface consistency + rhos-divisor fixes land.  The 2D legs below
keep the full contract.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case

pytestmark = [pytest.mark.scalar]

SINK = 2.0e-3
STEPS = 400
BAND = (400.0, 800.0)


def _cfg(dim):
    faces = ["left", "right", "down", "up"] + (["forward", "back"] if dim == 3 else [])
    nx, ny, nz = (12, 8, 1) if dim == 2 else (8, 8, 8)
    return build_case(
        dim=dim, nx=nx, ny=ny, nz=nz, dx=1e-3, dt=1e-4,
        name=f"trange_unclamp_{dim}d", temperature=True,
        viscosity=1e-3,
        bc=dict.fromkeys(faces, "periodic"),
    )


def _run_sink(dim, sign):
    """Uniform pending dS sink/source on TF; returns (first_S, last_S) arrays."""
    lb = run_case(_cfg(dim), steps=0)
    lb.set_fluid_Trange(list(BAND))
    lb.TF.S.fill(0.5)  # 600 K, mid-band
    lb.TS.S.fill(0.5)
    lb.init_simulation()
    first = None
    for k in range(STEPS):
        lb.TF.dS.fill(sign * SINK)
        lb.step()
        if k == 0:
            first = lb.TF.S.to_numpy()
    return first, lb.TF.S.to_numpy()


def _assert_closed_ledger(s_first, s_last, sign):
    slope = (float(s_last.mean()) - float(s_first.mean())) / (STEPS - 1)
    assert abs(slope - sign * SINK) < 0.02 * SINK, (
        f"mean-S slope {slope:.3e} != injected {sign * SINK:.3e}: "
        "the recovery is silently creating or destroying energy"
    )


@pytest.fixture(autouse=True)
def _serial_env(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)


@pytest.mark.parametrize("dim", [2])
def test_endothermic_source_crosses_below_Tlo_unrectified(dim):
    """Endothermic source: T drops below T_lo linearly, ledger closed."""
    _, s_last = _run_sink(dim, -1.0)
    assert float(s_last.min()) < 0.0, (
        "endothermic sink did not drive S below 0: the [0, 1] clamp is back"
    )
    assert float(s_last.min()) != 0.0, "field pinned exactly at the floor"
    tmin = BAND[0] + float(s_last.min()) * (BAND[1] - BAND[0])
    assert tmin < BAND[0]


@pytest.mark.parametrize("dim", [2])
def test_endothermic_source_ledger_is_closed(dim):
    s_first, s_last = _run_sink(dim, -1.0)
    _assert_closed_ledger(s_first, s_last, -1.0)


@pytest.mark.parametrize("dim", [2])
def test_exothermic_source_crosses_above_Thi_unrectified(dim):
    """Exothermic source: T rises above T_hi linearly, ledger closed."""
    _, s_last = _run_sink(dim, +1.0)
    assert float(s_last.max()) > 1.0, (
        "exothermic source did not drive S above 1: the [0, 1] clamp is back"
    )
    assert float(s_last.max()) != 1.0, "field pinned exactly at the ceiling"
    tmax = BAND[0] + float(s_last.max()) * (BAND[1] - BAND[0])
    assert tmax > BAND[1]
    _assert_closed_ledger(np.full_like(s_last, 0.5), s_last, +1.0)
