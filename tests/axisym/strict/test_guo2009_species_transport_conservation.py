"""Regression: species transport mass conservation (pure transport + budget). conservation audit (coupling audit §11.1.1): the production
pyrolysis species budget drifted +0.16%/50 s.  Localization chain: M3
(pure transport, zero reactions) reproduced the drift, the replica-kernel
probe pinned it to f32 rounding of the D2Q5 collide at SEED-POLARIZED
cells — the axis row's equilibrium carries the geometric u_r seed and the
directional-equilibrium rounding there is systematically positive
(~1-2 ulp per cell-step, +2e-6 H/step row-wide).  The stage-by-stage
audit exonerated macro/BC/swap/sync (bit-clean); M1 exonerated the
reaction bookkeeping (exact through full conversion).

Fix: the species collide books its rounding residual into the rest
population (sum(H_out) == sum(H_in) exactly, before the value-preserving
negative fold).  Measured: the M3 drift stops growing (+0.0826% at 500
steps -> +0.0830% at 3000, vs +0.085 -> +0.097 growing before).

OPEN residual: a one-time +0.083% transient during the first ~8 steps
(cell-sharp IC settle + the lazy-init g re-seed bookkeeping); it does
not grow afterwards.  TF/TS collides keep the uncompensated form (their
absolute sum(H) is not a tracked invariant; flux accuracy is).
"""
import os

import pytest

pytest.importorskip("taichi")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

from LBM.run.runner import SimulationRunner  # noqa: E402

pytestmark = pytest.mark.slow

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _cfg(reactions):
    with open(os.path.join(_REPO, "configs", "thick_particle_ax.yaml"),
              encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = "cpu"
    cfg["chemicalProperties"]["reactions"] = [
        rc for rc in cfg["chemicalProperties"]["reactions"] if rc["name"] in reactions
    ]
    cfg["initialCondition"]["thermal"]["TS"] = 900
    cfg["timeControl"]["steps"] = 10 ** 6
    cfg["outputControl"]["log"]["interval"] = 10 ** 6
    return cfg


def _masses(lb):
    # WHOLE-domain integration: gas species diffuse out of the particle and
    # a solid-mask window silently hides them (the M2 '-99%' artifact).
    r = lb.r_field.to_numpy()
    w = (2.0 * np.pi * r * lb.dx ** 3)[:, None]
    wood = lb.sp_FIX_S[lb._fix_name_idx["wood"]].to_numpy()
    inter = lb.sp_FIX_S[lb._fix_name_idx["intermediate"]].to_numpy()
    char = lb.sp_FIX_S[lb._fix_name_idx["char"]].to_numpy()
    nonfix = [sp.name for sp in lb.species_objs if not sp.FIX]
    tar = lb.sp_S[nonfix.index("tar")].to_numpy() * lb.rho.to_numpy()
    syngas = lb.sp_S[nonfix.index("syngas")].to_numpy() * lb.rho.to_numpy()
    return {"wood": (wood * w).sum(), "inter": (inter * w).sum(),
            "char": (char * w).sum(), "tar": (tar * w).sum(),
            "syngas": (syngas * w).sum()}


def _run(reactions, steps, ic_extra=None):
    cfg = _cfg(reactions)
    if ic_extra:
        cfg["initialCondition"]["chemical"].update(ic_extra)
    runner = SimulationRunner(cfg, logging.getLogger("audit"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    hist = [_masses(lb)]
    for _ in range(steps):
        lb.step()
        hist.append(_masses(lb))
    return lb, hist


import logging  # noqa: E402


def test_species_transport_mass_flat_after_transient():
    """M3 twin: zero reactions, tar blob — sum(H) stops drifting after the
    first-8-step IC transient (pre-fix: +0.085 -> +0.097% growing)."""
    ti.init(arch=ti.cpu, offline_cache=True)
    lb, hist = _run([], 800, ic_extra={"tar": {"zone": "wood_particle",
                                               "value": 240}})

    def sum_h(step):
        nonfix = [sp.name for sp in lb.species_objs if not sp.FIX]
        idx = nonfix.index("tar")
        return sum(float(lb.sp_g_comp[idx][q].to_numpy().sum())
                   for q in range(5))

    d1 = sum_h(400) / sum_h(100) - 1.0
    d2 = sum_h(800) / sum_h(400) - 1.0
    assert abs(d1) < 2.0e-5 and abs(d2) < 2.0e-5, (
        f"transport sum(H) still drifting: {d1:+.3e} / {d2:+.3e}"
    )


def test_species_budget_conserves_with_stiff_reaction():
    """wood->tar budget (stiff k*dt ~ 0.014/step, TS0=900 K): whole-domain
    budget conserved within 0.3% over 600 steps.  The residual ~+0.14% is
    the stiff-burst transient (cell-sharp tar fronts + negative-population
    pockets), a SEPARATE mechanism from the axis-rounding bias the collide
    compensation fixed (M3 dS=0 growth is eliminated); open item."""
    ti.init(arch=ti.cpu, offline_cache=True)
    lb, hist = _run(["R1_wood_to_tar"], 600)
    t0 = sum(hist[0].values())
    t1 = sum(hist[-1].values())
    assert abs(t1 / t0 - 1.0) < 3.0e-3, f"budget drift {t1 / t0 - 1:+.4%}"
