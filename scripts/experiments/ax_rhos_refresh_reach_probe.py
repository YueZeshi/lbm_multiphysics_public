"""ax_rhos_refresh_reach_probe.py -- does the rhos refresh REACH the OF 688 K legs?

THE QUESTION .  ``DSH_AX_REFRESH_RHOS`` defaults ON and is documented as
making ``rhos`` follow the solid FIX book.  The write lives inside ``if env:`` with
``env = _evo_mask > 0``, and ``_evo_mask`` is populated ONLY by
``set_porosity_evolution`` / ``set_darcy_udf`` -- i.e. only when the config declares
``initialCondition.solid.<zone>.porosityEvolution`` / ``darcyUdf``
(``app.py:1156`` / ``:1172``).  The whole ``ax_ofcp_T688_*`` family declares NEITHER,
so the probe asks the only question that matters for that family: can the refresh
write ``rhos`` there at all?

THE ANSWER (measured, not inferred): it cannot.  On
``configs/ax_ofcp_T688_rhosfix.yaml``::

    poro_evo=False  darcy_udf_on=False  _ab_refresh_rhos=True  evo_refresh_interval=1
    _evo_mask>0 cells = 0   solid>0 cells = 281
    before: median rhos/Sum = 1
    after : median rhos/Sum = 1.42857
    rhos moved  : False  max|drhos| = 0
    solid moved : False
    Sum fell by : 1.42857

The refresh runs every step and writes NOTHING while the solid-FIX sum falls, so those
legs keep the stale divisor -- ``rhos/Sum(solid FIX)`` reads 4.048 on the archived
baseline ``ckpt_ofcp_T688`` and 4.418 on ``ckpt_ofcp_T688_rhosfix`` at t = 1201 s
(15-leg spread 4.01..4.56).  The flag's only live effect is the standalone-darcy case
(``darcy_udf_on`` without ``poro_evo``).  Making the refresh reach these legs is an open
item -- see ```` section
1.1.

METHOD, mirroring ``tests/axisym/test_ax_evo_refresh_device.py``: run a few steps, knock
30 % off one ``is_solid`` FIX species inside the solid envelope, step twice, then compare
``rhos`` against the solid-FIX sum.  A frozen field is the finding, so the probe also
reports that the sum actually FELL (otherwise "rhos did not move" would be vacuous).

Prints are ASCII only -- the Windows console is GBK, and a non-encodable literal throws
after all the work is done (see the ``_gbk_print_scan.py`` rule in CONTRIBUTING.md).

Origin: first written as ``_tmp/probe_rhosfix_reach.py`` (the commit messages of
``7e657951`` / ``04011eea`` cite that path); this is the version-controlled copy, made
location-independent so it runs from any working directory.
"""
import os
import sys
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

CFG = "configs/ax_ofcp_T688_rhosfix.yaml"
KNOCK = 0.7  # keep this fraction of the knocked species inside the envelope


def _cfg():
    cfg = YAML(typ="safe").load(open(CFG, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = 0.02  # ~4 steps at DT = 5e-3 s
    out = cfg.setdefault("outputControl", {})
    for key in ("vtk", "snapshot"):
        if key in out:
            out[key]["interval"] = 10**9
            if "clear" in out[key]:
                out[key]["clear"] = False  # never rmtree a campaign output directory
    cfg.pop("sampling", None)
    return cfg


def _solid_fix_indices(lb):
    """FIX-species indices whose species is tagged ``is_solid`` (the kernel's loop)."""
    idx, fix_k = [], 0
    for sp in lb.species_objs:
        if sp.FIX:
            if getattr(sp, "is_solid", False):
                idx.append(fix_k)
            fix_k += 1
    return idx


def _rho_sol(lb, idx):
    """Sum of the is_solid FIX densities, in the kernel's order."""
    total = None
    for k in idx:
        a = lb.sp_FIX_S[k].to_numpy()
        total = a if total is None else total + a
    return total


def main() -> int:
    from LBM.app import run_case

    lb = run_case(_cfg())
    print(f"poro_evo={lb.poro_evo}  darcy_udf_on={lb.darcy_udf_on}  "
          f"_ab_refresh_rhos={lb._ab_refresh_rhos}  "
          f"evo_refresh_interval={lb.evo_refresh_interval}")
    n_mask = int((lb._evo_mask.to_numpy() > 0).sum())
    print(f"_evo_mask>0 cells = {n_mask}   "
          f"solid>0 cells = {int((lb.solid.to_numpy() > 0).sum())}")

    idx = _solid_fix_indices(lb)
    print(f"is_solid FIX species indices = {idx}")
    if not idx:
        print("VERDICT: no is_solid FIX species -> probe cannot run")
        return 2

    solid = lb.solid.to_numpy()
    env = solid > 0
    rhos0 = lb.rhos.to_numpy().copy()
    s0 = _rho_sol(lb, idx)
    print(f"before: median rhos/Sum = {np.median(rhos0[env] / np.maximum(s0[env], 1e-30)):.6g}")

    a = lb.sp_FIX_S[idx[0]].to_numpy()
    a[env] *= KNOCK  # inject a conversion, as the refresh gate does
    lb.sp_FIX_S[idx[0]].from_numpy(a.astype(np.float32))

    for _ in range(2):
        lb.step()

    solid2 = lb.solid.to_numpy()
    rhos2 = lb.rhos.to_numpy()
    s2 = _rho_sol(lb, idx)
    fell = float(np.median(s0[env] / np.maximum(s2[env], 1e-30)))
    moved = not np.array_equal(rhos0, rhos2)
    print(f"after : median rhos/Sum = {np.median(rhos2[env] / np.maximum(s2[env], 1e-30)):.6g}")
    print(f"rhos moved  : {moved}  max|drhos| = {float(np.max(np.abs(rhos2 - rhos0))):.6g}")
    print(f"solid moved : {not np.array_equal(solid, solid2)}")
    print(f"Sum fell by : {fell:.6g}")

    # Liveness first: a frozen field on a frozen state would prove nothing.
    if fell <= 1.0 + 1e-6:
        print("VERDICT: INVALID -- the solid-FIX sum did not fall, so 'rhos did not "
              "move' is vacuous")
        return 2
    if not moved:
        print(f"VERDICT: the refresh does NOT reach this leg (mask cells = {n_mask}); "
              f"rhos stays frozen while the solid burns down -- the stale divisor is "
              f"still in force")
        return 0
    print("VERDICT: the refresh DOES reach this leg -- rhos followed the solid FIX book")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
