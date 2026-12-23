"""ax_gasifier_dS_probe.py — dump the per-cell dS vectors of the ax gasifier.

One cell, one step.  Reads the FIX / non-FIX source vectors the reaction layer
produced and prints them against the stoichiometry, so a wrong bookkeeping
branch is visible as a number instead of inferred from a field map.

    python scripts/experiments/ax_gasifier_dS_probe.py \
        --config configs/studies/biomass_gasifier_ax.yaml [--cell 0 40]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import taichi as ti
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from LBM.app import run_case  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=ROOT / "configs/studies/biomass_gasifier_ax.yaml")
    ap.add_argument("--cell", type=int, nargs=2, default=(0, 40),
                    metavar=("I", "J"), help="radial / axial cell (default: mid-bed)")
    args = ap.parse_args()

    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f32)
    cfg = YAML(typ="safe").load(args.config.read_text(encoding="utf-8"))

    # endTime -> a single step: run_case builds + initialises, we step once.
    cfg["timeControl"]["endTime"] = float(cfg["timeControl"]["DT"]) * 2.0
    lb = run_case(cfg, steps=0, mode="production")

    i, j = args.cell
    print(f"grid nr={lb.nr} nz={lb.nz}   cell (i={i}, j={j})   "
          f"solid={float(lb.solid.to_numpy()[i, j]):.4f}")
    print(f"species order: {list(lb.specieName)}")
    print(f"FIX   = {[bool(x) for x in lb.sp_FIX]}")
    print()
    print("--- reaction records ---")
    for r in lb.reactions.reactions:
        print(f"  {r.name:<18} {r.formula:<34} elementary={r.elementary} "
              f"n_reactants={r.n_reactants} first_idx={r.first_reactant_idx} "
              f"has_solid={r.has_solid_reactant}")
        print(f"      reactants={r.reactants}")
        print(f"      products ={r.products}")
        print(f"      is_first={r._is_first_reactant} M_r={r._reactant_molemass} "
              f"M_p={r._product_molemass}")
    print()
    print("--- after one step ---")
    for step in range(2):
        lb.step()
        T_ts = lb.TS_v_ref + float(lb.TS_S[i, j]) * lb.TS_v_scale
        T_tf = lb.TF_v_ref + float(lb.TF_S[i, j]) * lb.TF_v_scale
        print(f"step {step}: T_solid={T_ts:.1f} K  T_fluid={T_tf:.1f} K")
        print("  FIX dS  :", {lb.specieName[k]: float(f[i, j])
                                for k, f in enumerate(lb.sp_FIX_dS)
                                if abs(float(f[i, j])) > 0})
        print("  nonFIX dS:", {lb.specieName[lb._nonfix_sp_idx[k]]: float(f[i, j])
                                 for k, f in enumerate(lb.sp_dS)
                                 if abs(float(f[i, j])) > 0})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
