"""Short-leg A/B: Stefan-flow outflow vs baseline on the 688 K pyrolysis case.

WHY.  The short-leg A/B 
measured both TDW and thermalPressure going NaN at step 200 on the production
config, so neither is a viable temperature->flow channel.  The remaining physical
candidate is the Stefan flow / blowing outflow of the generated gas, implemented
as an outward momentum on the mass source.  This script measures it.

READING.  Each arm prints a row every 200 steps: centre T, u_max, wood mass, and
a ring-weighted SOLIDS/GAS ledger split so the "gas leaves the particle" claim is
checked on a number, not on T_c alone.  The key expected signature: with the
Stefan flow ON the newborn gas carries an outward velocity, so the particle's
gas inventory grows SLOWER and its convective heating is REDUCED (T_c lower).
"""

import sys

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, cpu_max_num_threads=1)

from LBM.app import run_case  # noqa: E402

BASE = "configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
# The reaction is OFF until the particle centre reaches ~600 K (k1 = 2e10*exp(-Ea/RT)
# is ~3e-15 at the 311 K initial state and only ~2e-3 at 600 K).  A 1000-step (5 s)
# window measures nothing: both arms are bit-identical because there is no gas to
# carry.  The heating curve puts T_c ~ 661 K at step 5000 (25 s), so the window has
# to reach at least the reaction onset -- 10000 steps (50 s) gives a real signal.
STEPS = 10000
REPORT_EVERY = 2000
CI, CJ = 0, 150


def load_base():
    import yaml
    with open(BASE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _deep_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def quiet(cfg):
    cfg["outputControl"]["vtk"]["interval"] = 1e18
    cfg["outputControl"]["log"]["interval"] = 1e18
    cfg["outputControl"]["checkpoint"]["enabled"] = False
    cfg["outputControl"]["snapshot"]["interval"] = 1e18
    cfg["sampling"]["interval"] = 1e18
    cfg["sampling"]["clear"] = False
    return cfg


def species_map(lb):
    return {sp.name: sp for sp in lb.species}


def measure(lb):
    TS = np.asarray(lb.TS_S.to_numpy(), dtype=np.float64)
    TF = np.asarray(lb.TF_S.to_numpy(), dtype=np.float64)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    r = np.asarray(lb.r_field.to_numpy(), dtype=np.float64)
    sp = species_map(lb)
    wood = float(np.asarray(sp["wood"].S.to_numpy(), dtype=np.float64).sum())
    inter = float(np.asarray(sp["intermediate"].S.to_numpy(), dtype=np.float64).sum())
    tar = float(np.asarray(sp["tar"].S.to_numpy(), dtype=np.float64).sum())
    syngas = float(np.asarray(sp["syngas"].S.to_numpy(), dtype=np.float64).sum())
    # ring-weighted mass in the porous region (solid > 0) vs the free gas
    w = np.broadcast_to(r[:, None], rho.shape)
    pore = (solid > 0.05)
    free = (solid <= 0.05)
    gas_pore = float((w[pore] * rho[pore]).sum())
    gas_free = float((w[free] * rho[free]).sum())
    return {
        "T_c": float(TS[CI, CJ]),
        "TF_c": float(TF[CI, CJ]),
        "u_max": float(np.abs(v).max()),
        "wood": wood,
        "inter": inter,
        "tar": tar,
        "syngas": syngas,
        "gas_pore": gas_pore,
        "gas_free": gas_free,
        "rho_max": float(rho.max()),
        "finite": bool(np.isfinite(v).all() and np.isfinite(TS).all()
                       and np.isfinite(rho).all()),
    }


ARMS = {
    "baseline": {},
    "stefan": {"basic": {"stefanFlow": True}},
}


def run_arm(name, mod):
    print(f"=== {name} ===", flush=True)
    cfg = quiet(_deep_merge(load_base(), mod))
    cfg["basic"]["name"] = f"sf_{name}"
    cfg["timeControl"]["steps"] = STEPS
    try:
        lb = run_case(cfg, steps=0, mode="verify")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: BUILD FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        return None
    rows = []
    for step in range(1, STEPS + 1):
        try:
            lb.step()
        except Exception as e:  # noqa: BLE001
            print(f"{name}: STEP {step} FAILED {type(e).__name__}: {str(e)[:200]}",
                  flush=True)
            break
        if step % REPORT_EVERY == 0 or step == STEPS:
            m = measure(lb)
            m["step"] = step
            rows.append(m)
            print(f"{name} step {step:5d}  T_c {m['T_c']:7.2f}  TF_c {m['TF_c']:7.2f}  "
                  f"u_max {m['u_max']:.5f}  rho_max {m['rho_max']:.4f}  "
                  f"wood {m['wood']:.4e}  tar {m['tar']:.3e}  "
                  f"gas_pore {m['gas_pore']:.4e}  gas_free {m['gas_free']:.4e}  "
                  f"finite {m['finite']}", flush=True)
            if not m["finite"]:
                break
    return rows


def main():
    results = {}
    for name, mod in ARMS.items():
        results[name] = run_arm(name, mod)
    print("\n=== DELTA (stefan - baseline) ===", flush=True)
    b = results.get("baseline")
    s = results.get("stefan")
    if b and s:
        common = sorted(set(r["step"] for r in b) & set(r["step"] for r in s))
        for step in common:
            br = next(r for r in b if r["step"] == step)
            sr = next(r for r in s if r["step"] == step)
            print(f"step {step:5d}: dT_c {sr['T_c'] - br['T_c']:+7.3f} K  "
                  f"du_max {sr['u_max'] - br['u_max']:+.5f}  "
                  f"drho_max {sr['rho_max'] - br['rho_max']:+.4f}  "
                  f"dwood {sr['wood'] - br['wood']:+.4e}  "
                  f"dtar {sr['tar'] - br['tar']:+.4e}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
