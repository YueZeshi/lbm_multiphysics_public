"""Full-leg A/B: Stefan-flow outflow vs baseline on the 688 K macro-TGA case.

WHY.  The 10000-step short leg proved the Stefan flow is live (dwood > 0, dtar < 0,
the blowing signature) but too short to reach the conversion window the OF/exp
anchors live in.  This script runs ONE arm (given on the command line) over the
production window and reports the OF-comparable quantities: the centre temperature,
the species inventories (global + centre) and the conversion times.

The OF/exp anchors for this family (config header,
park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml) are
    te10 = 352.8 s   te50 = 261.1 s   char = 0.2135   TS_c peak = 695 K
against Zuk 2022 §5.5 / Park Fig.2 (te = 591 s @688 K, char 0.27 @688 K) and the
OF full3D leg's te = 369.7 s.

USAGE.  python scripts/experiments/ab_stefan_flow_fullleg.py {baseline|stefan}
        [end_time_seconds]  (default 600 = enough to bracket te10 = 352.8 s)
One solver per process (repo rule: the field budget forbids several in one).
"""

import sys

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, cpu_max_num_threads=1)

from LBM.app import run_case  # noqa: E402

BASE = "configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
CI, CJ = 0, 150           # particle centre: r = 0, z = 0.150 m, DX = 1e-3
REPORT_EVERY = 25000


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
    sp = species_map(lb)
    TS = np.asarray(lb.TS_S.to_numpy(), dtype=np.float64)
    TF = np.asarray(lb.TF_S.to_numpy(), dtype=np.float64)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    g = {n: float(np.asarray(sp[n].S.to_numpy(), dtype=np.float64).sum())
         for n in ("wood", "intermediate", "char", "tar", "syngas")}
    c = {n: float(np.asarray(sp[n].S.to_numpy(), dtype=np.float64)[CI, CJ])
         for n in ("wood", "intermediate", "char")}
    return {
        "T_c": 250.0 + float(TS[CI, CJ]) * 2050.0,
        "TF_c": 250.0 + float(TF[CI, CJ]) * 2050.0,
        "u_max": float(np.abs(v).max()),
        "rho_max": float(rho.max()),
        **{f"g_{k}": val for k, val in g.items()},
        **{f"c_{k}": val for k, val in c.items()},
        "finite": bool(np.isfinite(v).all() and np.isfinite(TS).all()
                       and np.isfinite(rho).all()),
    }


ARMS = {
    "baseline": {},
    "stefan": {"basic": {"stefanFlow": True}},
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ARMS:
        print(f"usage: {sys.argv[0]} {{{'|'.join(ARMS)}}} [end_seconds]")
        return 2
    name = sys.argv[1]
    end_s = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0
    mod = ARMS[name]

    cfg = quiet(_deep_merge(load_base(), mod))
    cfg["basic"]["name"] = f"fl_{name}"
    cfg["timeControl"]["endTime"] = end_s
    dt = float(cfg["timeControl"]["DT"])
    total_steps = int(round(end_s / dt))
    print(f"=== {name}: {total_steps} steps ({end_s:g} s, DT={dt:g}) ===", flush=True)

    lb = run_case(cfg, steps=0, mode="verify")
    print(f"  _stefan_on = {lb._stefan_on!r}  _stefan_vmax = {lb._stefan_vmax!r}",
          flush=True)
    m0 = measure(lb)
    wood0 = m0["g_wood"]
    print(f"  step      0: T_c {m0['T_c']:7.2f}  wood {wood0:.6e}  "
          f"finite {m0['finite']}", flush=True)

    te10 = te50 = None
    rows = []
    for step in range(1, total_steps + 1):
        try:
            lb.step()
        except Exception as e:  # noqa: BLE001
            print(f"{name}: STEP {step} FAILED {type(e).__name__}: {str(e)[:200]}",
                  flush=True)
            return 1
        if step % REPORT_EVERY == 0 or step == total_steps:
            m = measure(lb)
            m["step"] = step
            m["t"] = step * dt
            rows.append(m)
            frac = m["g_wood"] / wood0 if wood0 else float("nan")
            print(f"  step {step:7d} t {m['t']:7.1f}: T_c {m['T_c']:7.2f}  "
                  f"TF_c {m['TF_c']:7.2f}  u_max {m['u_max']:.5f}  "
                  f"rho_max {m['rho_max']:.4f}  wood {frac:8.5f}  "
                  f"char {m['g_char']:.4e}  tar {m['g_tar']:.4e}  "
                  f"c_wood {m['c_wood']:.4f}  c_char {m['c_char']:.4f}  "
                  f"finite {m['finite']}", flush=True)
            if te10 is None and frac <= 0.10:
                te10 = m["t"]
            if te50 is None and frac <= 0.50:
                te50 = m["t"]
            if not m["finite"]:
                break

    print(f"\n{name} SUMMARY: te10 {te10} s  te50 {te50} s  "
          f"final T_c {rows[-1]['T_c']:.2f} K  "
          f"final wood {rows[-1]['g_wood'] / wood0:.5f}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
