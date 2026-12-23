"""单温度档热解诊断（参数化）：clamp 监测 + r 加权质量账 + 温度探针 + 场快照。
用法: _tmp_probe_level.py <config.yaml> <tag>"""
import faulthandler
import os
import sys
import time

faulthandler.enable()
for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_n, "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, cpu_max_num_threads=1, advanced_optimization=True)
import importlib.util
import logging

spec = importlib.util.spec_from_file_location(
    "audit_ax_cases", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "scripts", "audit_ax_cases.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

CFG, TAG = sys.argv[1], sys.argv[2]
CHUNK = 5000
VREF, VSCALE = 300.0, 1700.0
SNAP_AT = (150.0, 300.0, 450.0, 600.0)

cfg = mod.load_cfg(CFG)
cfg.setdefault("basic", {})["arch"] = "cpu"
runner = mod.SimulationRunner(cfg, logging.getLogger("audit"))
logging.disable(logging.CRITICAL)
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

dt = float(cfg["timeControl"]["DT"])
t_end = float(cfg["timeControl"]["endTime"])
dx = float(cfg["spaceControl"]["DX"])
n_chunks = int(round(t_end / dt)) // CHUNK
r = lb.r_field.to_numpy().astype(np.float64)
w = (r * dx ** 2)[:, None]
names = list(lb.specieName)


def species_field(name):
    if name in getattr(lb, "_fix_name_idx", {}):
        return lb.sp_FIX_S[lb._fix_name_idx[name]]
    for k, oi in enumerate(getattr(lb, "_nonfix_sp_idx", [])):
        if lb.species[oi].name == name:
            return lb.sp_S[k]
    raise KeyError(name)


S_fields = {n: species_field(n) for n in names}
m0 = {n: float((f.to_numpy().astype(np.float64) * w).sum())
      for n, f in S_fields.items()}
solid = [n for n in ("wood", "intermediate", "char") if n in m0]
m0s = sum(m0[n] for n in solid)
i_mid, i_sur = int(round(6.25e-3 / dx)), int(round(12.2e-3 / dx))
jz = int(round(0.15 / dx))
nr, nz = lb.TS_S.shape
print(f"[{TAG}] mode={int(getattr(lb,'scalar_stream_mode',-1))} dt={dt} "
      f"chunks={n_chunks} grid=({nr},{nz}) m0w={m0['wood']:.4e}", flush=True)

snaps = {}
fail = []
t0 = time.time()
for chunk in range(1, n_chunks + 1):
    for _ in range(CHUNK):
        lb.step()
    t = chunk * CHUNK * dt
    ts = lb.TS_S.to_numpy().astype(np.float64)
    tf = lb.TF_S.to_numpy().astype(np.float64)
    v = lb.v.to_numpy().astype(np.float64)
    if t in SNAP_AT:
        snaps[f"ts_{t}"] = ts.copy()
        snaps[f"tf_{t}"] = tf.copy()
    flags = []
    if max(tf.max(), ts.max()) >= 1 - 1e-7:
        flags.append(f"C1({int((tf>=1-1e-7).sum()+(ts>=1-1e-7).sum())})")
        fail.append(f"t={t}:C1")
    smin = min(f.to_numpy().min() for f in S_fields.values())
    if smin < -1e-12:
        flags.append("C2-NEG")
        fail.append(f"t={t}:C2")
    vmax = float(np.sqrt((v ** 2).sum(axis=-1)).max())
    if vmax >= 0.3:
        flags.append("C3")
        fail.append(f"t={t}:C3")
    if not (np.isfinite(ts).all() and np.isfinite(tf).all()):
        flags.append("C4")
        fail.append(f"t={t}:C4")
    m = {n: float((f.to_numpy().astype(np.float64) * w).sum())
         for n, f in S_fields.items()}
    ys = sum(m[n] for n in solid) / m0s
    out = (f"{t:.1f},{ys:.6f},{m.get('char',0)/m0s:.6f},"
           f"{m.get('tar',0)/m0s:.6f},{m.get('syngas',0)/m0s:.6f},"
           f"{m.get('intermediate',0)/m0s:.6f},{m.get('moisture',0)/m0s:.6f},"
           f"{VREF+VSCALE*float(ts[0,jz]):.2f},"
           f"{VREF+VSCALE*float(ts[i_mid,jz]):.2f},"
           f"{VREF+VSCALE*float(ts[i_sur,jz]):.2f},{vmax:.4f}")
    with open(f"diag_{TAG}.csv", "a", encoding="utf-8") as fh:
        fh.write(out + "\n")
    print(f"[{TAG}] t={t:6.1f} Ys={ys:.4f} char={m.get('char',0)/m0s:.4f} "
          f"Tsc={VREF+VSCALE*float(ts[0,jz]):.1f} Tss={VREF+VSCALE*float(ts[i_sur,jz]):.1f} "
          f"{' '.join(flags)} [{time.time()-t0:.0f}s]", flush=True)

if snaps:
    np.savez(f"snaps_{TAG}.npz", r=r, z=(np.arange(nz)+0.5)*dx, dx=dx, **snaps)
print(f"[{TAG}] DIAG-FAILURES:", fail if fail else "NONE", flush=True)
