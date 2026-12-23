"""probe_pine3d_chem.py — 最小探针: 定位 300K 下 wood 瞬间转化的源头.

加载 case A solver (init_simulation 前后), 单独调用:
  1. batch_arrhenius(TF, TS) 的速率 (300/330/400/600/800K)
  2. 木层中心格 update_dS 后各物种 dS
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32)

import logging

from ruamel.yaml import YAML

from LBM.run.runner import SimulationRunner

logger = logging.getLogger("probe")
logger.addHandler(logging.StreamHandler(sys.stdout))
logger.setLevel(logging.INFO)

with open("configs/pine_bed_3d_A_base.yaml", "r", encoding="utf8") as f:
    cfg = YAML().load(f)
cfg["basic"]["arch"] = "cpu"

runner = SimulationRunner(cfg, logger)
runner._load_all()
lb = runner.lb
runner._load_initial()

sys.path.insert(0, os.path.join(REPO, "scripts"))
import argparse  # noqa: E402

from run_pine_bed_3d_pyrolysis import _setup_geometry  # noqa: E402

args = argparse.Namespace(
    cx=0.025, cy=0.025, radius=0.022, asb_z0=0.002, asb_z1=0.014, wood_z1=0.040,
    eps_wood=0.45, d_wood=2.5e6, rho_wood=630.0, rho_asbestos=2200.0,
    rho_wall=2000.0, wood_exchange_surface=1500.0, asb_exchange_surface=2000.0,
    exchange_coef=100.0, asb_darcy=1.0e8, asb_porosity=0.3,
)
wood = _setup_geometry(lb, args, logger)

rx = lb.reactions
print("reactions:", [(r.name, r.A, r.Ea, r.b, r.Tmin) for r in rx.reactions])
print("use_raw_S =", lb.use_raw_S)

out = ti.field(dtype=ti.f32, shape=(len(rx.reactions),))

@ti.kernel
def probe_k(tf: float, ts: float):
    ks = rx.batch_arrhenius(tf, ts)
    for ri in ti.static(range(len(rx.reactions))):
        out[ri] = ks[ri]

for T in (300.0, 330.0, 400.0, 600.0, 800.0):
    probe_k(T, T)
    print(f"batch_arrhenius({T:.0f}K) = {out.to_numpy()}")

# 手算对照 (M1: A=2e10 Ea=148000)
for T in (300.0, 600.0):
    k1 = 2.0e10 * float(np.exp(-148000.0 / (8.314441 * T)))
    print(f"analytic k1({T:.0f}K) = {k1:.3e}")

# 单格 update_dS (木层中心) — dS 场在 init_simulation 中分配
lb.init_simulation()
kc = int((0.014 + 0.040) / 2 / lb.dx)
i0 = (lb.nx // 2, lb.ny // 2, kc)
print("cell", i0, "wood S before:", lb.species[lb.specieName.index('wood')].S[i0])

@ti.kernel
def probe_ds(i: ti.types.vector(3, int)):
    rx.update_dS(i)

probe_ds(ti.Vector(i0))
names = lb.specieName
for j, n in enumerate(names):
    sp = lb.species[j]
    print(f"  dS[{n}] = {sp.dS[i0]:.6e}  (S={sp.S[i0]:.4e})")
print("TS.dS =", lb.TS.dS[i0], "TF.dS =", lb.TF.dS[i0])

# ── 逐步 step 定位 wood 清零机制 ──
from run_pine_bed_3d_pyrolysis import _species_mass  # noqa: E402

dv = lb.dx**3
wood_sp = lb.species[lb.specieName.index('wood')]
tar_sp = lb.species[lb.specieName.index('tar')]
for j, n in enumerate(lb.specieName):
    sp = lb.species[j]
    print(f"BC[{n}] fix={sp.fix} =", [str(b) for b in getattr(sp, 'BC', ['n/a']*6)])

# 逐步追踪 TF/TS per-k max 从 step 1 就开始 (每步打印关键层)
tar_growth = []
for s in range(12):
    lb.step()
    w = _species_mass(lb, "wood", dv)
    tfk = lb.TF.S.to_numpy().max(axis=(0, 1))
    tsk = lb.TS.S.to_numpy().max(axis=(0, 1))
    tar_growth.append(tar_sp.S.to_numpy().max())
    print(f"step {s+1:2d}: wood={w:.4e} tar_max={tar_growth[-1]:.4e} "
          f"TF[13]={tfk[13]:.4f} TF[14]={tfk[14]:.4f} TF[20]={tfk[20]:.4f} "
          f"TS[13]={tsk[13]:.4f} TS[14]={tsk[14]:.4f} TS[20]={tsk[20]:.4f} "
          f"u_max={lb.get_max_v():.3e}")
    if s + 1 == 6:
        snap = {
            "wood": wood_sp.S.to_numpy().copy(),
            "tar": tar_sp.S.to_numpy().copy(),
            "rho": lb.rho.to_numpy().copy(),
            "solid": lb.solid.to_numpy().copy(),
            "vz": lb.v.to_numpy()[..., 2].copy(),
            "TS": lb.TS.S.to_numpy().copy(),
            "TF": lb.TF.S.to_numpy().copy(),
        }
        print("  snapshot after step 6 taken")
    if s + 1 == 7:
        wood_after = wood_sp.S.to_numpy()
        wood_before = snap["wood"]
        dropped = (wood_before > 300) & (wood_after < wood_before - 1.0)
        print("  wood-dropped cells:", int(dropped.sum()))
        idx = np.argwhere(dropped)
        if len(idx):
            print("  bbox i:", idx[:,0].min(), idx[:,0].max(),
                  "j:", idx[:,1].min(), idx[:,1].max(),
                  "k:", idx[:,2].min(), idx[:,2].max())
        tar = tar_sp.S.to_numpy()
        tmax = np.unravel_index(np.argmax(tar), tar.shape)
        print("  tar argmax at", tmax, "S=", tar[tmax])
        # 场指纹: 哪些场在 step7 变了、变化格是否与 dropped 重合
        cur = {
            "tar": tar, "rho": lb.rho.to_numpy(),
            "solid": lb.solid.to_numpy(),
            "vz": lb.v.to_numpy()[..., 2],
            "TS": lb.TS.S.to_numpy(), "TF": lb.TF.S.to_numpy(),
        }
        for name, before in snap.items():
            after = cur.get(name)
            if after is None:
                continue
            delta = after - before
            nd = int(np.count_nonzero(np.abs(delta) > 1e-12))
            dmax = float(np.abs(delta).max())
            print(f"  diff[{name}]: changed={nd} max|d|={dmax:.4e}")
        # 满摆格子的分层分布 (按 k 统计)
        for name in ("TS", "TF"):
            big = np.abs(cur[name] - snap[name]) > 0.5
            ks = np.bincount(np.argwhere(big)[:, 2], minlength=lb.nz)
            hot = np.argwhere(cur[name] > 0.5)
            print(f"  {name} full-swing per-k (nonzero): "
                  f"{[(int(k), int(c)) for k, c in enumerate(ks) if c]}")
            if len(hot):
                print(f"  {name} hot(S>0.5) bbox:", hot.min(0), hot.max(0),
                      "count:", len(hot))
        print("TF.s_BC =", lb.TF.s_BC.to_numpy())
        print("TS.s_BC =", lb.TS.s_BC.to_numpy())
        print("N2.s_BC =", lb.species[lb.specieName.index('N2')].s_BC.to_numpy())
        # per-k 场极值 (step 7 后)
        for name, arr in (("TF", cur["TF"]), ("TS", cur["TS"]), ("tar", cur["tar"])):
            kmax = arr.max(axis=(0, 1))
            kmin = arr.min(axis=(0, 1))
            print(f"  {name} per-k max (k=6..20): {np.round(kmax[6:21], 4)}")
            print(f"  {name} per-k min (k=6..20): {np.round(kmin[6:21], 4)}")
        wood_before = wood_after


