"""energy_audit_radstrict.py — strictGeometry 传热能量账本审计(化学关,纯热)。

闭合判据: ΔU_solid(t) ≈ ∫[Q_rad(t') + Q_conv(t')] dt'
  U_i   = cp_s * rhos_i * TS_i * V_i        (显热, cp=1500 constant)
  Q_rad_i  = eps_i * sigma * sv_i * (Tamb^4 - TS_i^4) * V_i   [W]
  Q_conv_i = h * surf_i * (TF_i - TS_i) * V_i                  [W]
  V_i = 2π r_i dx²  (ax 回转体积)

⚠️ 读数口径 (补记): 本判据**没有**把 Dirichlet 定温面当作热库记账，
而炉管升温期它就是主热源 ⇒ `Q_chem(residual)` 会被它顶成正数，看起来像"化学放热
反号"。要闭合请用 `scripts/experiments/ax_conservation_audit.py`（那里把该项按
**恒等式**隔离出来：implied Dirichlet BC = ΔU − 其余项，并标 UNBOOKED）。
本脚本保留作"纯固相"细账，不作总账判决。
"""
import logging
import numpy as np
from ruamel.yaml import YAML

SNAP_EVERY = 2000   # 步 (2 s)
STEPS = 50000       # 50 s
SIGMA = 5.67e-8
CP_S = 1500.0
H = 1000.0

cfg = YAML(typ="safe").load(open("configs/park_macro_ax_m3_688_radstrict.yaml", encoding="utf-8"))
cfg["basic"]["arch"] = "cpu"
cfg["timeControl"]["endTime"] = STEPS * 1e-3
out = cfg.setdefault("outputControl", {})
if "vtk" in out:
    out["vtk"]["interval"] = 10**9
if "snapshot" in out:
    out["snapshot"]["interval"] = 10**9
cfg.pop("sampling", None)
logger = logging.getLogger("audit")
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.WARNING)

import LBM.LBM_ax._evolution as ev  # noqa: F401  (kept: documents which
# class the refresh lives on; the sampling hook below no longer depends on it)
snaps = []
box = {"n": 0}

from LBM.run.runner import SimulationRunner

# 完整初始化路径 (run_case -> SimulationRunner.run): 手动 _load_all + init_python
# 缺 init_simulation, 场全零 (第三次踩坑, 见 CONTRIBUTING.md 诊断方法学)
runner = SimulationRunner(cfg, logger)
runner._load_all()
runner._load_initial(None)
lb = runner.lb
lb.init_python()
lb.init_simulation()

# Sampling hook: wrap the solver's OWN step (an instance attribute), not the
# class-level refresh method.  A @ti.kernel on a @ti.data_oriented class has a
# class attribute that is only a stub -- calling it as orig(self) trips
# `assert not hasattr(clsobj, "_data_oriented")` (the refresh became that kernel
# when the host-numpy path was deleted on).  Wrapping step is both
# simpler and independent of what the refresh is implemented as.
_orig_step = lb.step


def wrapped_step(*a, **k):
    _orig_step(*a, **k)
    n = box["n"] = box["n"] + 1
    if n % SNAP_EVERY == 0:
        snaps.append((
            n * 1e-3,
            lb.solid.to_numpy().copy(),
            lb.rhos.to_numpy().copy(),
            (300.0 + 1000.0 * lb.TS_S.to_numpy()).copy(),
            (300.0 + 1000.0 * lb.TF_S.to_numpy()).copy(),
            lb.TS_radiation_surface.to_numpy().copy(),
            lb.TS_exchangeSurface.to_numpy().copy(),
            lb.TS_emis_udf_np,   # numpy udf callable
            lb.sp_FIX_S[0].to_numpy().copy(),   # wood density (compact idx 0)
        ))


lb.step = wrapped_step
while lb.tLattice < STEPS:
    lb.step()

dx = 5e-4
assert snaps, "no snapshots captured"
nr, nz = snaps[0][1].shape   # actual field shape
r_ax = (np.arange(nr) + 0.5) * dx
V = (2 * np.pi * r_ax[:, None] * dx**2) * np.ones((1, nz))
Tamb = 688.0

# ── 账本积分 ──
dU = 0.0
Q_rad = 0.0
Q_conv = 0.0
for k in range(1, len(snaps)):
    t0, sol0, rh0, TS0, TF0, rad0, su0, udf0, w0 = snaps[k - 1]
    t1, sol1, rh1, TS1, TF1, rad1, su1, udf1, w1 = snaps[k]
    dt = t1 - t0
    # 梯形: 端点内能(注意 rhos 时变)
    U0 = np.sum(CP_S * rh0 * TS0 * V)
    U1 = np.sum(CP_S * rh1 * TS1 * V)
    dU += U1 - U0
    Q_rad += 0.5 * dt * (
        np.sum(udf0(TS0) * SIGMA * (rad0 / dx) * (Tamb**4 - TS0**4) * V)
        + np.sum(udf1(TS1) * SIGMA * (rad1 / dx) * (Tamb**4 - TS1**4) * V)
    )
    Q_conv += 0.5 * dt * (
        np.sum(H * su0 * (TF0 - TS0) * V) + np.sum(H * su1 * (TF1 - TS1) * V)
    )

t, sol, rh, TS, TF, rad, su, udf, w = snaps[-1]
env = sol > 0
print(f"window: {STEPS*1e-3:.0f} s, snapshots={len(snaps)}")
print(f"rho-drift check: solid uniq(env)={np.unique(sol[env])[:3]}  env cells={env.sum()}")
print(f"dU_solid  = {dU:+.2f} J")
print(f"Q_rad     = {Q_rad:+.2f} J   (final power {np.sum(udf(TS)*SIGMA*(rad/dx)*(Tamb**4-TS**4)*V):.3f} W)")
print(f"Q_conv    = {Q_conv:+.2f} J")
Q_in = Q_rad + Q_conv
Q_chem_resid = dU - Q_in
dm_wood = float(np.sum(w0 * V) - np.sum(w1 * V))
Q_abs_theory = 110e3 * dm_wood   # R1+R2+R3 endothermic per kg wood
print(f"Q_in      = {Q_in:+.2f} J")
print(f"Q_chem(residual dU-Q_in) = {Q_chem_resid:+.2f} J  (expected NEGATIVE: R1 absorbs)")
print(f"dm_wood consumed = {dm_wood*1000:.4f} g -> R1 theory abs = {-Q_abs_theory:+.2f} J")
print(f"chem consistency: resid/theory = {Q_chem_resid/-Q_abs_theory if Q_abs_theory>0 else float('nan'):.3f}")
print(f"final TS: center={TS[0,34]:.1f} surface={TS[0,58]:.1f} max={TS.max():.1f} K")
