"""source_power_audit.py — 内核总源功率 vs 解析(辐射+对流)逐项对比。

总源功率(内核实际注入): P_kernel = Σ (TS_dS_i * cp_s * rhos_i) * V_i / dt
  (TS_dS 的单位是 K/step;乘热容得 W/m³,再乘回转体积得 W)
解析账本:               P_model  = Σ [eps*sigma*sv*(Tamb^4-TS^4) + h*surf*(TF-TS)] * V_i
差值 P_kernel - P_model = 未建模源(化学热 or 其它)。
"""
import logging
import numpy as np
from ruamel.yaml import YAML

SIGMA = 5.67e-8
CP_S = 1500.0
H = 1000.0

cfg = YAML(typ="safe").load(open("configs/park_macro_ax_m3_688_zukrad_sep.yaml", encoding="utf-8"))
cfg["basic"]["arch"] = "cpu"
cfg["timeControl"]["endTime"] = 10.0
out = cfg.setdefault("outputControl", {})
if "vtk" in out:
    out["vtk"]["interval"] = 10**9
if "snapshot" in out:
    out["snapshot"]["interval"] = 10**9
cfg.pop("sampling", None)
logger = logging.getLogger("d")
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.WARNING)

box = {"n": 0, "prev_dS": None, "prev": None, "recs": []}

from LBM.run.runner import SimulationRunner
runner = SimulationRunner(cfg, logger)


def wrapped(self):
    # refresh 之前: TS_dS 是上一步的源(尚未清零/重算), 此时同步场
    TS = 300.0 + 1000.0 * self.TS_S.to_numpy()
    TF = 300.0 + 1000.0 * self.TF_S.to_numpy()
    rhos = self.rhos.to_numpy()
    rad = self.TS_radiation_surface.to_numpy()
    su = self.TS_exchangeSurface.to_numpy()
    dS = self.TS_dS.to_numpy()
    n = box["n"] = box["n"] + 1
    dx = self.dx
    nr, nz = TS.shape
    r = (np.arange(nr) + 0.5) * dx
    V = (2 * np.pi * r[:, None] * dx**2) * np.ones((1, nz))
    box["V"] = V
    if box["prev_dS"] is not None:
        P_kernel = float(np.sum(box["prev_dS"] * CP_S * rhos * V)) / 1e-3
        eps = np.where(rad > 0, self.TS_emis_udf_np(TS), 0.0)
        P_rad = float(np.sum(eps * SIGMA * (rad / dx) * (688.0**4 - TS**4) * V))
        P_conv = float(np.sum(H * su * (TF - TS) * V))
        box["recs"].append((n, P_kernel, P_rad, P_conv))
        print(f"step {n:4d}: P_kernel={P_kernel:.3f}W  P_rad={P_rad:.3f}W  "
              f"P_conv={P_conv:.3f}W  unmodeled={P_kernel-P_rad-P_conv:.3f}W", flush=True)
    box["prev_dS"] = self.TS_dS.to_numpy().copy()
    if n == 1:  # 初值场存档
        box["U0_fields"] = (self.rhos.to_numpy().copy(),
                            (300.0 + 1000.0 * self.TS_S.to_numpy()).copy())


# Sampling hook: wrap the solver's OWN step (instance attribute) rather than the
# class-level refresh.  A @ti.kernel on a @ti.data_oriented class has a class
# attribute that is only a stub -- calling it as orig(self) trips
# `assert not hasattr(clsobj, "_data_oriented")` (the refresh became that kernel
# when the host-numpy path was deleted on).  Wrapping step is
# independent of what the refresh is implemented as.  Note the read happens
# BEFORE the step, which is where TS_dS still holds the previous step's source.
runner._load_all()
runner._load_initial(None)
lb = runner.lb
lb.init_python()
lb.init_simulation()
_orig_step = lb.step


def wrapped_step(*a, **k):
    wrapped(lb)
    _orig_step(*a, **k)


lb.step = wrapped_step
while lb.tLattice < 10000:
    lb.step()
# ── 闭合核算: dU vs 源功率积分 ──
rho0, TS0f = box["U0_fields"]
lb = runner.lb
V = box["V"]
U0 = float(np.sum(CP_S * rho0 * TS0f * V))
U1 = float(np.sum(CP_S * lb.rhos.to_numpy() * (300.0 + 1000.0 * lb.TS_S.to_numpy()) * V))
Int = np.trapezoid([r[1] for r in box["recs"]], [r[0] * 1e-3 for r in box["recs"]]) if len(box["recs"]) > 1 else 0.0
Pr = np.trapezoid([r[2] for r in box["recs"]], [r[0] * 1e-3 for r in box["recs"]])
Pc = np.trapezoid([r[3] for r in box["recs"]], [r[0] * 1e-3 for r in box["recs"]])
dU = U1 - U0
print(f"CLOSURE: dU={dU:.1f}J  int(P_kernel)={Int:.1f}J  int(P_rad)={Pr:.1f}J  int(P_conv)={Pc:.1f}J")
print(f"CLOSURE: (dU - int_kernel)/(int_rad+int_conv) = {(dU-Int)/(Pr+Pc)*100:.2f}%  <- 未由TS_dS承载的源占比")
print(f"CLOSURE: dU/(int_rad+int_conv+int_kernel) = {dU/(Pr+Pc+Int)*100:.2f}%  (100%=exact, 忽略化学)")
print("DONE2")
