"""ax 低 Darcy「发散」的判决探针——失稳来源 = 平衡态里被 1/eps 放大的对流应力。

夹具 = configs/_vv_darcy_scan_base.yaml（40x160、a=8 LU 半径的 on-axis 多孔球、
eps=0.05、速度入口 0.005、strict Guo2009 AB-BGK、nu_lu=0.1）。

三个子命令（各自独立进程；_geq 的 monkeypatch A/B 不能同进程，Taichi 按特化键
复用已编译二进制 => 假 A/B）：

  beta            coefDarcy 阶梯（含 darcy=0 = 完全无阻力）：NaN 步 vs beta
  geq  <variant>  _geq 的 eps 放置变体 both|uu_only|eu_only|none @ darcy=0
  adv  <knob>     对流强度扫描：U | nu | eps | interface(界面必要性) | offaxis

已实测结论（，见 ）：
  * darcy=0（无阻力）照样发散且最快 => 阻力不是原因，是阻尼；「纯 Darcy 缺
    Brinkman 界面项」的判读作为因果陈述作废。
  * 去掉 _geq 的 1/eps => 完全干净（增长回到启动瞬态地板 3.8e-5/步）。
  * eps 铺满全域（无界面）=> 稳定：界面 + 1/eps 两者都必需。
  * 入口降 10 倍 / nu 抬高 / eps 抬高 => 失稳消失；球抬离轴线 => 仍失稳
    => 对流失稳，非轴对称几何反阻尼、非除零。
  * 隐式阻力因子 u = v/(1+beta/2) 给出阻尼率 beta/2；实测 sigma0=5.03e-3
    => 预测边际 beta=1.0e-2，与实测首次稳定 beta=1.0e-2（darcy=2e10）一致。
"""
import logging
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
logging.basicConfig(level=logging.CRITICAL)

from ruamel.yaml import YAML  # noqa: E402

from LBM.config._config_loader import normalise_numeric_strings  # noqa: E402
from LBM.LBM_ax import _flow  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402
from LBM.util.constant import EPS as EPS_  # noqa: E402

ti.init(arch=ti.cpu, offline_cache=True)

CFG = ROOT / "configs" / "_vv_darcy_scan_base.yaml"
STEPS = 1500
FIT = (200, 500)      # 固定早窗：跨腿可比且不被 NaN 截断偏置
FLOOR = 3.8e-5        # 干净腿（无失稳）的启动瞬态地板，实测值
A_LU = 8.0            # 球半径（格子）


# ── _geq 的 eps 放置变体（模块级，避免闭包；其余结构逐字同现状）────────
def _geq_both(self, k, rho, u, r, eps=1.0):
    eu, uu = self.LBM.e9[k].dot(u), u.dot(u)
    sc = 1.0 / ti.max(eps, EPS_)
    return r * self.LBM.w9[k] * rho * (1.0 + 3.0 * eu
                                       + (4.5 * eu * eu - 1.5 * uu) * sc)


def _geq_uu_only(self, k, rho, u, r, eps=1.0):
    eu, uu = self.LBM.e9[k].dot(u), u.dot(u)
    sc = 1.0 / ti.max(eps, EPS_)
    return r * self.LBM.w9[k] * rho * (1.0 + 3.0 * eu
                                       + 4.5 * eu * eu - 1.5 * uu * sc)


def _geq_eu_only(self, k, rho, u, r, eps=1.0):
    eu, uu = self.LBM.e9[k].dot(u), u.dot(u)
    sc = 1.0 / ti.max(eps, EPS_)
    return r * self.LBM.w9[k] * rho * (1.0 + 3.0 * eu
                                       + 4.5 * eu * eu * sc - 1.5 * uu)


def _geq_none(self, k, rho, u, r, eps=1.0):
    eu, uu = self.LBM.e9[k].dot(u), u.dot(u)
    return r * self.LBM.w9[k] * rho * (1.0 + 3.0 * eu
                                       + 4.5 * eu * eu - 1.5 * uu)


GEQ = {"both": _geq_both, "uu_only": _geq_uu_only,
       "eu_only": _geq_eu_only, "none": _geq_none}


def run_leg(nu_lu=0.1, porosity=0.05, u_in=5e-3, darcy=0.0, patch=None,
            fill=False, r_center=0.0, steps=STEPS):
    cfg = YAML().load(open(CFG, encoding="utf-8"))
    sp = cfg["initialCondition"]["solid"]["sphere"]
    sp["darcy"] = darcy
    sp["porosity"] = porosity
    if fill:
        cfg["geometry"]["sphere"]["radius"] = 1.0     # 全域同 eps：无界面
    cfg["geometry"]["sphere"]["center"] = [r_center, 1.6e-3, 0.0]
    cfg["flowProperties"]["viscosity"]["value"] = nu_lu * 1e-5  # nu_lu=v*dt/dx^2
    # yaml 为 units: si：入口速度写物理量（dx=dt=1e-5 ⇒ 数值与 LU 相同）
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, u_in * 1e-5 / 1e-5]
    cfg["timeControl"]["endTime"] = steps * cfg["timeControl"]["DT"]
    cfg["outputControl"]["vtk"]["interval"] = 1e30
    cfg["outputControl"]["log"]["interval"] = 1e30
    cfg, _ = normalise_numeric_strings(cfg)

    if patch:
        _flow.AxialFlowSolver._geq = ti.func(GEQ[patch])
    runner = SimulationRunner(cfg, logging.getLogger("probe"))
    runner._load_all()
    runner._load_initial(None)        # 缺这步 => 球没建，NaN 位置报错（踩过）
    lb = runner.lb
    lb.init_simulation()

    ur, nan_at = [], 0
    for _ in range(steps):
        lb.step()
        v = lb.v.to_numpy()
        if not np.isfinite(v).all():
            nan_at = len(ur)
            break
        ur.append(np.abs(v[:, :, 0]).max())

    a = np.asarray(ur)
    out = dict(nan_at=nan_at, nu=float(lb.flow.LBM.visco), slope=float("nan"),
               ur_fit=float("nan"), ur_end=float(a[-1]) if len(a) else 0.0)
    out["re_adv"] = u_in * A_LU / (out["nu"] * porosity)
    if len(a) >= FIT[1]:
        lo, hi = FIT
        out["slope"] = float(np.polyfit(np.arange(lo, hi),
                                        np.log(a[lo:hi] + 1e-30), 1)[0])
        out["ur_fit"] = float(a[hi - 1])
    return out


def head(title):
    print(f"\n=== {title} ===")


CMD = sys.argv[1] if len(sys.argv) > 1 else "beta"

if CMD == "beta":
    head("coefDarcy 阶梯 @ eps=0.05（含 darcy=0 = 完全无阻力）")
    print(f"{'darcy':>9} {'beta':>9} {'NaN 步':>8} {'1/NaN':>10}")
    for dcy in (0.0, 1e6, 1e8, 5e8, 1e9, 2e9, 5e9, 1e10, 2e10, 5e10, 2e11):
        b = 0.05 * 0.1 * dcy * 1e-10            # beta = eps*nu_lu*D_lu
        r = run_leg(darcy=dcy, steps=2000)
        print(f"{dcy:9.0e} {b:9.2e} {r['nan_at']:8d} "
              f"{(1.0 / r['nan_at'] if r['nan_at'] else 0.0):10.3e}")
    sys.exit(0)

if CMD == "geq":
    r = run_leg(patch=sys.argv[2])
    print(f"{sys.argv[2]:>9} sigma={r['slope']:.3e} "
          f"ur@500={r['ur_fit']:.2e} ur@end={r['ur_end']:.2e} "
          f"NaN={r['nan_at']:5d}  (floor={FLOOR:.1e})")
    sys.exit(0)

head(f"对流强度扫描: {CMD}")
if CMD == "U":
    for uu in (5e-3, 3e-3, 2e-3, 1e-3, 5e-4):
        r = run_leg(u_in=uu)
        print(f"u_in={uu:7.0e} Re_adv={r['re_adv']:6.2f} sigma={r['slope']:.3e} "
              f"NaN={r['nan_at']:5d}")
elif CMD == "nu":
    for nu in (0.1, 0.15, 0.2, 0.3):
        r = run_leg(nu_lu=nu)
        print(f"nu_lu={nu:5.2f} Re_adv={r['re_adv']:6.2f} sigma={r['slope']:.3e} "
              f"NaN={r['nan_at']:5d}")
elif CMD == "eps":
    for po in (0.05, 0.1, 0.2, 0.5, 1.0):
        r = run_leg(porosity=po)
        print(f"eps={po:5.2f} (1/eps={1/po:5.1f}) Re_adv={r['re_adv']:6.2f} "
              f"sigma={r['slope']:.3e} NaN={r['nan_at']:5d}")
elif CMD == "interface":
    for po in (0.05, 0.1):
        r = run_leg(porosity=po, fill=True)
        print(f"全域均匀 eps={po:4.2f}（无界面）sigma={r['slope']:.3e} "
              f"ur@end={r['ur_end']:.2e} NaN={r['nan_at']}")
elif CMD == "offaxis":
    for rc in (0.0, 1.6e-4, 3.2e-4):
        r = run_leg(r_center=rc)
        print(f"球心 r={rc*1e3:5.2f}mm sigma={r['slope']:.3e} NaN={r['nan_at']:5d}")
else:
    print(f"unknown cmd {CMD}")
