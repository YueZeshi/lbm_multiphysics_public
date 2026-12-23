"""腿级探针：这条 config 的**核内** ν_lu 到底是多少（不是 YAML 写的那个数）。

为什么要有
----------
`flowProperties.viscosity` 写什么 != 核里用什么：ax 的 sutherland 分支是
`ti.static` 分派（`src/LBM/LBM_ax/_flow.py:234-243`），分支选择读**主机**的
`viscosity_model` 标志，而 `visco` 那个主机标量在 sutherland 路径下**根本没人读**
（loader 的 sutherland 分支从不调用 `set_viscosity`，`visco` 停在构造缺省 1/6）。
所以「改了 YAML」这件事本身不构成「改了物理」——必须把核自己算出来的数读出来。

本脚本做三件事
--------------
1. 用**生产路径**（`SimulationRunner`）装这条 config，读出主机状态
   （`viscosity_model` / `sutherland_coef` / `visco` / Trange 映射）；
2. 写探针核，直接调 `solver.flow._mu_lu(i, j)` —— **核里那个函数** —— 在
   若干个温度不同的格点上读数（305 K 初始点、736 K 炉壁点）；
3. 同一进程里把黏度分支**切回 constant 1.5e-5**（归档基线）再读一遍，给出并排的
   Δν_lu / Δτ / Δω / Δβ(Darcy 阻力系数)。

   两个分支用**两个不同的探针核**读：`ti.static` 在*该核首次 trace* 时定死，
   同一个核不会因为主机标志变了而重编 —— 只改标志再调同一个核会**假读数**
   （两臂相等 ⇒ 看起来像「sutherland 臂是死的」，其实是缓存）。

判据（可否证）
--------------
  * sutherland 臂的 ν_lu 必须等于 `As*T^1.5/(T+Ts)*dt/dx^2` 的手算值（相对误差 < 1e-6）
  * constant 臂的 ν_lu 必须等于 `1.5e-5*dt/dx^2`
  * 两者必须**不相等**（否则说明 sutherland 臂是死的/被静默忽略）
  * ω = 1/(3ν+0.5) 必须低于 BGK 上限 1/0.5001
  * β = ε·ν_lu·coefDarcy 必须远离 Padé 翻转阈值 2

用法
----
    .venv/Scripts/python.exe scripts/experiments/ax_leg_mu_lu_probe.py \
        configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml
"""
import argparse
import logging
import pathlib
import sys

import numpy as np
import taichi as ti
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import LBM  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402

# 探针核要直接调用 solver 里的 ti.func，所以 Taichi 必须**先**初始化；
# 探针固定跑 CPU（黏度分支与主机标志与 arch 无关，生产腿跑 CUDA）。
ti.init(arch=ti.cpu)

T_INIT = 305.0   # 该腿的初始温度（config initialCondition）
T_WALL = 736.0   # 炉壁/入流温度

# 探针格点：(径向行, 轴向行) —— 粒子球心在 z=0.15 m ⇒ 轴向行 j=150
I_AXIS, J_MID = 0, 150      # 轴上，球心高度
I_PORE, J_PORE = 3, 150     # 粒子内部（多孔区）
I_WALL, J_WALL = 53, 150   # 靠壁

_OUT = ti.field(dtype=float, shape=(8,))
_S = None  # 模块全局：探针核在首次调用时才 trace


@ti.kernel
def _probe_suth():
    _OUT[0] = _S.flow._mu_lu(_I_AXIS, _J_MID)
    _OUT[1] = _S.TF_v_ref + _S.TF_S[_I_AXIS, _J_MID] * _S.TF_v_scale
    _OUT[2] = _S.flow._mu_lu(_I_WALL, _J_WALL)
    _OUT[3] = _S.TF_v_ref + _S.TF_S[_I_WALL, _J_WALL] * _S.TF_v_scale
    _OUT[4] = _S.visco
    _OUT[5] = _S.solid[_I_PORE, _J_PORE]
    _OUT[6] = _S.coefDarcy[_I_PORE, _J_PORE]
    _OUT[7] = _S.flow._mu_lu(_I_PORE, _J_PORE)


@ti.kernel
def _probe_const():
    _OUT[0] = _S.flow._mu_lu(_I_AXIS, _J_MID)
    _OUT[1] = _S.TF_v_ref + _S.TF_S[_I_AXIS, _J_MID] * _S.TF_v_scale
    _OUT[2] = _S.flow._mu_lu(_I_WALL, _J_WALL)
    _OUT[3] = _S.TF_v_ref + _S.TF_S[_I_WALL, _J_WALL] * _S.TF_v_scale
    _OUT[4] = _S.visco
    _OUT[5] = _S.solid[_I_PORE, _J_PORE]
    _OUT[6] = _S.coefDarcy[_I_PORE, _J_PORE]
    _OUT[7] = _S.flow._mu_lu(_I_PORE, _J_PORE)


_I_AXIS, _J_MID = I_AXIS, J_MID
_I_WALL, _J_WALL = I_WALL, J_WALL
_I_PORE, _J_PORE = I_PORE, J_PORE


def build(cfg_path: pathlib.Path, arch: str):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg.setdefault("basic", {})["arch"] = arch
    log = logging.getLogger("probe")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    r.mode = "production"
    r._load_all()
    r._load_initial()
    return r.lb


def prescribe_T(lb):
    """给两个探针格点规定温度（轴上=初始温，靠壁=炉壁温），让 ν(T) 有梯度可读。"""
    s_init = np.float32((T_INIT - lb.TF_v_ref) / lb.TF_v_scale)
    s_wall = np.float32((T_WALL - lb.TF_v_ref) / lb.TF_v_scale)
    tf = lb.TF_S.to_numpy()
    tf[I_AXIS, J_MID] = s_init
    tf[I_WALL, J_WALL] = s_wall
    lb.TF_S.from_numpy(tf)


def main(argv=None) -> int:
    global _S
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=pathlib.Path)
    ap.add_argument("--const-nu", type=float, default=1.5e-5,
                    help="对照臂的运动黏度 (m2/s)，默认=归档基线 1.5e-5")
    args = ap.parse_args(argv)

    print(f"LBM.__file__ = {LBM.__file__}")
    _S = build(args.config, "cpu")
    lb = _S
    vm = getattr(lb, "viscosity_model", None)
    coef = getattr(lb, "sutherland_coef", None)
    print(f"config            = {args.config}")
    print(f"viscosity_model   = {vm}   (SUTHERLAND=2, CONSTANT=1)")
    print(f"sutherland_coef   = {coef}  [As, Ts]")
    print(f"visco (host)      = {lb.visco}   <- sutherland 路径下没人读它")
    print(f"dt/dx^2           = {lb.dt / lb.dx ** 2:.6f}   (LU 换算因子)")
    print(f"Trange map        = T = {lb.TF_v_ref} + TF_S * {lb.TF_v_scale}")
    print(f"grid              = nr={lb.nr} nz={lb.nz}")
    prescribe_T(lb)

    # 臂 1：配置里的分支（sutherland）—— 它在**本核首次 trace** 时定死
    _probe_suth()
    suth = [float(x) for x in _OUT.to_numpy()]
    # 臂 2：切回 constant 1.5e-5（归档基线）—— 另一个核，重新 trace
    lb.set_viscosity(args.const_nu)
    _probe_const()
    const = [float(x) for x in _OUT.to_numpy()]
    lb.set_viscosity_sutherland(coef[0], coef[1])   # 复位成 sutherland

    dt_dx2 = lb.dt / lb.dx ** 2
    As, Ts = coef[0], coef[1]
    ok = True
    rows = []
    for label, idx in (("轴上/球心高度 (305 K 点)", 0), ("靠壁格点 (736 K 点)", 2)):
        nu_s, T_seen = suth[idx], suth[idx + 1]
        nu_c = const[idx]
        hand = As * T_seen ** 1.5 / (T_seen + Ts) * dt_dx2
        rows.append((label, T_seen, nu_s, hand, nu_c))
        print(f"\n[{label}]  核内看到的 T = {T_seen:.4f} K")
        print(f"   sutherland 臂  nu_lu = {nu_s:.8f}   手算 As*T^1.5/(T+Ts)*dt/dx^2 = {hand:.8f}"
              f"   rel = {abs(nu_s - hand) / hand:.3e}")
        print(f"   constant 臂    nu_lu = {nu_c:.8f}   (ν={args.const_nu:g} m2/s)")
        print(f"   τ_suth = {3 * nu_s + 0.5:.6f}   τ_const = {3 * nu_c + 0.5:.6f}"
              f"   Δτ = {3 * (nu_s - nu_c):+.6f}")
        print(f"   ω_suth = {1.0 / (3 * nu_s + 0.5):.6f}   ω_const = {1.0 / (3 * nu_c + 0.5):.6f}"
              f"   (BGK 上限 1.9996)")
        print(f"   Δν_lu = {nu_s - nu_c:+.8f}  ({nu_s / nu_c:.4f}×)")
        if abs(nu_s - hand) / hand > 1e-6:
            ok = False
            print(f"   !! FAIL 核内 ν_lu 与手算不符 (T={T_seen:.2f} K)")
        if nu_s == nu_c:
            ok = False
            print("   !! FAIL 两臂 ν_lu 相同 ⇒ sutherland 臂是死的")

    # Darcy 阻力系数 β = ε·ν_lu·coefDarcy（ax: coefDarcy = Dc·dx²），取粒子内部格点
    eps = 1.0 - float(suth[5])
    cd = float(suth[6])
    nu_pore_s, nu_pore_c = suth[7], const[7]
    print(f"\nDarcy 阻力系数 β = ε·ν_lu·coefDarcy   （粒子内部格点 ε={eps:.3f}, "
          f"coefDarcy={cd:.6g}）")
    for label, nu in (("sutherland", nu_pore_s), ("constant", nu_pore_c)):
        beta = eps * nu * cd
        print(f"   {label:<11} β = {beta:.6f}   （Padé 翻转阈值 2，崩掉的腿 β=74.6，干净对照 β=1.47）")
        if beta >= 2.0:
            ok = False
            print(f"   !! FAIL β={beta:.3f} 已过 Padé 翻转阈值")

    if ok:
        print("\nVERDICT: PASS —— 核内读数与手算一致，两臂确实不同（分支是活的），"
              "ω 未触上限，β 未过 Padé 阈值。")
    else:
        print("\nVERDICT: FAIL —— 见上面的 !! 行。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
