"""ax 定向 z 面入口/出口 BC：逐步质量预算探针（病灶 3）。

体积式存储 G = r·f 下的**精确**簿记（一切量以 G 单位计，公共权重 2π·dx² 已约去）：

    站位质量   M_j = Σ_i r_i·ρ_ij = Σ_i Σ_k G_k(i,j)
    面通量     F[k] = 穿过面 (k−1/2) 的净 +z 质量 / 步，k = 1..nz−1
             内部面 k=1..nz−1:  F[k] = Σ_i G^{e_z=+1}(i,k−1) − Σ_i G^{e_z=−1}(i,k)
    两端面（k=0 与 k=nz）另取口径：边界列的"未知种群"由 BC 每步**就地重建**
    （它们代表从域外进来的入流，不是本域平流的产物），纯平流读数（F[nz]=B(nz−1)、
    F[0]=−U(0)）会把边界列误判成巨型源汇（实测 F[nz]=0.0257 vs 内部 0.0057）。
    这里取"边界列自身的净 +z 含量" = 盖章真正交付/取走的质量，与内部 F 同口径。

z 向流送 r_dst = r_src，故 r-ratio 重标在轴向**不产生**质量：F 就是该面每步真实
搬运的质量（与求解器实现逐字一致，非连续体近似）。于是每站质量预算恒等式

    dM_j/dstep = F[j] − F[j+1] + C_j + (盖章源，仅 j=0 与 j=nz−1)

其中 C_j = 该站内**径向**链路的 r-ratio 创造 =
    Σ_i Σ_{k: e_kr≠0} G_k(i,j)·(r_dst − r_i)/r_i，
只对内部 hop 计入（轴面 specular、壁面 bounce-back 反弹回本格 ⇒ r_dst=r_i ⇒ 0）。

定态 ⇒ dM_j = 0 ⇒ 内部站 F 必须是常数，任何沿程 dF 都只能来自 C_j（若 C_j 也解释
不了，则残余在流送/碰撞实现本身，不在 BC）。

用法（仓库 .venv，从 repo 根）：
    .venv/Scripts/python.exe scripts/probe/ax_directed_z_mass_budget.py \
        [steps] [config] [report-every]
"""
from __future__ import annotations

import logging
import os
import sys

import numpy as np
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))


def load_cfg(path: str) -> dict:
    def denorm(o):
        if isinstance(o, dict):
            return {k: denorm(v) for k, v in o.items()}
        if isinstance(o, list):
            return [denorm(v) for v in o]
        if isinstance(o, str):
            try:
                return float(o)
            except ValueError:
                return o
        return o

    with open(path, encoding="utf-8") as fh:
        return denorm(yaml.safe_load(fh))


def ledger(rho, G, e9, r, fmt="legacy"):
    """→ (M_j (nz,), F (nz+1,), C_j (nz,))，见模块 docstring。F[0] 置 nan。

    格式差异（同一函数按 fmt 切换，否则读数会被存储约定误导）：
      legacy (G=r·f, r-ratio 流送)：环权重 1、径向 r-ratio 创造项 C_j 非零；
      strict (H=r·g, pure shift) ：环权重 1、C_j≡0（逐链接望远镜守恒）；
      plain  (纯 f,  pure shift) ：存储不带 r ⇒ 面通量必须自乘 r_i 才是质量，
                                    C_j≡0。
    """
    nr, nz = rho.shape
    er, ez = e9[:, 0], e9[:, 1]
    w = np.ones(nr)  # strict is the only format since
    M_j = (r[:, None] * rho).sum(axis=0)
    p_out = (G[:, :, ez == 1].sum(axis=2) * w[:, None])   # 每列向 +z 搬出量
    p_in = (G[:, :, ez == -1].sum(axis=2) * w[:, None])   # 每列向 −z 搬出量
    F = np.full(nz + 1, np.nan)
    F[1:nz] = p_out[:, :nz - 1].sum(axis=0) - p_in[:, 1:nz].sum(axis=0)
    # 两端面：边界列的"未知种群"由 BC 每步**就地重建**（它们代表从域外进来的
    # 入流，不是本域平流的产物），所以纯平流口径 F[nz]=B(nz-1) / F[0]=−U(0) 与
    # 内部面的净通量不可比（会把边界列误读成巨型源汇）。这里取"边界列自身的净
    # +z 含量" = 盖章真正交付/取走的质量，与内部 F 同口径可比。
    F[0] = (p_out[:, 0] - p_in[:, 0]).sum()
    F[nz] = (p_out[:, nz - 1] - p_in[:, nz - 1]).sum()
    # 径向 r-ratio 创造（仅内部 hop；轴面/壁面反射回本格 → 0）。pure-shift
    # 格式（strict/plain）逐链接望远镜守恒 ⇒ 恒 0，报出来只会误导读数。
    Cr = np.zeros((nr, nz))
    if fmt == "legacy":
        gain = np.zeros(nr)
        gain[:-1] = (r[1:] - r[:-1]) / r[:-1]
        loss = np.zeros(nr)
        loss[1:] = (r[:-1] - r[1:]) / r[1:]
        for k in range(G.shape[2]):
            if er[k] == 1:
                Cr[:-1] += G[:-1, :, k] * gain[:-1, None]
            elif er[k] == -1:
                Cr[1:] += G[1:, :, k] * loss[1:, None]
    return M_j, F, Cr.sum(axis=0)


def main() -> None:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    cfg_path = sys.argv[2] if len(sys.argv) > 2 else "configs/ax_poi_comp.yaml"
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    cfg = load_cfg(os.path.join(REPO, cfg_path))
    cfg["basic"]["name"] = "zbc_budget"
    cfg["outputControl"]["vtk"]["path"] = "runs/vtk_zbc_budget"
    cfg["outputControl"]["vtk"]["clear"] = False
    cfg["outputControl"]["snapshot"]["path"] = "runs/zbc_budget.yaml"
    cfg["sampling"]["output_dir"] = "runs/sampling_zbc_budget"
    cfg["sampling"]["clear"] = False
    cfg["sampling"]["items"] = []

    from LBM.run.runner import SimulationRunner

    runner = SimulationRunner(cfg, logging.getLogger("zbc_budget"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    fmt = "strict" if lb.strict_flow else "slbm"
    r = lb.r_field.to_numpy().astype(np.float64)
    e9 = lb.e9.to_numpy().astype(np.int64)
    nr, nz, dx = int(lb.nr), int(lb.nz), float(lb.dx)
    print(f"# {cfg_path}  nr={nr} nz={nz} dx={dx:g} DT={float(lb.dt):g} "
          f"eos={cfg['flowProperties'].get('eos')} "
          f"strict_flow={lb.strict_flow}  storage={fmt}")
    print(f"# bc={list(lb.bc)}  inlet u_z={float(lb.bc_v[2][1]):g}  "
          f"outlet rho={float(lb.bc_rho[3]):g}")
    print(f"{'step':>7s} {'M_tot':>13s} {'1e3·dM':>10s} {'F[1]':>10s} "
          f"{'F[nz]':>10s} {'F1-Fnz':>10s} {'max|bal|_int':>12s} "
          f"{'Σ|C|_int':>10s} {'rho_max':>8s} {'uz_max':>8s}")
    hist = []
    M_prev = None
    for step in range(steps):
        lb.step()
        n = step + 1
        if n % every and n != steps:
            continue
        rho = lb.rho.to_numpy().astype(np.float64)
        v = lb.v.to_numpy().astype(np.float64)
        G = lb.G_comp.to_numpy().astype(np.float64)
        M_j, F, C_j = ledger(rho, G, e9, r, fmt)
        # 内部站质量预算平衡子：bal_j = F[j] − F[j+1] + C_j（定态应 = 0）
        bal = np.full(nz, np.nan)
        bal[1:nz - 1] = F[1:nz - 1] - F[2:nz] + C_j[1:nz - 1]
        M_tot = M_j.sum()
        dM = 0.0 if M_prev is None else (M_tot - M_prev) * 1e3
        uz_max = v[..., 1].max()
        print(f"{n:7d} {M_tot:13.6f} {dM:10.3e} {F[1]:10.6f} {F[nz]:10.6f} "
              f"{F[1] - F[nz]:10.3e} {np.abs(bal[1:nz - 1]).max():12.3e} "
              f"{np.abs(C_j[1:nz - 1]).sum():10.3e} {rho.max():8.4f} {uz_max:8.5f}",
              flush=True)
        M_prev = M_tot
        hist.append((n, F.copy(), C_j.copy(), rho.copy(), v.copy(), M_j.copy()))

    n, F, C_j, rho, v, M_j = hist[-1]
    bal = np.full(nz, np.nan)
    bal[1:nz - 1] = F[1:nz - 1] - F[2:nz] + C_j[1:nz - 1]
    uz = v[..., 1]
    U_flux = (r[:, None] * uz).sum(axis=0) / r.sum()
    print("\n# 逐站明细（定态：内部面 F 必须水平、内部 bal_j 必须 ≈ 0）")
    print(f"{'j':>4s} {'F[j+1]':>11s} {'F[j]-F[j+1]':>13s} {'C_j':>11s} {'bal_j':>11s} "
          f"{'M_j':>11s} {'U_flux':>9s} {'uz_axis':>9s} {'rho_mean':>9s}")
    sta = sorted(set(list(range(0, 5)) + list(range(0, nz, max(1, nz // 14)))
                     + [nz - 2, nz - 1]))
    for j in sta:
        fj = F[j] if j >= 1 else float("nan")
        print(f"{j:4d} {F[j + 1]:11.6f} {fj - F[j + 1]:13.3e} {C_j[j]:11.3e} "
              f"{bal[j]:11.3e} {M_j[j]:11.6f} {U_flux[j]:9.5f} "
              f"{uz[0, j]:9.5f} {rho[:, j].mean():9.5f}")
    print(f"\n# 入口标称 u_z={float(lb.bc_v[2][1]):g}；充分发展圆管中心线应 → 2×")
    print(f"# uz_max={uz.max():.5f} @ (i,j)={np.unravel_index(uz.argmax(), uz.shape)}")
    imax, jmax = np.unravel_index(rho.argmax(), rho.shape)
    print(f"# rho_max={rho.max():.5f} @ (i,j)=({imax},{jmax})   "
          f"rho_min={rho.min():.5f} @ {np.unravel_index(rho.argmin(), rho.shape)}")
    nshow = min(6, nr)
    print(f"# 入口列 i=0..{nshow - 1}: rho={np.array2string(rho[:nshow, 0], precision=5)}")
    print(f"#                内一列 j=1: rho={np.array2string(rho[:nshow, 1], precision=5)}")
    print(f"# 出口列 i=0..{nshow - 1}: rho={np.array2string(rho[:nshow, nz - 1], precision=5)}")


if __name__ == "__main__":
    main()
