"""ax 格式对照：**化学写出的气相质量源 drho 到底进不进 ρ？**（任务 #29 / 报告 §29）

起因 = 多物理场台账（`ax_strict_multiphysics_ledger.py`）在 strict 夹具上测到
「承诺注入 Σ_t drho·dV = +2.25e-8 kg，而气相存量 ΔM_gas = +1.83e-9 kg」=
**92 % 的产气质量没出现在 ρ 里**。读内核：`drho` 的读取点只有
`_flow.py::ab_step_fluid_legacy_bgk`（ΔG = r·drho·w9）与
`ab_step_fluid_legacy_mrt`，以及 `_slbm.py` 两处；
`ab_step_fluid`（strict Guo2009）与 `ab_step_fluid_plain`（Zhou2008）**一次都不读**
——strict 的 `source_vec` 是 Guo 体力源（还被 `_source_mass_projection` 强制成
ΣS=0 的质量中性），与化学质量源无关。⇒ 期望：legacy/SLBM 每步 Δρ = drho，
strict/plain Δρ = 0。

既有门 `tests/axisym/test_smoke_ax_drho.py::test_drho_source_injects_into_density`
钉住了这条契约，但它没有覆盖 strict 生产路径 ⇒ strict 路径从未被这条契约覆盖
（AGENTS「yaml 里写了这个键 ≠ 这条代码路径活着」的
同族：**测试里调了这个 API ≠ 它测的是生产路径**）。

判据写成**格式互等**而不是绝对门：同一夹具、同一 `drho`，legacy 给 +drho、
strict/plain 给 0 ⇒ 缺陷是「契约在 strict 上缺席」，不是「drho 被吃掉一半」。

运行（repo 根，Windows 原生）：

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
    PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe \
    scripts/experiments/ax_strict_drho_injection_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

_NR, _NZ = 20, 12
_DRHO = 0.05


def _build(format_name):
    """闭合管、静止初值、无体力 —— 唯一的 ρ 变化来源就是 drho。"""
    streaming = (STREAMING_MODEL.AA if format_name == "strict-aa"
                 else STREAMING_MODEL.AB)
    # isChemical=True 是**判据的一部分**：注入整块包在 `ti.static(chemistry)` 里
    # （为了让无化学腿逐位不变），所以在 chemistry=False 的腿上这条契约根本不存在。
    s = LBM2DAxialSolver(Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
                         isChemical=True, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0                                    # INCOMPRESSIBLE
    s.visco = 0.05
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.v.fill(0)
    s.v_raw.fill(0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_rho_unity()
    if format_name == "plain":
        raise SystemExit(
            "the plain-f Zhou (2008) format was removed 2026-10-02; "
            "this probe now covers strict only")
    return s


def _run(format_name, steps=6):
    s = _build(format_name)
    for _ in range(3):                            # 播种 + 让内核 JIT 完成
        s.step()
    # 化学「写入」质量源。⚠ 必须只写在 update_dS 真正会写的格上：
    # `_chemical.py:502` 的 is_bnd（壁行 i=nr−1 与两个 z 边界行）把 drho 清零，
    # 全域填充会造出一个生产中不存在的边界条件（壁行吞掉的注入质量在真实算例里
    # 根本不会出现）。轴行 i=0 是**允许**反应的（update_dS 注释），保留。
    pat = np.full((s.nr, s.nz), _DRHO, dtype=np.float64)
    pat[-1, :] = 0.0
    pat[:, 0] = 0.0
    pat[:, -1] = 0.0
    s.drho.from_numpy(pat)
    w = ((2.0 * np.pi * s.r_field.to_numpy().astype(np.float64))[:, None]
         * np.ones((1, s.nz)) * float(s.dx) ** 2)
    prom = float((pat * w).sum())                   # 本步应注入的总质量（环体积加权）
    rho_prev = s.rho.to_numpy().astype(np.float64)
    nets, first_prof = [], None
    for _ in range(steps):
        s.step()
        rho = s.rho.to_numpy().astype(np.float64)
        gained = float((rho * w).sum() - (rho_prev * w).sum())
        # 逐步域级净账 = 「这一步实际进了多少 / 应该进多少 − 1」。
        # 必须**逐步**看：AA 的奇偶相位布局会让单步读数交替（只看首步会误判）。
        nets.append((gained - prom) / prom)
        if first_prof is None:
            first_prof = rho - rho_prev - pat
        rho_prev = rho
    left = float(s.drho.to_numpy().astype(np.float64).mean())
    return nets, left, first_prof, pat


def _row_note(prof, pat):
    """逐格 (Δρ−drho)/drho：**只在真正写了源的格上**统计（壁行与两 z 边界列
    pat=0，把它们混进均值只会得到假读数）。"""
    m = pat > 0
    rows = np.where(m, prof / _DRHO, np.nan)
    with np.errstate(invalid="ignore"):
        per_row = np.nanmean(rows, axis=1)
    ok = ~np.isnan(per_row)
    i_worst = int(np.nanargmax(np.abs(np.where(ok, per_row, 0.0))))
    return (f"写源格 max |(Δρ−drho)/drho| = {np.nanmax(np.abs(rows)):.2e}"
            f"（行 {i_worst}）   全域净账同下")


def main():
    # f64：本探针只问「Δρ 是 drho 还是 0」，把浮点地板抬到判据量级之下。
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f64)
    print(f"=== drho → ρ 注入探针（grid={_NR + 1}x{_NZ}, drho={_DRHO}，"
          f"壁行/两 z 边界行不写 = 与 update_dS 的 is_bnd 同形）===")
    print("净账 = ΣΔρdV / Σdrho·dV − 1（0 = 精确注入；每步都读，AA 的奇偶交替才显形）\n")
    for name in ("strict", "strict-aa"):
        nets, left, prof, pat = _run(name)
        print(f"{name:10s} 逐步净账: " + "  ".join(f"{x:+.2e}" for x in nets))
        print(f"{'':10s} {_row_note(prof, pat)}   步后 drho 余值 = {left:+.3e}")
    print("\n判据（A19 修复前后同一条）：每腿每步 |净账| < 1e-03 且余值 = 0。")
    print("  09-24 修复前实测：strict/plain 净账 = −1.000e+00（100 % 从未注入），"
          "且步后余值 = +5.0e-02（既不消费也不清零 ⇒ 场里躺着一个从未被打出的"
          "待注入质量）；legacy = 0。")
    print("  步 2..N 的净账必须 ≈ −1.00：源在步 1 已被读+清零，不得重复注入。")
    print("  strict-aa 的注入落在**步 2**（phase A 写进本格局部槽、下一步的 phase B 才"
          "进 ρ）⇒ 总量正确、带一步滞后；AA 属 WIP 组合（2026-09-20 决策）只报数不建门。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
