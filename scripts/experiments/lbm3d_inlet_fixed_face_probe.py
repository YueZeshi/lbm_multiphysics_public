"""开放入口 + chemical fixedValue 的 flags=32（负种群）定位探针——干净重写版。

背景（ 登记）：
`mass_fraction` 形态下，化学 `fixedValue` 面配 flow **inlet** 时第一步就
fail-stop（`_species_transport_error` flags=32 = 某个单种群 < 0），而
concentration 同配置跑通、封闭墙 + fixedValue（现行绿路）跑通。长程既有
（abe36ea6 与 WP2 隔离树同炸），阻断开放出口的贯通冲排验收腿。旧探针
`_tmp_probe_wp5.py` 补丁堆积且有一个未解释的观测矛盾（init 后手动
`_prepare_species_transport_step()` 得 0，step 内同样调用却炸）。本探针按
子核逐段定位，把矛盾本身当成被测对象。

跑之前把预测写在这里、跑完不改口（仓库纪律，AGENTS「预注册判据」）：

  P1 负种群**首次出现的位置** = `_apply_mass_fraction_boundary`（fixedValue
     重建核），不是 `ab_step_fluid`/流送，也不是初始播种 ⇒ 手动 prepare 得 0
     与 step 内炸并不矛盾：校验网读的是**上一步产物**，而污染由上一步末尾
     的重建核写入。
  P2 负值只出现在**入口面格**（x=0），且集中在 `e·u < 0` 的槽（D3Q7 的 q2 与
     切向无关——切向 e·u=0 时 geq 与 fneq 都保号）；量级
     ≈ w_q·phi_nb·4|e·u| ≈ 0.125·0.4·0.2 = **1e-2**。
  P3 被判负的物种是**面值与内部值差别最大**的那个（本夹具 A：面 0.0 vs 内部
     0.4），不是固定某个物种。
  P4 失配判据（解析）：重建值 out_q = w·[C_face·(1+4e·u+8(e·u)²−2u²)
     + phi_nb·(−4 e·u)]（邻居取静止平衡态），对 `e·u = −|u|` 槽为负当且仅当
     C_face < phi_nb·4|u|/(1+4|u|+6u²) ≈ **0.246·phi_nb**（|u|=0.05、
     phi_nb=rho·Y=0.4 ⇒ 阈值 C_face ≈ 0.098）。⇒ 把 A 的面值从 0.0 抬到
     0.15 应当**不再炸**（`posA` 腿），把 |u| 从 0.05 降到 0.005 时阈值降到
     0.0098，面值 0.0 仍炸（`slow` 腿）。
  P5 concentration 同配置不炸（没有这条重建核），封闭墙 + fixedValue 不炸
     （u=0 ⇒ fneq ≡ 0）。这两条是**控制腿**，不是缺陷。

用法（每腿一进程，串行 CPU）：

    .venv/Scripts/python.exe scripts/experiments/lbm3d_inlet_fixed_face_probe.py zeroA
    ... posA | slow | conc | wall

判读：每段打印各物种 `g_comp`/`G_comp` 的最小值与 argmin、校验旗标、面格的
rho/v。`STEP` 行给出炸在第几子步。
"""

from __future__ import annotations

import os
import sys

for _k, _v in (("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
               ("OPENBLAS_NUM_THREADS", "1"), ("TI_CPU_MULTI_THREAD", "0")):
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402

FACES = ("left", "right", "down", "up", "forward", "back")
N, NY, NZ = 12, 4, 4

LEG_DEFAULTS = {
    # form, flow-left BC, inlet velocity, declared face Y (A,B,N2)
    "zeroA": ("mass_fraction", "inlet", 0.05, (0.0, 0.1, 0.9)),
    "posA": ("mass_fraction", "inlet", 0.05, (0.15, 0.1, 0.75)),
    "slow": ("mass_fraction", "inlet", 0.005, (0.0, 0.1, 0.9)),
    "conc": ("concentration", "inlet", 0.05, (0.0, 0.1, 0.9)),
    "wall": ("mass_fraction", "wall", 0.0, (0.0, 0.1, 0.9)),
    "flush": ("mass_fraction", "inlet", 0.05, (0.0, 0.1, 0.9)),
    "mf2d": ("mass_fraction(2D)", "inlet", 0.05, (0.0, 0.1, 0.9)),
    # zero inlet contrast: the declared face state EQUALS the interior, so the
    # extrapolation and the prescribed characteristic agree — any failure left
    # in this leg is not the contrast mechanism (attribution leg for the 2D
    # mirror).
    "mf2d_flat": ("mass_fraction(2D)", "inlet", 0.05, (0.4, 0.1, 0.5)),
}


def build(leg: str):
    from copy import deepcopy

    from LBM.config._case_factory import build_case
    from LBM.config._config_validator import validate_config

    form, left_flow, u_in, y_face = LEG_DEFAULTS[leg]
    cfg = build_case(dim=3, nx=N, ny=NY, nz=NZ, dx=1.0 / N, dt=1.0 / N**2,
                     name=f"wp5_{leg}", chemistry=True, temperature=False,
                     viscosity=0.05,
                     bc=dict.fromkeys(FACES, "wall"))
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chem = cfg["chemicalProperties"]
    template = deepcopy(chem["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chem["species"] = {k: deepcopy(template) for k in ("N2", "A", "B")}
    chem["inertSpecie"] = "N2"
    chem["reactions"] = []
    chem["diffusionForm"] = form
    for face, entry in cfg["boundaryCondition"].items():
        entry["chemical"] = {"type": "zeroGradient"}
    cfg["boundaryCondition"]["left"] = dict(cfg["boundaryCondition"]["left"])
    if left_flow == "inlet":
        # SI-first would need units; this probe declares lattice values on
        # purpose (it is about the closure, not the unit chain).
        cfg["basic"]["units"] = "lattice"
        cfg["boundaryCondition"]["left"]["flow"] = {
            "type": "inlet", "velocity": [u_in, 0.0, 0.0], "rho": 1.0}
        cfg["boundaryCondition"]["left"]["chemical"] = {
            "type": "fixedValue", "A": y_face[0], "B": y_face[1],
            "N2": y_face[2]}
    cfg["boundaryCondition"]["right"] = dict(cfg["boundaryCondition"]["right"])
    cfg["boundaryCondition"]["right"]["flow"] = {"type": "outlet", "rho": 1.0}
    assert validate_config(cfg, dim=3) == 0, cfg
    return cfg


def seed(lb):
    """Interior state: A=0.4, B=0.1, N2=0.5, rho=1, v=0 (the冲排 fixture's IC)."""
    shape = (N, NY, NZ)
    rho = np.array(np.broadcast_to(np.float32(1.0), shape), dtype=np.float32)
    a = np.array(np.broadcast_to(np.float32(0.4), shape), dtype=np.float32)
    b = np.array(np.broadcast_to(np.float32(0.1), shape), dtype=np.float32)
    lb.rho.from_numpy(rho)
    lb.v.fill(0)
    lb.solid.fill(0)
    by_name = {sp.name: sp for sp in lb.species if not sp.fix}
    if lb.species_diffusion_form == "mass_fraction":
        by_name["A"].S.from_numpy(a)
        by_name["B"].S.from_numpy(b)
        lb.inertSpecie.S.from_numpy((1.0 - a - b).astype(np.float32))
    else:  # concentration stores C = rho*Y
        by_name["A"].S.from_numpy(rho * a)
        by_name["B"].S.from_numpy(rho * b)
        lb.inertSpecie.S.from_numpy(rho * (1.0 - a - b))
    lb.init_kernel()
    lb._reset_pending_species_sources()
    lb._species_transport_error[None] = 0
    return by_name


def _worst(field_stack):
    """(min value, slot, cell) over a (7,nx,ny,nz) stack."""
    flat = int(field_stack.argmin())
    idx = np.unravel_index(flat, field_stack.shape)
    return float(field_stack.min()), int(idx[0]), tuple(int(v) for v in idx[1:])


def report(lb, by_name, tag: str):
    """One line per species: where the most negative population lives.

    `g` = the array the validation net reads (flag 32 fires on it), `G` = the
    post-stream distribution the rebuild kernel writes.  Reporting both tells
    the writer apart from the reader.
    """
    flag = int(lb._species_transport_error[None])
    face_rho = float(np.asarray(lb._logical_arr(lb.rho)[0]).mean())
    face_u = float(np.asarray(lb._logical_arr(lb.v)[0, :, :, 0]).mean())
    print(f"{tag:26s} flag={flag:3d} face0 rho={face_rho:.6f} "
          f"u_x={face_u:.6f} bc[0]={lb.bc[0]}")
    for name, sp in by_name.items():
        g = np.stack([np.asarray(lb._logical_arr(sp.g_comp[q]), dtype=np.float64)
                      for q in range(7)])
        gcap = np.stack([np.asarray(lb._logical_arr(sp.G_comp[q]), dtype=np.float64)
                         for q in range(7)])
        gv, gs, gc = _worst(g)
        Gv, Gs, Gc = _worst(gcap)
        print(f"    {name:3s} g min={gv:+.5e} slot q={gs} cell={gc}"
              f"   | G min={Gv:+.5e} slot q={Gs} cell={Gc}")
    return flag


def _prepare(lb, sp):
    """The transport prep is gated exactly as step() gates it (the concentration
    form has no capacity-gradient field, so launching it is a compile error)."""
    if lb.compiled_species_diffusion_form in ("mass_fraction",
                                              "mass_fraction_porous"):
        lb._prepare_species_transport_step()
        return report(lb, sp, "prepare")
    return 0


def substep(lb, sp, label: str):
    """One AB step, kernel by kernel, reporting after each launch."""
    f = _prepare(lb, sp)
    if f:
        raise SystemExit(f"flags at {label}/prepare")
    lb.ab_step_fluid()
    report(lb, sp, f"{label}/ab_step_fluid")
    lb.step_ab_solid_stream()
    report(lb, sp, f"{label}/solid_stream")
    if lb._species_fixed_face_present():
        lb._snapshot_mass_fraction_boundary()
        report(lb, sp, f"{label}/snapshot")
        lb._apply_mass_fraction_boundary()
        report(lb, sp, f"{label}/apply_rebuild")
    else:
        print(f"{label}/apply_rebuild SKIPPED (gate off)")
    lb.step_ab_macro_scalar()
    report(lb, sp, f"{label}/macro")
    rho_at_macro = np.asarray(lb._logical_arr(lb.rho), dtype=np.float64).copy()
    lb.step_ab_bc_tail()
    report(lb, sp, f"{label}/bc_tail")
    # 顺序差量化：标量宏量恢复用的 r_cap 是「NEE 前」的 rho，而步尾
    # sync_macro_from_f 之后的 rho 才是外部读到的——两者的差直接决定
    # |rho*Y − Σg| 的地板（3D 已登记项，本轮在驱动通道里第一次量到大小）。
    rho_after = np.asarray(lb._logical_arr(lb.rho), dtype=np.float64)
    rel = np.abs(rho_after - rho_at_macro) / np.maximum(rho_at_macro, 1e-30)
    print(f"   RHO_SHIFT {label}: max_rel={rel.max():.5e} "
          f"cells>3e-5={int((rel > 3e-5).sum())}/{rel.size} "
          f"mean_rel={rel.mean():.3e}")
    lb.t[None] += lb.dt
    lb.tLattice += 1


def flush(leg: str, steps: int) -> int:
    """冲排测量：贯通流下的示踪物库存 vs 真正跨越两个开口面的种群。

    相位必须对齐（第一版没对齐，把闭合差读成了 38 % 的「出口回灌」，是测量伪影）：
    某步**期间**离开域的是该步开始前坐在边界格上的法向槽，**进来**的是该步流送
    后落到边界格上的那个槽。所以每步在 step() 前读「将要出去」的两槽、step() 后读
    「刚刚进来」的两槽：

        出：x=0 的 G[q=2]（朝 −x，越界）  x=nx−1 的 G[q=1]（朝 +x，F01 drop）
        进：x=0 的 G[q=1]（入口规定槽）    x=nx−1 的 G[q=2]（出口缺失槽重建）

    于是 ΔI = Σ(进) − Σ(出) 应当**精确**成立（无反应、无源）。

    预注册判据（跑前写死，跑后不改口）：
      F1 贯通流是真的：入口/出口面内点 `<u_x>` 全程保持 O(u_in)（旧 all-wall 夹具
         在 ~h²/ν=20 步内被壁摩擦杀光——那条已随入口修复作废）。
      F2 库存按净吞吐下降，400 步内 I/I0 < 0.6。
      F3 账本闭合：`|(I0−I1) − Σ(进−出)| / I0 < 0.02`。
      F4 全程 flags=0（入口自引用缺陷已修，否则第 3 步 fail-stop）。
      F5 剖面单调（冲锋从入口向出口推进，无入口侧堆积）。

    裁决（ 跑后追加，预测原文不改）：
      F1 **成立** — u_x = 0.0500(入口)/0.0513(出口) 在 100/200/300/400 步各采样点
         全程维持（旧 all-wall 夹具 ~20 步内被壁摩擦杀光那条已作废）。
      F2 **不成立** — I/I0 = 0.658 @400 步 = 1.67 个停留时间（L/u = 240 步），
         平流预期 ≲0.35。
      F3 **判据本身不可用（本条是本探针的主要产出）** — 四条面通量整程合计
         （除以 I0）：入口进 0.000／入口出 0.940／出口进 6.551／出口出 5.563，
         逐速率先写 1.07 与 1.26 每步对 0.066 每步的真实下降。第一版据此读出的
         「出口净回灌 −0.188·I0/步 = 出口在做源」**撤回**：融合 collide+stream 核
         只把边界格的**碰撞前**种群暴露给外部，本步真正越界的那一份采不到，
         ~5 % 的相位误差足以翻转这个两大量之差；换成 step 前读「将出」、step 后读
         「刚进」的相位修正版仍给同一量级 ⇒ 说明是仪器分辨率问题，不是符号问题。
      F4 **成立** — 400 步 flags=0（入口自引用缺陷已修；修复前第 3 步即 fail-stop）。
      F5 **成立且是关键证据** — 剖面单调，但方向是**堆积**：Y_A 从 x=0 的 0.0118
         升到出口的 **0.6985**，高于初值 0.4 ⇒ 开放出口没有按测得的流速排出。
      ⇒ 站得住的两个直接量 = 库存速率 + 出口侧堆积；净通量恒等式在这个夹具里
         不是干净的正交判据。下一棒的正解 = 出口来向槽按内部上风格重建。
    """
    import LBM  # noqa: F401
    from LBM.app import run_case

    print("LBM.__file__ =", LBM.__file__)
    lb = run_case(build(leg), steps=0)
    sp = seed(lb)
    a = sp["A"]

    def inventory(field_stack):
        return float(sum(float(np.asarray(v, dtype=np.float64).sum())
                         for v in field_stack))

    def read():
        g = [np.asarray(lb._logical_arr(a.G_comp[q]), dtype=np.float64)
             for q in range(7)]
        return {
            "out_inlet": float(g[2][0].sum()), "out_outlet": float(g[1][-1].sum()),
            "in_inlet": float(g[1][0].sum()), "in_outlet": float(g[2][-1].sum()),
        }

    i0 = inventory([np.asarray(lb._logical_arr(a.g_comp[q]), dtype=np.float64)
                    for q in range(7)])
    net = {"out_inlet": 0.0, "out_outlet": 0.0, "in_inlet": 0.0, "in_outlet": 0.0}
    u_series = []
    for step in range(1, steps + 1):
        before = read()                      # what is about to cross outward
        lb.step()
        err = int(lb._species_transport_error[None])
        assert err == 0, f"F4 BROKEN at step {step}: flags={err}"
        after = read()                       # what crossed inward during the step
        for k in ("out_inlet", "out_outlet"):
            net[k] += before[k]
        for k in ("in_inlet", "in_outlet"):
            net[k] += after[k]
        if step % 100 == 0:
            v = np.asarray(lb._logical_arr(lb.v), dtype=np.float64)
            u_series.append((step,
                             float(v[0, 1:-1, 1:-1, 0].mean()),
                             float(v[-1, 1:-1, 1:-1, 0].mean())))
    g_now = [np.asarray(lb._logical_arr(a.G_comp[q]), dtype=np.float64)
             for q in range(7)]
    i1 = inventory(g_now)
    phi = sum(g_now)
    rho = np.asarray(lb._logical_arr(lb.rho), dtype=np.float64)
    net_flux = (net["in_inlet"] + net["in_outlet"]
                - net["out_inlet"] - net["out_outlet"])
    print("NET per I0:", {k: round(v / i0, 5) for k, v in net.items()})
    print(f"RESULT I/I0={i1 / i0:.5f}  claimed=exp(net)={np.exp(net_flux / i0):.5f}  "
          f"closure={abs((i0 - i1) - net_flux) / i0:.3e}", flush=True)
    print("u_face series (inlet,outlet):", u_series)
    print("Y_A(x) profile:", np.array2string(
        (phi / rho)[:, 1:-1, 1:-1].mean(axis=(1, 2)), precision=4))
    return 0


def main2d(leg: str, steps: int) -> int:
    """Same channel in 2D — `apply_mass_fraction_fixed_AB` is a 2D/3D PAIR of
    identical functions, so the self-reference is expected to reproduce here
    (the 2D validation net has the same flag-32 semantic, and
    tests/scalar/test_ab_bgk_mass_fraction.py has NO inlet leg at all: the
    combination was never exercised in either format)."""
    from copy import deepcopy

    import LBM  # noqa: F401
    from LBM.app import run_case
    from LBM.config._case_factory import build_case
    from LBM.config._config_validator import validate_config
    print("LBM.__file__ =", LBM.__file__)
    nx, ny = 12, 8
    cfg = build_case(dim=2, nx=nx, ny=ny, dx=1.0 / nx, dt=1.0, name="wp5_2d",
                     chemistry=True, temperature=False, viscosity=0.05,
                     bc=dict.fromkeys(("left", "right", "down", "up"), "wall"))
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk",
                        units="lattice")
    chem = cfg["chemicalProperties"]
    template = deepcopy(chem["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chem["species"] = {k: deepcopy(template) for k in ("N2", "A", "B")}
    chem["inertSpecie"] = "N2"
    chem["reactions"] = []
    chem["diffusionForm"] = "mass_fraction"
    for entry in cfg["boundaryCondition"].values():
        entry["chemical"] = {"type": "zeroGradient"}
    cfg["boundaryCondition"]["left"]["flow"] = {
        "type": "inlet", "velocity": [0.05, 0.0], "rho": 1.0}
    y = LEG_DEFAULTS[leg][3]
    cfg["boundaryCondition"]["left"]["chemical"] = {
        "type": "fixedValue", "A": y[0], "B": y[1], "N2": y[2]}
    # 2D still REJECTS zeroGradient on an open outlet (only 3D got the WP5
    # relaxation), so the OUTLET composition is pinned explicitly — at exactly
    # the interior value, so the only contrast in the fixture sits on the inlet
    # face being tested.  (An inlet feeding a CLOSED box is pathological by
    # construction: mass enters with nowhere to go, the pressure builds and the
    # first failure moves from step 1 to step 15 for reasons unrelated to the
    # closure under test — measured.)
    cfg["boundaryCondition"]["right"]["flow"] = {"type": "outlet", "rho": 1.0}
    cfg["boundaryCondition"]["right"]["chemical"] = {
        "type": "fixedValue", "A": 0.4, "B": 0.1, "N2": 0.5}
    cfg["initialCondition"]["chemical"] = {
        "A": {"value": 0.4}, "B": {"value": 0.1}, "N2": {"value": 0.5}}
    assert validate_config(cfg, dim=2) == 0, cfg
    lb = run_case(cfg, steps=0)
    for step in range(1, steps + 1):
        try:
            lb.step()
        except RuntimeError as exc:
            print(f"2D RAISED at step {step}: {exc}")
            for sp in lb.species:
                if sp.fix or sp.isInert:
                    continue
                for q in range(5):
                    arr = np.asarray(lb._logical_arr(sp.g_comp[q]),
                                     dtype=np.float64)
                    if not np.isfinite(arr).all() or arr.min() < 0.0:
                        idx = np.unravel_index(arr.argmin(), arr.shape)
                        print(f"   NEG {sp.name} q={q} min={arr.min():.5e} "
                              f"cell={tuple(int(x) for x in idx)}")
            return 1
        if step % 50 == 0:
            mins = [float(np.asarray(lb._logical_arr(sp.g_comp[q]),
                                     dtype=np.float64).min())
                    for sp in lb.species if not (sp.fix or sp.isInert)
                    for q in range(5)]
            print(f"2D step {step}: min population={min(mins):.5e}", flush=True)
    print("2D three-figure run clean")
    return 0


def main(leg: str) -> int:
    import LBM  # noqa: F401  (printed for tree provenance, per repo discipline)
    from LBM.app import run_case

    print("LBM.__file__ =", LBM.__file__)
    print("leg =", leg, "|", LEG_DEFAULTS[leg])
    if leg == "flush":
        return flush(leg, int(os.environ.get("FLUSH_STEPS", "400")))
    if leg.startswith("mf2d"):
        return main2d(leg, int(os.environ.get("PROBE_STEPS", "200")))
    lb = run_case(build(leg), steps=0)
    SP = seed(lb)
    print("declared face Y:",
          {name: float(lb._logical_arr(sp.s_BC)[0]) for name, sp in SP.items()})
    report(lb, SP, "post-init")
    lb._species_transport_error[None] = 0
    report(lb, SP, "post-init/manual-prepare:" + str(_prepare(lb, SP)))
    lb._species_transport_error[None] = 0
    for step in range(1, 4):
        try:
            substep(lb, SP, f"step{step}")
        except SystemExit as exc:
            print("RAISED:", exc)
            return 1
        err = int(lb._species_transport_error[None])
        if err:
            print(f"first error flags={err} at step {step}")
            return 1
    print("three staged steps, no flags")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "zeroA"))
