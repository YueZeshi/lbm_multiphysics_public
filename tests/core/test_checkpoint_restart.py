"""test_checkpoint_restart.py — checkpoint/restart 往返冒烟测试 (R8)。

覆盖:
1. LBM3D export_checkpoint → 新求解器 import_checkpoint 后所有场逐位一致
   (D3Q19 分布、宏量场、BC 状态、元数据)
2. restart 流程语义: import 后调用 init_python()(runner 在 restart 模式
   使用, 替代 init_simulation) 不重置已恢复的场状态
3. 恢复后的求解器可继续 step(不崩溃)
4. LBM2D 往返回归(参照实现, 防止 runner 修复影响 2D):
   AB / ET(含 _et_strip_* 条带) / SLBM(无 f, 改存 u_slbm) 三种流送布局
5. LBM_ax 往返回归 (R10: AxialOutput 补齐 RunnableSolverInterface 表面,
   export_checkpoint/import_checkpoint 支持 axisym 格式)
6. 兼容性校验 : 跨格式/流送模式/网格错配在写入任何场之前
   以可读 ValueError 拒绝; 无标记的历史 checkpoint 仍可载入;
   原子写不留 .tmp 残留; find_latest_checkpoint 跳过损坏文件

使用 BGK + SPLIT 轻量配置控制 JIT 时间。
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, PORO_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.regression]


def _logger():
    lg = logging.getLogger("ckpt_test")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    lg.addHandler(logging.NullHandler())
    return lg


def _field_dict_3d(s):
    """收集 LBM3D 全部分布/宏量/BC 场 (与 export_checkpoint 保存集一致)。"""
    d = {}
    d["rho"] = s.rho.to_numpy()
    d["drho"] = s.drho.to_numpy()
    d["solid"] = s.solid.to_numpy()
    # 审计 S1/S2：几何角色场（稠密场，无条件分配）+ 编译期阻力模型随 checkpoint 往返
    d["wall_mask"] = s.wall_mask.to_numpy()
    d["porous_fraction"] = s.porous_fraction.to_numpy()
    if getattr(s, "poro", False):
        d["poro_model"] = np.array([int(s.poro_model)], dtype=np.int8)
    d["rhos"] = s.rhos.to_numpy()
    d["rhos0"] = s.rhos0.to_numpy()
    d["v"] = s.v.to_numpy()
    d["f"] = s.f.to_numpy()
    if s.streaming_model == STREAMING_MODEL.AB and hasattr(s, "F"):
        d["F"] = s.F.to_numpy()
    d["flow_error_int"] = s.flow_error_int.to_numpy()
    d["v_BC"] = s.v_BC.to_numpy()
    d["rho_BC"] = s.rho_BC.to_numpy()
    d["flow_BC"] = s.flow_BC.to_numpy()
    d["flow_kp"] = s.flow_kp.to_numpy()
    d["flow_ki"] = s.flow_ki.to_numpy()
    d["flow_measure_plane"] = s.flow_measure_plane.to_numpy()
    d["conv_speed"] = s.conv_speed.to_numpy()
    d["conv_alpha"] = s.conv_alpha.to_numpy()
    d["even_step"] = s.even_step.to_numpy()
    d["t"] = s.t.to_numpy()
    return d


def _field_dict_2d(s):
    """收集 LBM2D 核心场 (与 2D export_checkpoint 保存集一致)。

    按流送模式条件收集: SLBM 无 f (改收 u_slbm), ET 额外收集
    start-of-half 快照条带 (restart 后第一个半步的 clamp 读依赖它们)。
    """
    d = {}
    d["rho"] = s.rho.to_numpy()
    d["drho"] = s.drho.to_numpy()
    d["solid"] = s.solid.to_numpy()
    d["v"] = s.v.to_numpy()
    if hasattr(s, "f"):
        d["f"] = s.f.to_numpy()
    if s.streaming_model == STREAMING_MODEL.AB and hasattr(s, "F"):
        d["F"] = s.F.to_numpy()
    if hasattr(s, "u_slbm"):
        d["u_slbm"] = s.u_slbm.to_numpy()
    if hasattr(s, "_et_strip_x0"):
        d["et_strip_x0"] = s._et_strip_x0.to_numpy()
        d["et_strip_x1"] = s._et_strip_x1.to_numpy()
        d["et_strip_y0"] = s._et_strip_y0.to_numpy()
        d["et_strip_y1"] = s._et_strip_y1.to_numpy()
    d["flow_error_int"] = s.flow_error_int.to_numpy()
    d["v_BC"] = s.v_BC.to_numpy()
    d["rho_BC"] = s.rho_BC.to_numpy()
    d["flow_BC"] = s.flow_BC.to_numpy()
    d["flow_kp"] = s.flow_kp.to_numpy()
    d["flow_ki"] = s.flow_ki.to_numpy()
    d["conv_speed"] = s.conv_speed.to_numpy()
    d["conv_cfl"] = s.conv_cfl.to_numpy()
    d["conv_alpha"] = s.conv_alpha.to_numpy()
    d["even_step"] = s.even_step.to_numpy()
    d["t"] = s.t.to_numpy()
    return d


def _field_dict_ax(s):
    """收集 LBM_ax 全部导出场 (与 AxialOutput.export_checkpoint 保存集一致)。"""
    d = {}
    d["rho"] = s.rho.to_numpy()
    d["drho"] = s.drho.to_numpy()
    d["solid"] = s.solid.to_numpy()
    d["v"] = s.v.to_numpy()
    # D2Q9 volumetric distribution: SOA components
    G_np = s.G_comp.to_numpy()
    for k in range(9):
        d[f"G_{k}"] = G_np[:, :, k]
    if s.streaming_model == STREAMING_MODEL.AB:
        Gb_np = s.G_buffer.to_numpy()
        for k in range(9):
            d[f"G_buffer_{k}"] = Gb_np[:, :, k]
    d["bc_TF_val"] = s.bc_TF_val.to_numpy()
    d["bc_TS_val"] = s.bc_TS_val.to_numpy()
    d["TF_delay"] = s.TF_delay.to_numpy()
    d["TS_delay"] = s.TS_delay.to_numpy()
    if s.temperature:
        for tag, S, dS, g_comp, G_comp in (
            ("TF", s.TF_S, s.TF_dS, s.TF_g_comp, s.TF_G_comp),
            ("TS", s.TS_S, s.TS_dS, s.TS_g_comp, s.TS_G_comp),
        ):
            d[f"{tag}_S"] = S.to_numpy()
            d[f"{tag}_dS"] = dS.to_numpy()
            for k in range(5):
                d[f"{tag}_g_{k}"] = g_comp[k].to_numpy()
            if s.streaming_model == STREAMING_MODEL.AB:
                for k in range(5):
                    d[f"{tag}_G_{k}"] = G_comp[k].to_numpy()
        d["rhos"] = s.rhos.to_numpy()
        d["TS_exchangeCoef"] = s.TS_exchangeCoef.to_numpy()
        d["TS_exchangeSurface"] = s.TS_exchangeSurface.to_numpy()
        d["TS_emissivity"] = s.TS_emissivity.to_numpy()
        d["TS_Tambient"] = s.TS_Tambient.to_numpy()
        d["TS_radiation_surface"] = s.TS_radiation_surface.to_numpy()
        for tag in ("TF", "TS"):
            d[f"{tag}_bc_start"] = getattr(s, f"{tag}_bc_start").to_numpy()
            d[f"{tag}_bc_end"] = getattr(s, f"{tag}_bc_end").to_numpy()
            d[f"{tag}_bc_rate"] = getattr(s, f"{tag}_bc_rate").to_numpy()
            d[f"{tag}_bc_tstep"] = getattr(s, f"{tag}_bc_tstep").to_numpy()
            d[f"{tag}_bc_seg_times"] = getattr(s, f"{tag}_bc_seg_times").to_numpy()
            d[f"{tag}_bc_seg_temps"] = getattr(s, f"{tag}_bc_seg_temps").to_numpy()
            d[f"{tag}_bc_seg_count"] = getattr(s, f"{tag}_bc_seg_count").to_numpy()
    # porous coefficients always allocated in LBM_ax
    d["coefDarcy"] = s.coefDarcy.to_numpy()
    d["coefForchheimer"] = s.coefForchheimer.to_numpy()
    return d


def _assert_fields_equal(a, b):
    assert set(a) == set(b), f"field key mismatch: {set(a) ^ set(b)}"
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=f"field {k} differs")


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB])
def test_3d_checkpoint_roundtrip_bgk(tmp_path, streaming):
    """3D: 跑数步 → export → 新求解器 import → 逐位一致 → 可继续 step。"""
    kw = dict(
        X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
        name="ckpt3d", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=streaming,
    )
    s = LBM3DSolver(**kw)
    s.init_simulation()
    for _ in range(5):
        s.step()

    ckpt_dir = str(tmp_path / "ckpt")
    path = s.export_checkpoint(ckpt_dir)
    assert os.path.exists(path)
    before = _field_dict_3d(s)

    # 新求解器: 相同配置, 构造后未 init_simulation (restart 路径语义)
    s2 = LBM3DSolver(**kw)
    s2.import_checkpoint(path, None, _logger())
    after = _field_dict_3d(s2)
    _assert_fields_equal(before, after)
    assert s2.tLattice == s.tLattice

    # restart 流程: init_python() 不重置已恢复场 (runner restart 复用
    # _run_production 的语义)
    s2.init_python()
    after_init = _field_dict_3d(s2)
    _assert_fields_equal(before, after_init)

    # 恢复后可继续 step 不崩溃
    for _ in range(3):
        s2.step()
    assert np.all(np.isfinite(s2.rho.to_numpy()))
    assert np.all(np.isfinite(s2.v.to_numpy()))


def test_3d_checkpoint_roundtrip_poro_model_and_geometry(tmp_path):
    """审计 S1/S2：poro_model（ti.static 编译期分支）与 wall_mask/porous_fraction
    必须随 checkpoint 往返——restart 会话不重放 solid IC，否则阻力模型静默
    回落 SPHERICAL、几何角色场全零。"""
    kw = dict(
        X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
        name="ckpt3dporo", isThermal=False, isChemical=False, isPoro=True,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM3DSolver(**kw)
    s.init_simulation()
    mask = np.zeros((s.nx, s.ny, s.nz))
    mask[2, 2, 2] = 1.0
    s.set_poro_Darcy(mask, 2.5e6)
    wm = np.zeros((s.nx, s.ny, s.nz))
    wm[1, 1, 1] = 1.0
    pf = np.zeros((s.nx, s.ny, s.nz))
    pf[2, 2, 2] = 0.4
    s.wall_mask.from_numpy(wm)
    s.porous_fraction.from_numpy(pf)
    for _ in range(3):
        s.step()

    path = s.export_checkpoint(str(tmp_path / "ckpt"))
    before_wm = s.wall_mask.to_numpy()
    before_pf = s.porous_fraction.to_numpy()

    # 新求解器 = restart 会话语义：poro_model 停留 SPHERICAL 默认（配置无
    # porousMedia 节时 load_porous_config 早退），只能从 checkpoint 恢复
    s2 = LBM3DSolver(**kw)
    assert int(s2.poro_model) == int(PORO_MODEL.SPHERICAL)
    s2.import_checkpoint(path, None, _logger())
    assert int(s2.poro_model) == int(PORO_MODEL.DARCY)
    np.testing.assert_array_equal(s2.wall_mask.to_numpy(), before_wm)
    np.testing.assert_array_equal(s2.porous_fraction.to_numpy(), before_pf)
    np.testing.assert_array_equal(s2.coefDarcy.to_numpy(), s.coefDarcy.to_numpy())
    for _ in range(2):
        s2.step()
    assert np.all(np.isfinite(s2.rho.to_numpy()))
    assert np.all(np.isfinite(s2.v.to_numpy()))


def test_3d_checkpoint_porous_R_roundtrip_and_legacy_warning(tmp_path, caplog):
    """mass_fraction_porous 的容量 R 随 checkpoint 往返（ 导出）。

    Route-A 动态密度下 R=eps*rho_g 是演化状态（每步 R += sum(dS)）——不归档
    会让续算把容量重置成注入默认、而恢复的物种 g 仍携带已增长库存。两条腿：
    round-trip（导入暂存 → init_python 就绪门后消费，R 恢复到归档值而非
    注入默认）与 legacy accept 腿（剥掉 porous_R 键 = 前档案：
    仍可载入，但必须显式警告「增长史未恢复」——raise 腿必须配 accept 腿）。
    """
    def make(name):
        s = LBM3DSolver(
            X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
            name=name, isThermal=False, isChemical=True, isPoro=False,
            collision_model=COLLISION_MODEL.BGK,
            streaming_model=STREAMING_MODEL.AB,
        )
        s.add_species("N2")
        s.add_species("A")
        s.set_inert_specie("N2")
        s.set_species_diffusion_form("mass_fraction_porous")
        s.set_porous_transport_fields(rho_g=1.2)
        s.init_simulation()
        return s

    s = make("ckpt3dporR")
    # Simulate an evolved Route-A capacity (two booked steps would do the
    # same; writing the field directly keeps the leg JIT-cheap).
    grown = np.full((s.nx, s.ny, s.nz), 1.5, dtype=np.float32)
    s.porous_R.from_numpy(grown)
    path = s.export_checkpoint(str(tmp_path / "ckpt"))
    assert float(s.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(1.5, abs=1e-6)

    # Restart session: fresh solver, fields re-injected pre-import (same order
    # as runner restart: _load_initial → import → init_python).
    s2 = make("ckpt3dporR2")
    with caplog.at_level(logging.WARNING):
        s2.import_checkpoint(path, None, _logger())
    s2.init_python()
    assert float(s2.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(1.5, abs=1e-6), (
        "archived porous capacity not consumed by the init readiness gate"
    )
    for _ in range(2):
        s2.step()
    assert np.all(np.isfinite(s2.rho.to_numpy()))

    # Legacy archive (no porous_R key): still loadable, with a loud warning.
    with np.load(path) as ck:
        payload = {k: ck[k] for k in ck.files if k != "porous_R"}
    legacy_path = str(tmp_path / "ckpt" / "step_legacy.npz")
    np.savez(legacy_path, **payload)
    s3 = make("ckpt3dporR3")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        s3.import_checkpoint(legacy_path, None, _logger())
    assert "porous_R" in caplog.text and "growth history is NOT restored" in caplog.text
    s3.init_python()
    # Capacity stays at the injected default — the reset the warning names.
    assert float(s3.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(1.2, rel=1e-6)


def test_3d_checkpoint_poro_model_conflict_rejected(tmp_path):
    """S1：显式配置了不同阻力模型的会话不得静默切换（ti.static 分支）。"""
    kw = dict(
        X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
        name="ckpt3dporoc", isThermal=False, isChemical=False, isPoro=True,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM3DSolver(**kw)
    s.init_simulation()
    mask = np.zeros((s.nx, s.ny, s.nz))
    mask[2, 2, 2] = 1.0
    s.set_poro_Darcy(mask, 2.5e6)
    path = s.export_checkpoint(str(tmp_path / "ckpt"))

    s2 = LBM3DSolver(**kw)
    s2.init_simulation()
    s2.set_poro_Darcy_Forchheimer(mask, 1.0, 1.0)  # 显式配置 ≠ checkpoint 的 DARCY
    with pytest.raises(ValueError, match="conflicts"):
        s2.import_checkpoint(path, None, _logger())


def test_3d_legacy_poro_checkpoint_warns_and_loads(tmp_path, caplog):
    """S1/S2 向后兼容：旧档（无新键）照常载入 + 显式警告（不静默）。"""
    kw = dict(
        X=0.004, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
        name="ckpt3dporol", isThermal=False, isChemical=False, isPoro=True,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM3DSolver(**kw)
    s.init_simulation()
    mask = np.zeros((s.nx, s.ny, s.nz))
    mask[2, 2, 2] = 1.0
    s.set_poro_Darcy(mask, 2.5e6)
    path = s.export_checkpoint(str(tmp_path / "ckpt"))

    ckpt = dict(np.load(path))
    for k in ("poro_model", "wall_mask", "porous_fraction"):
        ckpt.pop(k, None)
    legacy = str(tmp_path / "legacy.npz")
    np.savez(legacy, **ckpt)

    s2 = LBM3DSolver(**kw)
    with caplog.at_level(logging.WARNING):
        s2.import_checkpoint(legacy, None, _logger())
    assert int(s2.poro_model) == int(PORO_MODEL.SPHERICAL)
    assert any("poro_model" in r.message for r in caplog.records)
    assert any("wall_mask" in r.message for r in caplog.records)
    assert any("porous_fraction" in r.message for r in caplog.records)


def _maybe_init_slbm(s):
    """2D SLBM 需要 init_slbm() (runner 在 _load_all 阶段调用)。"""
    if s.streaming_model == STREAMING_MODEL.SLBM and hasattr(s, "slbm"):
        s.slbm.init_slbm()


@pytest.mark.parametrize("streaming", [
    STREAMING_MODEL.AB,
    STREAMING_MODEL.ET,
    STREAMING_MODEL.SLBM,
])
def test_2d_checkpoint_roundtrip_bgk(tmp_path, streaming):
    """2D 往返回归 (防止 runner 修复影响 2D restart 路径)。

    AB (双缓冲 F)、ET (扭转槽位 + start-of-half 条带)、SLBM (无 f，
    宏量 u_slbm) 三种流送布局都走同一导出/导入路径。
    """
    kw = dict(
        X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=1e-4,
        name="ckpt2d", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=streaming,
    )
    s = LBM2DSolver(**kw)
    s.init_simulation()
    _maybe_init_slbm(s)
    for _ in range(5):
        s.step()

    ckpt_dir = str(tmp_path / "ckpt")
    path = s.export_checkpoint(ckpt_dir)
    before = _field_dict_2d(s)

    # 原子写：目录里只有完整的 step_*.npz，没有 .tmp.npz 残留
    assert os.listdir(ckpt_dir) == [os.path.basename(path)]

    s2 = LBM2DSolver(**kw)
    _maybe_init_slbm(s2)
    s2.import_checkpoint(path, None, _logger())
    after = _field_dict_2d(s2)
    _assert_fields_equal(before, after)
    assert s2.tLattice == s.tLattice

    s2.init_python()
    _assert_fields_equal(before, _field_dict_2d(s2))

    for _ in range(3):
        s2.step()
    assert np.all(np.isfinite(s2.rho.to_numpy()))


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB])
def test_ax_checkpoint_roundtrip_bgk(tmp_path, streaming):
    """LBM_ax (R10): 跑数步 → export → 新求解器 import → 逐位一致 → 可继续 step。

    AB + BGK + isThermal/isRadiation 覆盖 AxialOutput.export_checkpoint 的
    温度场/BC 状态分支 (D2Q9 + D2Q5 分布)。
    """
    kw = dict(
        Lx=0.004, Ly=0.004, nz=4, dx=0.001, dt=1e-4,
        name="ckptax", isThermal=True, isChemical=False, isPoro=False,
        isRadiation=True,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=streaming,
    )
    # L23: face-flux solid conduction is unconditional on AB thermal and has no
    # periodic stencil.  The default all-periodic BC is a streaming-only fixture
    # convention; give both solvers the same explicit non-periodic flow/scalar BCs
    # so the operator is well-posed and the checkpoint round-trip matches.
    def _bc(s):
        s.set_BC(0, BC_FLOW.axis)
        s.set_BC(1, BC_FLOW.wall)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_TS_BC(0, BC.zeroGradient)
        s.set_TS_BC(1, BC.fixedValue)
        s.set_TS_BC(2, BC.zeroGradient)
        s.set_TS_BC(3, BC.zeroGradient)

    s = LBM2DAxialSolver(**kw)
    _bc(s)
    s.set_initial_temperature(350.0)
    s.set_TF_BC_value(1, 400.0)
    s.set_TS_BC_value(1, 400.0)
    s.TS_Tambient[None] = 350.0
    s.set_rho_unity()
    for _ in range(3):
        s.step()

    ckpt_dir = str(tmp_path / "ckpt")
    path = s.export_checkpoint(ckpt_dir)
    assert os.path.exists(path)
    before = _field_dict_ax(s)

    # 新求解器: 相同配置, 直接 import (restart 路径语义)
    s2 = LBM2DAxialSolver(**kw)
    _bc(s2)
    s2.import_checkpoint(path, None, _logger())
    after = _field_dict_ax(s2)
    _assert_fields_equal(before, after)
    assert s2.tLattice == s.tLattice

    # restart 流程: init_python() 不重置已恢复场
    s2.init_python()
    _assert_fields_equal(before, _field_dict_ax(s2))

    # 恢复后可继续 step 不崩溃
    for _ in range(3):
        s2.step()
    assert np.all(np.isfinite(s2.rho.to_numpy()))
    assert np.all(np.isfinite(s2.v.to_numpy()))


# ── 兼容性校验（ 续算完善） ────────────────────────────────
# 导入前拒绝错配（跨格式 / 流送模式 / 网格），错误信息可读而非
# Taichi 深处的形状断言；旧格式（无标记）继续可载入。


def test_import_rejects_cross_format_checkpoint(tmp_path):
    """2D checkpoint 载入 3D 求解器（同网格形状）→ 格式标记报错。"""
    kw2d = dict(
        X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=1e-4,
        name="fmt2d", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM2DSolver(**kw2d)
    s.init_simulation()
    path = s.export_checkpoint(str(tmp_path / "ckpt"))

    kw3d = dict(kw2d, Z=0.001, name="fmt3d")  # 同 (4,4,1) 形状
    s3d = LBM3DSolver(**kw3d)
    with pytest.raises(ValueError, match="LBM2D"):
        s3d.import_checkpoint(path, None, _logger())


def test_import_rejects_streaming_mismatch(tmp_path):
    """AB checkpoint 载入 AA 求解器（同网格）→ 流送布局报错。"""
    kw_ab = dict(
        X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=1e-4,
        name="stm_ab", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM2DSolver(**kw_ab)
    s.init_simulation()
    path = s.export_checkpoint(str(tmp_path / "ckpt"))

    s_aa = LBM2DSolver(**dict(kw_ab, streaming_model=STREAMING_MODEL.AA, name="stm_aa"))
    with pytest.raises(ValueError, match="streaming"):
        s_aa.import_checkpoint(path, None, _logger())


def test_import_rejects_grid_mismatch(tmp_path):
    """checkpoint 网格 (4,4,1) 载入 (5,4,1) 求解器 → 形状校验报错。"""
    kw = dict(
        X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=1e-4,
        name="grid_a", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM2DSolver(**kw)
    s.init_simulation()
    path = s.export_checkpoint(str(tmp_path / "ckpt"))

    s_big = LBM2DSolver(**dict(kw, X=0.005, name="grid_b"))
    with pytest.raises(ValueError, match="rho"):
        s_big.import_checkpoint(path, None, _logger())


def test_import_rejects_species_form_mismatch(tmp_path):
    """3D checkpoint 的 species_form 标签与求解器不符 → 载入前拒绝；无该键 → 老档照旧。

    concentration 存 g=S 而 mass_fraction 存 g=rho*Y，数组名完全相同——跨形式
    续算会把每一格种群按错误的容量重解释，且不会有任何报错。accept 腿（剥掉
    species_form 键）按 AGENTS「raise 腿必须配 accept 腿」同批钉住：无标记的
    历史 checkpoint 不能被新标签挡住。"""
    kw = dict(
        X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=1e-4,
        name="form3d", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM3DSolver(**kw)
    s.init_simulation()
    path = s.export_checkpoint(str(tmp_path / "ckpt"))

    with np.load(path) as ck:
        data = {key: ck[key] for key in ck.files}
    assert str(data["species_form"][0]) == "concentration"

    data["species_form"] = np.array(["mass_fraction"])
    np.savez(path, **data)
    with pytest.raises(ValueError, match="diffusionForm"):
        s.import_checkpoint(path, None, _logger())

    del data["species_form"]
    np.savez(path, **data)
    s.import_checkpoint(path, None, _logger())   # legacy archive: accepted


def test_legacy_checkpoint_without_markers_still_loads(tmp_path):
    """剥离 ckpt_format/streaming 标记（等价历史 checkpoint）→ 仍可载入。"""
    kw = dict(
        X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=1e-4,
        name="legacy", isThermal=False, isChemical=False, isPoro=False,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s = LBM2DSolver(**kw)
    s.init_simulation()
    for _ in range(3):
        s.step()
    path = s.export_checkpoint(str(tmp_path / "ckpt"))
    before = _field_dict_2d(s)

    with np.load(path) as ckpt:
        payload = {k: ckpt[k] for k in ckpt.files if k not in ("ckpt_format", "streaming")}
    legacy_path = str(tmp_path / "ckpt" / "step_legacy.npz")
    np.savez(legacy_path, **payload)

    s2 = LBM2DSolver(**kw)
    s2.import_checkpoint(legacy_path, None, _logger())
    _assert_fields_equal(before, _field_dict_2d(s2))


def test_find_latest_checkpoint_skips_corrupt(tmp_path):
    """损坏的最新 checkpoint 被跳过，回落到上一份完好文件。"""
    from LBM.util.checkpoint import find_latest_checkpoint

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    # 完好：step 900；损坏（写一半被杀）：step 1000
    good = ckpt_dir / "step_0000900.npz"
    np.savez(good, tLattice=np.array([900], dtype=np.int32))
    (ckpt_dir / "step_0001000.npz").write_bytes(b"PK_corrupted_truncated")

    assert find_latest_checkpoint(str(ckpt_dir)) == str(good)

    # 全部损坏 / 目录不存在 → None，不抛异常
    good.unlink()
    assert find_latest_checkpoint(str(ckpt_dir)) is None
    assert find_latest_checkpoint(str(tmp_path / "nope")) is None
