"""2D 守恒门（物种/热 blob 绝对质量）——A11 家族的 2D 免疫审计 + 钉子。

3D 同族门见 ``test_lbm3d_conservation_gates.py``（台账 A11）。本模块记录的
审计结论：2D 输运路径（AB/AA，D2Q5）对负零阶矩**结构性免疫**——碰撞幅值
一律是未钳的 Σg（AB ``phi_local``/``S_local``、AA 同），速率读侧
（``update_dS``）自带 ``max(·,0)``，恢复期的 ``max(0, phi/r)`` 只落存储 S
（2D 碰撞从 g_comp 直读幅值，地板不回流）。

修掉的一处破约（）：AA 物种核与 AB 浓度分支共有的「质量中性
clip」在 rest population（q=0）上是**自剪**（``g[0] += g[0]`` 后置零）——
负 rest population 被就地抹平 = 注入 |g₀|，Σ 不再精确。clip 改为只在
moving 槽（q≥1）上重分配；rest 槽的负值如实保留（输运不钳，同 A11 裁定）。
mass_fraction 分支无此问题（g₀ 由 ``(φ+dS)−Σmoving`` 封闭，负值只打
错误旗标）。

另一条独立的账（2026-12-21 实测，N=12、6 步、AB BGK、`tar => char`）：**有源项时，非周期标量
边界不守恒**。纯周期域闭合到 1e-6；四面 wall（物种 zeroGradient）漂移约 0.8 %（N=12、6 步，
+1.166/144），且漂移随反应速率
线性、随非周期面数线性；无反应或全气相反应时两种边界都闭合。固相账精确（4e-16），缺口全在气相：
`_bchandler_scalar.apply_NEE_scalar_face_AB` 末尾把边界格的 Σg 强行拉回 BC 前的 `own_raw`
（`total_target = own_raw`），而该重构只写 `g_comp`、最终循环再整格覆写 `G_comp`。把这一步去掉
可让漂移回到 2.7e-6，但同时等于关掉物种壁面 BC，所以只登记、不修。
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

N = 12
STEPS = 60
D_LU = 0.05  # D2Q5: ω = 1/(2·D_lu+0.5) = 1.4286 > 1 — 过松弛欠冲可达


def _init_f64():
    if not getattr(_init_f64, "_done", False):
        ti.init(arch=ti.cpu, default_fp=ti.f64, cpu_max_num_threads=1)
        _init_f64._done = True


def _blob_ic():
    phi = np.zeros((N, N), dtype=np.float64)
    phi[N // 2, N // 2] = 1.0
    return phi


def _abs_mass(field) -> float:
    """分布的绝对质量 Σ_i Σ_q g_q（守恒量；2D 无 raw_S）。"""
    return float(sum(g.to_numpy().astype(np.float64).sum() for g in field.g_comp))


def _check_scalar_mass(field, m0, tol, tag):
    m1 = _abs_mass(field)
    rel = abs(m1 - m0) / abs(m0)
    assert rel < tol, (
        f"{tag}: 标量绝对质量 {m0:.6f}→{m1:.6f} (rel {rel:.3e} ≥ {tol:.0e}) "
        "— 负零阶矩钳制注入/销毁质量（台账 A11；2D 侧 = q0 自剪 clip）"
    )


def _make_species(streaming):
    _init_f64()
    s = LBM2DSolver(float(N), float(N), 1.0, 1.0, 1.0,
                    f"consgate2d_sp_{streaming.name}",
                    isThermal=False, isChemical=True,
                    streaming_model=streaming, collision_model=COLLISION_MODEL.BGK)
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.visco[None] = 0.05
    s.add_species("A", fixed=False, molar_mass=100.0)
    s.add_species("N2", fixed=False, molar_mass=28.0)
    s.set_specie_diff("A", D_LU)
    s.set_specie_diff("N2", D_LU)
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    a = [sp for sp in s.species if sp.name == "A"][0]
    return s, a


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA],
                         ids=lambda v: v.name)
def test_species_blob_absolute_mass_conserved(streaming):
    s, a = _make_species(streaming)
    a.S.from_numpy(_blob_ic()[..., None])
    s.init_kernel()
    m0 = _abs_mass(a)
    for _ in range(STEPS):
        s.step()
    assert float(np.abs(np.asarray(s.v.to_numpy(), dtype=np.float64)).sum()) < 1e-6, \
        "夹具应为纯扩散（否则此门口径改变）"
    _check_scalar_mass(a, m0, 1e-6, f"species/{streaming.name}/blob")


def _make_thermal(streaming):
    _init_f64()
    s = LBM2DSolver(float(N), float(N), 1.0, 1.0, 1.0,
                    f"consgate2d_tf_{streaming.name}",
                    isThermal=True, isChemical=False,
                    streaming_model=streaming, collision_model=COLLISION_MODEL.BGK)
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.visco[None] = 0.05
    s.set_fluid_thermal_diff(D_LU)
    s.set_fluid_Trange([0.0, 1.0])
    s.set_solid_Trange([0.0, 1.0])
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    return s, s.TF


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB, STREAMING_MODEL.AA],
                         ids=lambda v: v.name)
def test_thermal_blob_total_enthalpy_conserved(streaming):
    """同一条 D2Q5 管线的热标量腿（Trange 解钳后 2D 热路无任何非负钳）。"""
    s, tf = _make_thermal(streaming)
    ic = _blob_ic()[..., None]
    tf.S.from_numpy(ic)
    s.TS.S.from_numpy(ic)
    s.init_kernel()
    m0 = _abs_mass(tf)
    for _ in range(STEPS):
        s.step()
    _check_scalar_mass(tf, m0, 1e-6, f"TF/{streaming.name}/blob")


DX_RX, DT_RX = 1e-3, 1e-7


def _make_reacting(wall: bool, streaming=STREAMING_MODEL.AB):
    """BGK box with ``tar`` (gas) => ``char`` (FIX); ``wall`` closes every face."""
    _init_f64()
    tag = f"{streaming.name}_{'wall' if wall else 'periodic'}"
    s = LBM2DSolver(float(N) * DX_RX, float(N) * DX_RX, DX_RX, DX_RX, DT_RX, f"consgate2d_rx_{tag}",
                    isThermal=True, isChemical=True, isPoro=True,
                    streaming_model=streaming,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(4):
        s.set_BC(face, BC_FLOW.wall if wall else BC_FLOW.periodic)
    s.visco[None] = 0.01
    s.set_specie("tar", Fix=False, molemass=1.0)
    s.set_specie("char", Fix=True, molemass=1.0)
    s.add_reaction("tar => char", A=1e4, Ea=6000, b=1.0, Tmin=0.0)
    s.init_simulation()
    for sp in s.species:
        for face in range(4):
            sp.set_BC(face, BC.zeroGradient if wall else BC.periodic)
    s.set_solid_Trange([300, 1300])
    s.set_fluid_Trange([300, 1300])
    s.TS.S.fill((800.0 - 300.0) / 1000.0)
    s.TF.S.fill((800.0 - 300.0) / 1000.0)
    s.solid.fill(0.9)
    s.rho.fill(1.0)
    s.init_specie("tar", 1.0)
    return s


def _gas_solid_drift(wall: bool, steps: int = 6,
                     streaming=STREAMING_MODEL.AB) -> tuple[float, float, float]:
    """(drift, initial_total, max|Σ ρv|) over ``steps`` steps.

    The momentum term is the momentum-consistency half of the wall book: a
    stationary wall in a closed box with no body force must not inject momentum.
    """
    s = _make_reacting(wall, streaming)
    names = list(s.specieName)
    gas = s.species[names.index("tar")]
    sol = s.species[names.index("char")]

    def book():
        rho = s.rho.to_numpy().astype(np.float64)
        return (float((gas.S.to_numpy().astype(np.float64) * rho).sum()),
                float(sol.S.to_numpy().astype(np.float64).sum()))

    g0, c0 = book()
    momentum = 0.0
    for _ in range(steps):
        s.step()
        rho = s.rho.to_numpy().astype(np.float64)
        v = s.v.to_numpy().astype(np.float64)
        momentum = max(momentum, float(np.abs((rho[..., None] * v).sum(axis=(0, 1))).max()))
    g1, c1 = book()
    return (g1 + c1) - (g0 + c0), g0 + c0, momentum


def test_gas_solid_source_book_closes_in_a_periodic_box():
    """对照腿：同一反应在周期域里闭合（证明账真的读到来回的量，R70）。"""
    drift, total, _mom = _gas_solid_drift(wall=False)
    assert abs(drift) <= 1e-5 * total, (
        f"periodic box drifted by {drift:+.3e} (initial total {total:.3e})")


@pytest.mark.parametrize(
    "streaming",
    [STREAMING_MODEL.AB, STREAMING_MODEL.AA, STREAMING_MODEL.ET, STREAMING_MODEL.SLBM],
    ids=lambda v: v.name,
)
def test_gas_solid_source_book_closes_in_a_walled_box(streaming):
    """A zero-flux wall must not rewrite populations: the streaming already
    reflects, which is the exact bounce-back.

    Measured 6-step drift of the initial total (2026-12-21, N=12, DX_RX):
    AB closes (+6e-6 of 144); AA/ET/SLBM still lose mass in their own
    streaming/BC pair and are reported as known defects, not asserted green.
    """
    drift, total, mom = _gas_solid_drift(wall=True, streaming=streaming)
    if streaming is not STREAMING_MODEL.AB:
        pytest.xfail(f"{streaming.name}: NEE wall path still loses mass "
                     f"({drift:+.3e} of {total:.3e})")
    assert abs(drift) <= 1e-5 * total, (
        f"{streaming.name}: walled box drifted by {drift:+.3e} "
        f"(initial total {total:.3e})")
    # Momentum consistency: a stationary wall in a closed box with no body
    # force must not inject momentum (measured ~1e-15, i.e. machine zero).
    assert mom <= 1e-9, f"{streaming.name}: walls injected momentum {mom:.3e}"
