"""门：真实气体密度进入化学浓度入口（``basic.pressureEvolution`` 的化学半边）。

化学/物种簿的 ``phi = rho_lattice * Y`` 是格点口径，而速率律、消耗量、生成焓伴侣
都按 kg/m3 记账。本门钉住 加的换算：``lam = rho_real/rho_lattice``
（``_chemical._ax_conc_lam``）只进浓度入口，把 ``_ax_conc_nonfix`` 的返回值变成
真实浓度 ``rho_real * Y``。

三条判据：

1. **换算因子**：同一个格点态（同样的 ``sp_g_comp``、``rho``、T=736 K），武装
   gasState 的浓度 / 未声明 gasState 的浓度 == ``P0/(R_mix T)``（736 K 处 ≈0.46；
   即每个浓度幂此前被高估 ``lam^-n``：n=1 是 2.16 倍、n=2 是 4.7 倍）；
2. **历史恒等**：未声明 gasState 的腿上 ``lam`` 逐位 1.0（所有归档腿的 OFF 路径）；
3. **FIX 物种不进换算**：``_ax_conc_fix`` 读的 ``sp_FIX_S`` 本来就是 kg/m3，
   armed 前后逐位相同（否则固相消耗量会被重复换算）。

道次：``pytest tests/axisym/test_ax_chemistry_real_density.py -q``（快道，8x6、几步）。
"""

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.LBM_ax._chemical import _ax_conc_fix, _ax_conc_lam, _ax_conc_nonfix
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 8, 6
P0 = 101325.0
R_GAS = 297.0
T_REF = 300.0
T_SCALE = 1700.0
T_HOT = 736.0            # 688 K Park 腿的典型温度
S_HOT = (T_HOT - T_REF) / T_SCALE


@ti.kernel
def _probe_conc(s: ti.template(), conc: ti.template(), lam: ti.template()):
    for i, j in conc:
        cell_lam = _ax_conc_lam(s, i, j)
        lam[i, j] = cell_lam
        conc[i, j] = _ax_conc_nonfix(
            ti.static(s.sp_g_comp[0]), ti.static(s.r_field), i, j, cell_lam)


@ti.kernel
def _probe_fix_conc(s: ti.template(), out: ti.template()):
    for i, j in out:
        out[i, j] = _ax_conc_fix(ti.static(s.sp_FIX_S[0]), i, j)


def _solver(*, gas_state: bool, armed: bool):
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_specie("N2", False, 28.0)
    s.set_specie_diff("N2", 0.02)
    s.set_inert_specie("N2")
    # a FIX (solid) species: its book is sp_FIX_S, an absolute density already
    s.set_specie("C", True, 12.0)
    if gas_state:
        s.set_gas_state(P0, R_GAS, T_REF)
    if armed:
        s.set_pressure_evolution(True, source_momentum=False)
    s.init_simulation()
    s.set_time_lattice(1.0)   # step() re-runs the IC branch at t=0
    s.TF_S.fill(S_HOT)
    # a uniform transported book: phi = sum_q g_comp/r = 0.8 in every cell
    r = (np.arange(NR, dtype=np.float32) + 0.5) * 1.0
    phi = 0.8
    for q in range(5):
        s.sp_g_comp[0][q].fill(0.0)
    for q in range(5):
        s.sp_g_comp[0][q].from_numpy(
            (r[:, None] * phi / 5.0) * np.ones((1, NZ), dtype=np.float32))
    return s


def _probe(s):
    conc = ti.field(float, shape=(NR, NZ))
    lam = ti.field(float, shape=(NR, NZ))
    _probe_conc(s, conc, lam)
    return conc.to_numpy(), lam.to_numpy()


def test_concentration_carries_the_real_gas_density():
    hot = _solver(gas_state=True, armed=True)
    cold = _solver(gas_state=False, armed=False)
    conc_hot, lam_hot = _probe(hot)
    conc_cold, lam_cold = _probe(cold)

    T = hot.TF_v_ref + S_HOT * hot.TF_v_scale
    assert abs(T - T_HOT) < 1.0
    expect_lam = P0 / (R_GAS * T)
    rel = np.abs(conc_hot / conc_cold - expect_lam) / expect_lam
    assert rel.max() < 2e-6, (
        f"armed concentrations must be the real ones (x P0/(R T) = "
        f"{expect_lam:.4f}), got ratio "
        f"{(conc_hot / conc_cold).min():.4f}..{(conc_hot / conc_cold).max():.4f}")
    # liveness: phi really is non-zero, so the ratio is not 0/0
    assert conc_cold.max() > 1e-3
    # 判别性：旧口径（lam=1）在 736 K 处把浓度高估 1/0.46 = 2.16 倍
    assert expect_lam < 0.5, (
        "the 736 K case must be far from the anchor, otherwise the gate cannot "
        "tell the two books apart")


def test_lam_is_exactly_one_without_a_gas_state():
    cold = _solver(gas_state=False, armed=False)
    _, lam = _probe(cold)
    assert np.array_equal(lam, np.ones((NR, NZ), dtype=np.float32)), (
        "every archived leg (no gasState) must keep lam == 1.0 bitwise")
    assert lam.min() == 1.0 and lam.max() == 1.0


def test_fix_species_are_densities_and_are_not_converted():
    """sp_FIX_S 本来就是 kg/m3，arming 前后逐位相同。"""
    hot = _solver(gas_state=True, armed=True)
    cold = _solver(gas_state=False, armed=False)
    for s, value in ((cold, 0.25), (hot, 0.25)):
        s.sp_FIX_S[0].fill(value)
    out_cold = ti.field(float, shape=(NR, NZ))
    out_hot = ti.field(float, shape=(NR, NZ))
    _probe_fix_conc(cold, out_cold)
    _probe_fix_conc(hot, out_hot)
    assert np.array_equal(out_cold.to_numpy(), out_hot.to_numpy()), (
        "the FIX density must not be rescaled: it is already kg/m3")
    assert np.allclose(out_hot.to_numpy(), 0.25, rtol=0, atol=0)
