"""从 park_macro_ax_m3_688_zukrad_sep.yaml 生成诊断腿配置（只做三件事）：

1. 空间探针：OF 的三根探针沿径向（r ~ 0 / 6.25 / 12.2 mm，颗粒中截面 z=0.017），
   这里同几何补 TS/TF 的 6 个径向点探针，直接读固/气两相的径向剖面。
2. VTK 场输出：原配置 vtk.interval=20000 是**秒**（app.py: exportInterval=interval/dt），
   对 DT=1e-3 的 600 s 算例等于永不出图——改成 10 s。
3. endTime 150 s：剖面判据在 t<=150 s 就已充分可辨（OF 该窗口 100% 在记录内）。

radiation_mode 参数另给 surface-only 对照腿（analyticSphere，需删 absorptionCoeff）。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "park_macro_ax_m3_688_zukrad_sep.yaml"

# (r [m], z [m]) —— 与 OF meta.json 的探针约定对齐：中截面、避开坍缩轴用 r=2 mm 起
PROBE_R = (0.002, 0.004, 0.00625, 0.009, 0.011, 0.0122)
Z_MID = 0.017


def radial_probes() -> str:
    lines = []
    for r in PROBE_R:
        tag = f"{r * 1000:g}mm"
        for field, kind in (("TS.S", "Ts"), ("TF.S", "Tg")):
            lines += [
                "  - type: point",
                f"    field: {field}",
                f"    name: {kind}_r{tag}",
                f"    location: [{r}, {Z_MID}]",
            ]
    return "\n".join(lines)


def build(name: str, surface_only: bool, extra: list[tuple[str, str]] = (),
          end_time: float = 150.0, vtk_interval: float = 10.0) -> Path:
    text = BASE.read_text(encoding="utf-8")
    sub = [
        ("name: park_macro_ax_m3_688_zukrad_sep_688",
         f"name: {name}"),
        ("  endTime: 600.0", f"  endTime: {end_time}"),
        ("    interval: 20000\n    path: vtk_ax_zukrad_sep",
         f"    interval: {vtk_interval}          # 秒（exportInterval = interval/dt）；20000 对 600 s 算例永不出图\n    path: "
         f"vtk_{name}"),
        ("  output_dir: sampling_ax_zukrad_sep", f"  output_dir: sampling_{name}"),
    ]
    if surface_only:
        sub += [
            ("  surfaceAreaMode: volumetricSV", "  surfaceAreaMode: analyticSphere"),
            ("  absorptionCoeff: 180", "  absorptionCoeff: 0"),
        ]
    sub += list(extra)
    for old, new in sub:
        assert text.count(old) == 1, f"锚点不唯一/缺失: {old!r}"
        text = text.replace(old, new)

    anchor = "  - type: point\n    field: TF.S\n    name: TF_surface\n    location: [0.0, 0.0295]\n"
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + radial_probes() + "\n")

    out = ROOT / "configs" / f"{name}.yaml"
    out.write_text(text, encoding="utf-8", newline="\n")
    return out


# 入口速度：ax 的 dx/dt = 5e-4/1e-3 = 0.5 m/s 每 LU ⇒ 0.01 LU = 5 mm/s（与 3D 腿
# DX=DT=1e-3 下的 0.01 LU = 10 mm/s 同量级，不是 bug）。1e-4 LU = 0.05 mm/s ≈ 无对流，
# 用来隔离「孔隙气强迫贯穿流」对固相加热的贡献（Pe = uR/α_g = 0.64 → 对流并非可忽略）
SLOW_INLET = [(
    "      type: inlet\n      velocity:\n      - 0.0\n      - 0.005",
    "      type: inlet\n      velocity:\n      - 0.0\n      - 5.0e-05       # 0.05 mm/s"
    "（近无流；SI。原 1e-4 LU = 5e-5 m/s，units: si 后 yaml 直接写物理量）",
)]
# Darcy 阻力：β = eps·ν_lu·Dc_lu，Dc_lu = Dc·dx²。2.5e6 → β=0.015（无阻力）；
# 1e8 → β=0.6（显式 Guo 拖曳的稳定上限 β<2 ⇒ Dc ≲ 3.3e8 m⁻²，仍比 Park 8e14 低 6 个量级）
# ⚠️ 强 Darcy + 原入口 0.01 LU（5 mm/s）实测在 ~3100 步 ρ→1e12 爆炸（首版 surf_darcy 腿作废）：
#    颗粒被堵成近不透水面，而入口按整列速度盖章、z=0 截面 r<R 的那部分流量无处可去
#    = AGENTS 记载的「入口盖进堵塞截面 = 泵压封闭腔」同族。⇒ 强 Darcy 只与 SLOW_INLET 联用。
STRONG_DARCY = [
    ("      darcy: 2.5e6", "      darcy: 1.0e8"),
    ('      darcyUdf: "1/((1-X)/2.5e6 + X/1.25e4)"',
     '      darcyUdf: "1/((1-X)/1.0e8 + X/5.0e5)"'),
]
# ── OF 真值（ 从 porGasiFoam tutorial/macroTGA_688K_fine 直接读出）──
#   0/U: inlet fixedValue (0 0 0.01) = **0.01 m/s**；outlet inletOutlet(0)；wall (0 0 0)
#     ax 的 u_phys = u_lu·dx/dt = u_lu·0.5 m/s ⇒ OF 的 0.01 m/s = **0.02 LU**，
#     而家族配置写 0.01 LU = 0.005 m/s = **OF 的一半**（3D 腿 DX=DT=1e-3 ⇒ 0.01 LU
#     = 0.01 m/s 恰好正确 —— 只有 ax 腿因 dt≠dx 掉了一半，是 口径 bug 非求解器缺陷）
#   0/T: wall 688、inlet 688、outlet zeroGradient —— 与配置的 TF BC 一致 ✓
#   reactions: wood->tar (2.0e10, Ea/R=1.78e4 K, +1.10e5)、wood->char1 (2.51e7, 1.4e4, 0)、
#     char1->0.65char+0.35gas (1.38e10, 1.9e4, −2.1e5) —— 与配置 M1/M2/M3 逐项相同 ✓
#   heatTransferProperties: constCONV h=2.0 [W/m2K] × SAV=1e5 [1/m] → hΣ = 2e5 W/m3K
#     （我们 exchangeCoef 1000 × exchangeSurface 100 = 1e5，代码里只以乘积进方程 → 弱 2×）
#   solidThermophysicalProperties woodCoeffs: K=0.341, Cp=1800, rho=1050（表观 630）
#     → k_eff = 0.6·0.341 = 0.2046 ≈ 我们的 0.20487（口径已对），但 cp 我们取 1500
#     ⇒ α_OF = 0.2046/(630·1800) = 1.807e-7 vs 我们 2.17e-7（+20 % 偏快）、热惯量 −17 %
#     char/char1 物性 K=0.156 Cp=1054（α=1.41e-7）；LBM 单一固体物性无法分区
#   boundaryRadiationProperties ".*" ε=1（炉壁黑体）；辐射经 borderAs=180 [1/m]/borderL=1.5e-3 [m]
#     在颗粒表层体积沉积（我们 volumetricSV 把 S/V 乘到**全部**多孔格 = 体沉积，
#     analyticSphere 则打在 ~0.25 mm 厚的表面格 = 比 OF 更尖）
OF_VEL = [("      type: inlet\n      velocity:\n      - 0.0\n      - 0.005",
           "      type: inlet\n      velocity:\n      - 0.0\n      - 0.01         # OF 真值 0.01 m/s"
           "（SI 直写；原 0.02 LU，家族基线 0.005 m/s = OF 的一半）")]
# ── 内部孔隙气「热管」假设的判别腿（）──
# 观测：ax688_diag_analyticSphere 在**等中心温度**下 dT 只有 OF 的 0.54×（LBM 中心到
# 512.6 K 时 dT=89 K；OF 中心 512 K 时 dT≈165 K）——形状缺陷而非时间缺陷。
# 嫌疑：Darcy 阻力 2.5e6 m⁻² → β = eps·ν_lu·Dc_lu = 0.015 = **几乎无阻力**，
# 而 ax_vts_flow_probe 实测孔隙气贯穿整个颗粒（轴列 u_z 0.010→0.0047、TF 688→501 K）
# ⇒ 内部气流把热量直接送进核心 = 绕过径向导热的「热管」。
# Park 折算渗透率（AGENTS）= ε/B = **8.0e14 m⁻²** ⇒ β ≈ 7.2e6，legacy 的显式 Guo
# 拖曳（稳定上限 β≲2）**根本无法表达**；只有 strict 的隐式 _acceleration（1+0.5β）能上。
# `basic.flowFormat` was removed: strict (implicit Guo drag) is the only
# axisymmetric format, so this leg needs no format key at all.
FORMAT_STRICT = [("  streaming: ab\n", "  streaming: ab    # strict 唯一格式：隐式 Guo 阻力 ⇒ 可表达 Park 量级 Darcy\n")]
PARK_DARCY = [("      darcy: 2.5e6", "      darcy: 8.0e14          # Park Bw 折算到 Zuk 约定 = eps/B = 8e14 m^-2"),
              ('      darcyUdf: "1/((1-X)/2.5e6 + X/1.25e4)"',
               '      darcyUdf: "1/((1-X)/8.0e14 + X/4.0e12)"   # 炭化后 ×200 更透（Bc=200Bw）')]
OF_HX = [("      exchangeCoef: 1000", "      exchangeCoef: 2.0"),
         ("      exchangeSurface: 100", "      exchangeSurface: 1.0e5")]
OF_SOLID = [("    value: 2.17e-7          # k/(rho_s*cp) = 0.20487/(630*1500)",
             "    value: 1.807e-7         # OF 真值: 0.6·0.341/(630·1800)，见 porGasiFoam woodCoeffs"),
            ("  capacity:\n    type: constant\n    value: 1500",
             "  capacity:\n    type: constant\n    value: 1800   # OF porGasiFoam woodCoeffs Cp")]
# ── 解耦腿：只把 DT 减半，α_g 保持 1e-4（，§5(e) ② 的正判据）──
# 网格、物性不动 ⇒ d_lu(TF) 0.40→0.20 把径向-FV 子步从 m=2 降到 m=1。
# ⚠️ 但「物理量不动」不成立：入口 LU 速度未随 DT 折 ⇒ 物理入流 5→10 mm/s、ν_lu 0.06→0.03。
#    干净的同物理细时间步腿是下面的 `_dt_matched()`（dtr5e4 / dtr2p5e4）。若 α_eff 从 4.784e-7 回落到算术值 3.226e-7 附近
# ⇒ 超额绑定在 m=2 子步（数值），与 α_g 无关；若纹丝不动 ⇒ α_g=1e-4 那条腿的
# 超额是物理/口径，回到 α_g 扫描。（纯算子侧已由 ax_radial_deff_substep_probe 判为
# 「子步径向交付精确 1.0000」，所以本腿判的是**带换热/源项时**的同一子步路径。）
HALF_DT = [("  DT: 1e-3", "  DT: 5.0e-4          # 只减半时间步：TF d_lu 0.40→0.20 ⇒ 子步 m=2→1（α_g 不动）")]
# ── 去混叠腿（ §10.a）：HALF_DT 的读数是混叠的 ──
# 两腿的**径向-FV 子步离散其实逐点相同**（子步 dt 都 = DT/m = 5e-4、每子步 d_lu 都 = 0.2），
# 变的只是 LBM 级整步 dt（碰撞/流送 + 每步订一次的换热/辐射/化学源）。所以
# 「α_eff 4.784→3.047e-7」只证明超额是一阶 DT 截断，不能记在 m 跨界单一账上。
# 本腿 DT=2.5e-4 ⇒ d_lu=0.10 而 **m 保持 1**：m 不再变 ⇒ 只剩显式耦合层的 DT 截断。
# α_eff 停在 3.05e-7 ⇒ 超额归子步定义域；继续下滑 ⇒ 归耦合层，且 DT=1e-3 的全家族
# 生产腿（te/char/TS_c）带同量级时间截断，对标数字须标注 DT 口径。
# ⚠️ 本腿**作废**（ 实测）：还有一个更基础的混叠——入口 velocity 按 LU 原样盖章
#    （`app._load_flow_bc` 无单位换算），DT 减半不改它 ⇒ 物理入流 4× 且 β_lu ∝ dt 减半
#    ⇒ step≈900（t≈0.2 s）ρ→6.7e10 炸（§6「泵压封闭腔」同族）。去混叠请用 `_dt_matched()`。
QUARTER_DT = [("  DT: 1e-3", "  DT: 2.5e-4          # 再减半：d_lu 0.20→0.10，m 保持 1 ⇒ 只有 LBM 级 dt 变（去混叠判据）")]


def _dt_matched(dt_text: str, note: str):
    """同物理细时间步：只折 DT。

    `units: si` 迁移（）后 yaml 的 velocity 是物理量，loader 按 DX/DT
    换算 ⇒ 入流物理速度天然与 DT 无关，本函数不再需要速度同折（旧实现必须把
    入口 LU 速度与 DT 一起折，否则物理入流 2×/4×、QUARTER_DT 腿 ~900 步炸——
    那个陷阱随 SI-first 整体消失）。
    """
    return [
        ("  DT: 1e-3", f"  DT: {dt_text}          # {note}"),
    ]


# 基线 DT=1e-3 (m=2) → 5e-4 (m=1) → 2.5e-4 (m=1)：第三点只剩显式耦合层的 DT 截断
DTR5E4 = _dt_matched("5.0e-4", "同物理细时间步：d_lu 0.40→0.20 ⇒ 子步 m=2→1")
DTR2P5E4 = _dt_matched("2.5e-4", "同物理再减半：d_lu 0.20→0.10，m 保持 1 ⇒ 只剩显式耦合层")

# ── 清洁入口腿（，§13.a 的缺陷判别）──
# `app._load_chemical_bc` 的 concentration 分支只给 **fixedValue 块里显式列出的惰性物种**
# 盖章，未列出的反应物种（tar/syngas）静默落进 `zeroGradient`。本家族 86 处 fixedValue
# 化学块列出的键**只有 N2** ⇒ 入口带着本域自己的产物浓度回流：VTK 实测 tar 在两 z 面
# `T[:,0]==T[:,1]`、`T[:,67]==T[:,66]` 精确为 0，入口向内通量 5.073e-4 kg/s 对出口向外
# 4.552e-4 kg/s ⇒ 积分相消，600 s 五物种之和仍 = 1.0011×m0（净出流 ≤5e-6 kg）。
# 本腿只补两行（列出的值现在生效，见修复后的 `_load_chemical_bc`），判：
# ①全局积分是否终于下降（产物真被排走）；②tar 域内浓度是否回到 ρ_gas 量级
# （基线 50.7–107.8 kg/m³ vs 载体 ~1）；③te / char / TS_c 是否随之移动
# —— 若几乎不动，则失重判据对气相排出**不敏感**，§13 的验收结论不受影响。
CLEAN_INLET = [("    chemical:\n      type: fixedValue\n      N2: 1.0",
                "    chemical:\n      type: fixedValue\n      N2: 1.0"
                "\n      tar: 0.0      # §13.a：不列出 = 静默 zeroGradient（入口回收自己的产物）"
                "\n      syngas: 0.0")]

# ── 气相导热口径两点（，从 OF 源码逐条读出的方程形式）──
# 观测：surf_slowflow（入口 0.05 mm/s，近无对流）与 analyticSphere 基线**逐点相同**
#   （t=150 s：TS 中心 559.9 vs 560.4 K、边心差 68.9 vs 69.4 K）⇒ 剖面过平**不是对流**造成，
#   而是**纯扩散通道**（孔隙气导热）——所以旋钮是 α_g 而非 Darcy/入口速度。
# OF 源码事实（porousGasificationFoam-v2606）：
#   固相 volPyrolysis::solveEnergy(): composedK = K·(1−eps) = 0.6·0.341 = 0.2046，
#     rhoCp = rho·Cp·(1−eps) = 1050·1800·0.6 = 1.134e6 ⇒ alpha_s = 1.804e-7（与 OF_SOLID 腿同）
#   气相 EEqn.H: fvm::ddt(porosityF*rho, he) − fvm::laplacian(alphaEff, he)
#     ⇒ **容量乘 ε、导热不乘 ε**（alphaEff=kappa/cp，作用在 he 上即 kappa·∇²T）
#     ⇒ OF 孔隙气导热通道 = kappa_g ≈ 0.044 W/mK（体相值，未打折）；气相容量 = eps·rho·cp ≈ 207 J/m3K
# 我们的口径：`_flow.py::_fluid_diffusivity` CONSTANT 分支返回 TF_thermal_diff 且不做孔隙率加权
#   ⇒ 气相 k = alpha·rho·cp = 1e-4·1·1000 = 0.1 W/mK = OF 的 2.3×，容量 1000 = OF 的 4.8×
#   紧耦合极限（气固交换时标 1000/1e5 = 10 ms）下合并有效扩散率：
#     我们 (0.20487+0.1)/(630·1500) = 3.23e-7  vs  OF (0.2046+0.044)/1.134e6 = 2.20e-7 = **1.47×**
#   ⇒ 预测：alpha_g = 4.4e-5（= OF 的 kappa_g/(rho·cp)=0.044/1000）配 OF_SOLID(cp 1800) 后
#     合并 alpha = (0.20487+0.044)/1.134e6 = 2.195e-7 ≡ OF 2.20e-7 —— 若径向 dT 随之对上 OF，
#     剖面缺陷完全归因于传输口径（te 随之移动是后果而非新问题）。
# 注意：更「物理」的 eps·kappa_g = 0.0176 → alpha 1.76e-5 是 OF **没有**做的（OF 不打折），
#   保留 as 敏感性括号腿（判「形状对 alpha_g 的响应斜率」），但不是对标目标。
_GAS_ANCHOR = "  thermalDiff:\n    type: constant\n    value: 1e-4\n"
_GAS_COND = "  conductivity:\n    type: constant\n    value: 0.0258\n"


def of_gas(alpha: float) -> list[tuple[str, str]]:
    return [(_GAS_ANCHOR,
             f"  thermalDiff:\n    type: constant\n    value: {alpha:g}   # 气相等效导热口径："
             f"OF 孔隙气导热不乘 ε（kappa_g=0.044 → alpha=4.4e-5）；1.76e-5 = eps·kappa 敏感性腿\n")]


# 「物理 κ 口径」腿（task #11）：`_fluid_diffusivity` 的 DERIVED 分支就是 OF 的方程形式
#   D = kappa/(cp·rho)，同样不做 ε 加权（OF EEqn.H: laplacian(alphaEff, he)，alphaEff=kappa/cp）。
#   ⇒ 对标 OF 不必手算 alpha：写 kappa_g [W/mK] + type: derived 即自文档化，
#     且 kappa(T) 多项式/压缩性 ρ 漂移免费获得。与 ofgas 腿差 ~3 %（ρ 随流动变化）。
def of_gas_derived(kappa: float = 0.044) -> list[tuple[str, str]]:
    return [(_GAS_ANCHOR,
             "  thermalDiff:\n    type: derived"
             "   # D=kappa/(cp·rho)：与 OF alphaEff=kappa/cp 同形式，\n"
             "    # κ 用下面的物理值，不再手算 alpha（见报告 §5(d)）\n"),
            (_GAS_COND,
             f"  conductivity:\n    type: constant\n    value: {kappa:g}"
             "   # OF 孔隙气 kappa_g（N2 炉温 ~700 K；300 K 为 0.0258）\n")]


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    only = set(sys.argv[2:])          # 可选：只生成指定腿（避免重写已在跑的存量配置）
    DIAG_LEGS = [
        ("ax688_diag_volumetricSV", False, []),
        ("ax688_diag_analyticSphere", True, []),
        ("ax688_diag_surf_slowflow", True, SLOW_INLET),
        ("ax688_diag_surf_slowdarcy", True, SLOW_INLET + STRONG_DARCY),
        ("ax688_diag_surf_ofhx", True, OF_HX),
        ("ax688_diag_surf_ofsolid", True, OF_SOLID),
        ("ax688_diag_surf_offull", True, OF_HX + OF_SOLID),
        # 「内部孔隙气热管」判别对：两腿只差流格式 + Darcy 量级（入口都用 OF 真值流速），
        # 150 s 窗口即可判「等中心温度下的 dT」形状
        ("ax688_diag_ofvel_legacy", True, OF_VEL),
        ("ax688_diag_strict_parkdarcy", True, FORMAT_STRICT + PARK_DARCY + OF_VEL),
        # 气相导热口径两点（α_g = 4.4e-5 无 ε / 1.76e-5 = ε·k_g 与 OF 一致）
        ("ax688_diag_surf_ofgas", True, of_gas(4.4e-5)),
        ("ax688_diag_surf_ofgaseps", True, of_gas(1.76e-5)),
        # 解耦腿：α_g 保持 1e-4、只 DT 减半 ⇒ m=2→1（§5(e) ② 的正判据）
        ("ax688_diag_surf_finedt", True, HALF_DT),
        # 去混叠腿：m 保持 1、只再减 DT ⇒ 分离「子步定义域」与「显式耦合层 DT 截断」
        ("ax688_diag_surf_finedt2", True, QUARTER_DT),
        # 同物理（入流 5 mm/s）细时间步三点 —— §10.a 的正判据（上面两条 finedt 腿混着入流量）
        ("ax688_diag_surf_dtr5e4", True, DTR5E4),
        ("ax688_diag_surf_dtr2p5e4", True, DTR2P5E4),
        # 预测腿：全部 OF 传输口径（固 cp 1800 + hΣ 2e5 + κ_g + 入口真值流速）
        # ⇒ 合并有效扩散率 2.195e-7 ≡ OF 2.20e-7（见上），径向 dT 应对上 OF
        ("ax688_diag_surf_offullgas", True,
         OF_SOLID + OF_HX + OF_VEL + of_gas(4.4e-5)),
        # 同上但**不动入口**：§8 实测 OF_VEL（0.01→0.02 LU）在 600 s 腿 t≈195 s 引爆，
        # 而「合并 α≡OF」的验收只需要传输口径三项 ⇒ 这条才是可安全跑的验收腿，
        # offullgas 留到 #9 在 feat/ax-directed-z-bc 上复判后再启用。
        ("ax688_diag_surf_oftransport", True,
         OF_SOLID + OF_HX + of_gas(4.4e-5)),
        # 「物理 κ 口径」写法（task #11）：type: derived + kappa_g=0.044 —— 与 ofgas 腿
        # 同一条物理，只是不再手算 alpha；两腿之差 = ρ 随压缩性的 ~3 % 漂移
        ("ax688_diag_surf_ofgasderived", True, of_gas_derived()),
        # 「严格格式 + Zou-He 定向面」单旋钮腿（#9，feat/ax-directed-z-bc 上跑）：
        # 只改流格式（legacy G=r·f → strict Guo2009 隐式阻力），入口 LU 速度与 Darcy 都不动
        # ⇒ 与 ax688_diag_analyticSphere 基线之差 = 「格式 + 入口 BC 交付率」的净效应
        # （基线入口只交付标称流量 78.1 %，strict+ZH 给 99.5 %）。
        ("ax688_diag_surf_strictzh", True, FORMAT_STRICT),
        # 同上再把入口折到 OF 真值流速（0.01 LU = 5 mm/s，OF 给 10 mm/s）
        ("ax688_diag_strictzh_ofvel", True, FORMAT_STRICT + OF_VEL),
        # 清洁入口（§13.a 缺陷判别）：基线 + 入口列出 tar/syngas = 0
        ("ax688_diag_cleangas", True, CLEAN_INLET),
    ]
    if mode in ("diag", "all"):
        for name, surf, extra in DIAG_LEGS:
            if only and name not in only:
                continue
            print(build(name, surface_only=surf, extra=extra))
    if mode in ("long", "all"):
        # 600 s 全长度腿：OF 锚点窗口 <=453 s 全在记录内，tail（wood<=1% / Y_s<=0.25
        # / char90）必须跑满 600 s 才可判（150 s 诊断腿看不到）
        long_legs = {
            "ax688_long_analyticSphere": [],
            "ax688_long_ofsolid": OF_SOLID,
            "ax688_long_ofvel": OF_VEL,
            "ax688_long_offull": OF_SOLID + OF_HX + OF_VEL,
            "ax688_long_ofgaseps": of_gas(1.76e-5),
            # 全 OF 传输口径的 600 s 腿：offull 缺 α_g 修正（气相导热仍 2.3× 偏热），
            # §5(e) 结案后这条才是能直接对齐锚点表的「传输口径已对」版本
            "ax688_long_offullgas": OF_SOLID + OF_HX + OF_VEL + of_gas(4.4e-5),
            # 同腿去掉 OF_VEL 的安全版（§8：入口加倍 = 引爆旋钮而非「加热快一点」）
            # ⇒ #7/#8 的 600 s 验收应以这条为准
            "ax688_long_oftransport": OF_SOLID + OF_HX + of_gas(4.4e-5),
            # 验收腿 + 清洁入口（§13.a）：判「产物排不走」是否进入 te/char/TS_c 的账
            "ax688_long_cleangas": OF_SOLID + OF_HX + of_gas(4.4e-5) + CLEAN_INLET,
            # 600 s 的格式腿（§14）：format 选择器已删（strict 唯一格式），本腿与基线同口径；
            # 150 s 上格式不动 α_best（§14.c），但 600 s 的账里有两件事只有格式能答：
            #   ① legacy「沿程造流 26~32 % + 出口负通量精确 0」（§14.a/b）是否就是 §13.a
            #      「净出流为负、tar 库存 0.68×m0 悬在域内」的成因；
            #   ② §8 记录在 legacy 上的 600 s ρ 引爆（t≈195 s）是否在 strict 侧消失。
            "ax688_long_strictzh": FORMAT_STRICT,
            # §8 引爆的格式判别：= 引爆腿 `ax688_long_offull`（OF_SOLID+OF_HX+OF_VEL，
            # t≈194.8 s ρ→2.1e10、数据仅 t<=189 s 可用）与基线同格式（strict 唯一格式），
            # （即同一张腿上换 Zou-He 开口面 + 隐式 Guo 阻力）。
            # 判「入口翻倍就炸」是 legacy 的 r-ratio/整列盖章病，还是算例本身过载。
            "ax688_long_offullzh": OF_SOLID + OF_HX + OF_VEL + FORMAT_STRICT,
        }
        for name, extra in long_legs.items():
            if only and name not in only:
                continue
            print(build(name, surface_only=True, extra=extra,
                        end_time=600.0, vtk_interval=30.0))
    if mode in ("long1200", "all"):
        # 1200 s 窗口 = OF 锚点自身的记录长度（of3d/ofax 到 1200 s，char1 在 ~900 s 才归零）。
        # 动机（§15）：`char_m0_end` 取「本方末帧」，600 s 腿的 intermediate 还剩 1.25 %m0
        # ⇒ 0.88× 的 char 缺口里有多少纯粹是**窗口截断**，必须用同长度窗口才能剥出来。
        long1200_legs = {
            "ax688_long1200_oftransport": OF_SOLID + OF_HX + of_gas(4.4e-5),
        }
        for name, extra in long1200_legs.items():
            if only and name not in only:
                continue
            print(build(name, surface_only=True, extra=extra,
                        end_time=1200.0, vtk_interval=60.0))
