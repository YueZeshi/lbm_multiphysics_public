"""Generate the four OF-parity legs for the 736 K ax pyrolysis family .

User request : "需要改的是 darcy 应该是 6e10 而不是 2.5e6 气相热容改成
NASA7 参数从 of 数据中找 然后试试固相热扩散改成 derived，然后试试组分扩散系数改成
固定 schmidt 和 sutherland".

Each leg changes EXACTLY ONE physical knob relative to the base (the
Sutherland-viscosity 736 K leg), so that every delta in the comparison table is
attributable (AGENTS R64: comparison legs must be explicitly identifiable).

Text surgery only -- read / modify / write, never a YAML round-trip (AGENTS R50):
a ruamel round-trip would re-order keys, drop comments and change quoting.

Legs (base = configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml):

  darcy6e10     initialCondition.solid.particle.darcy 2.5e6 -> 6.0e10
                (Zuk Table 9 D_c = the OF snapshot's Df; the repo's 2.5e6 is a
                carrier-capacity-forced apparent value, 2.4e4x larger)
  capNASA7      thermalPropertiesFluid.capacity  constant 1000 -> NASA7
                (OF janaf Cp/Ru rows converted to the ax MASS basis Cp/Ru/M)
  solidderived  thermalPropertiesSolid.thermalDiff  constant -> derived
                (alpha_s = k_s/(rho_s*cp_s) evaluated at run time; solid
                conductivity/capacity stay on the per-species "mixture" lane)
  scmschmidt    every fluid species: diffusivity constant -> {type: Schmidt,
                Sc: 0.694, Tref: 736} + per-species dynamic Sutherland
                viscosity (OF sutherlandTransport As/Ts) so the ax Schmidt
                channel can resolve D = nu(Tref)/Sc at load time

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_parity_leg_maker.py
    .venv/Scripts/python.exe scripts/experiments/ax_parity_leg_maker.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

BASE = REPO / "configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml"
OUTDIR = REPO / "benchmarks/park3_ax/parity_legs_2026-10-22"

# --- OF-sourced constants -------------------------------------------------
# OF janaf (NASA-7 form) Cp/Ru rows, MOLAR basis:
#   docs/of/of_reference_case_parameters.yaml:285-286 (low/high rows)
#   lowCpCoeffs: [3.29868, 0.00140824, -3.96322e-06, 5.64152e-09, -2.44486e-12,
#                 -1020.9, 3.95037]
#   highCpCoeffs:[2.92664, 0.00148798, -5.68476e-07, 1.0097e-10, -6.75335e-15,
#                 -922.798, 5.98053]
# The ax NASA-7 channel evaluates cp = (a0 + a1*T + ...) * R with NO division by
# the molar mass (src/LBM/LBM_ax/_io.py:3610-3625), so the rows must be
# converted to the MASS basis Cp/Ru/M with M = 28.0134 kg/kmol
# (3.29868/0.0280134 = 117.75365).  Same numbers as
# src/LBM/LBM_ax/_eucken.py:39-42 (N2_NASA7) and the ofeucken leg
# benchmarks/park3_ax/tscan_ofeucken_/ax_T736_park3_ofeucken.yaml:93-98.
OF_NASA7_ROWS = (
    "[117.75365, 0.050270228, -0.00014147587, 2.0138648e-07, -8.7274661e-11, "
    "-36443.274, 141.01716]",
    "[104.47286, 0.053116723, -2.0293003e-05, 3.6043465e-09, -2.410757e-13, "
    "-32941.307, 213.48819]",
)
OF_NASA7_TRANGE = "[200.0, 1000.0, 5000.0]"  # OF Tlow / Tcommon / Thigh

# Sc = Pr of the OF N2 block (mu*cp/kappa at 736 K) -> unit Lewis number, so
# D = alpha(736 K).  NOT an OF truth: the OF snapshot carries no Pr/D/Sc
# (multiComponentMixture keeps its own transport table).  Source of the number:
# scripts/experiments/create_park_macro_m3_tscan_ofphysical.py:76.
OF_PR_736 = 0.694

# OF sutherlandTransport: docs/of/of_reference_case_parameters.yaml:287
OF_AS = "1.672120e-06"  # [Pa s] -- dynamic
OF_TS = "170.672"      # [K]


def _replace_once(text: str, old: str, new: str, what: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(
            f"FAILED: expected exactly 1 occurrence of {what}, found {n}\n"
            f"--- needle ---\n{old}\n"
        )
    return text.replace(old, new)


def _identity(text: str, tag: str) -> str:
    """Give the leg its own name and output directories (non-physics)."""
    text = _replace_once(
        text,
        "  name: park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb_suth\n",
        f"  name: park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb_suth_{tag}\n",
        "basic.name",
    )
    for key, old, new in (
        ("vtk", "runs/vtk_axT736_ngs_dh_nb_suth", f"runs/vtk_axT736_ngs_dh_nb_suth_{tag}"),
        ("ckpt", "runs/ckpt_axT736_ngs_dh_nb_suth", f"runs/ckpt_axT736_ngs_dh_nb_suth_{tag}"),
        ("snapshot", "runs/snap_axT736_ngs_dh_nb_suth.yaml",
         f"runs/snap_axT736_ngs_dh_nb_suth_{tag}.yaml"),
        ("sampling", "runs/sampling_axT736_ngs_dh_nb_suth",
         f"runs/sampling_axT736_ngs_dh_nb_suth_{tag}"),
    ):
        text = _replace_once(text, old, new, f"output path {key}")
    return text


def _header(text: str, tag: str, title: str, body: str) -> str:
    """Prepend the leg's provenance header to the base text."""
    return (
        f"# --- parity leg '{tag}' (2026-10-22) --------------------------\n"
        f"# {title}\n"
        f"#\n"
        f"{body}\n"
        f"# 基腿 = configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml\n"
        f"# （Sutherland 黏度版）。本腿只改一处物理旋钮，其余（含 name 与四个输出目录）\n"
        f"# 都是身份/隔离改动；A/B 读数见\n"
        f"# tests/docs/experiments/ax_parity_legs_2026-10-22.md\n"
        f"# -----------------------------------------------------------\n"
    ) + text


# --- the four single-knob edits ------------------------------------------


def leg_darcy6e10(text: str) -> str:
    body = (
        "# 物理改动（唯一一处）：initialCondition.solid.particle.darcy\n"
        "#   2.5e6 -> 6.0e10  (Zuk Table 9 的 D_c = OF 快照 Df 的值)\n"
        "# 背景（本腿必须带的三件事，都保持原样）：\n"
        "#   * porousModel: darcy-high 不能改成 darcy —— darcy 通道的 Padé 映射\n"
        "#     (1-b/2)/(1+b/2) 在 b>2 时变负（动量被反射），darcy-high 的 exp(-b)\n"
        "#     永不反射；本腿 b = eps*nu_lu*D_lu = 0.4*(0.0936..0.1841)*6e4\n"
        "#     = 2246..4418。\n"
        "#   * dragSeedCompensation: true 不能改 false —— 显式 false 会压过车道。\n"
        "#   * pyroMassSourceEnthalpy: false 是 6e10 的决定性开关（开着会在\n"
        "#     t≈180-190 s NaN；关着 600 s 有限，载体 rho_lat 峰值 2.29）。\n"
        "#   * 800 s 超出已验证窗口（E2 腿只验到 600 s）。\n"
        "# 口径提醒：仓库的 darcy 键不是 Zuk 约定，2.5e6 是被载体容量逼出来的\n"
        "# 标定值（比 Zuk 的 6e10 高 2.4e4 倍）；改 6e10 让数字对上表，不等于物理\n"
        "# 更忠实。载体健康度读 rho_lat，不读 p_abs/rho_g。"
    )
    text = _header(text, "darcy6e10", "darcy 2.5e6 -> 6.0e10（Zuk Table 9 / OF Df 真值）", body)
    text = _identity(text, "darcy6e10")
    text = _replace_once(
        text,
        "      darcy: 2.5e6\n",
        "      darcy: 6.0e10          # Zuk Table 9 D_c (= OF Df)；见本文件头\n",
        "particle.darcy",
    )
    return text


def leg_capNASA7(text: str) -> str:
    body = (
        "# 物理改动（唯一一处）：thermalPropertiesFluid.capacity\n"
        "#   {type: constant, value: 1000} -> {type: NASA7, ...}\n"
        "# 系数来源 = OF 快照的 janaf（N2 类集总气体的 NASA-7 形 Cp/Ru 两行）\n"
        "#   docs/of/of_reference_case_parameters.yaml:285-286\n"
        "# ax 的 NASA-7 通道按质量基求 cp = (a0+a1*T+...)*R，不除摩尔质量\n"
        "#   （src/LBM/LBM_ax/_io.py:3610-3625）⇒ 系数已按 M=28.0134 kg/kmol\n"
        "# 除过（与 src/LBM/LBM_ax/_eucken.py:39-42 N2_NASA7 同一组数）。\n"
        "# 已知连带效应（必须一起读）：本族 kappa_eff(T) 多项式是在 cp=1000\n"
        "# 恒定的假设下拟合的（见本腿上一段的 κ 注释），所以 alpha = kappa_eff/(rho*cp)\n"
        "# 会随 cp 比值缩小（736 K: cp 1000 -> 1104 ⇒ alpha ×0.906）。要保持 alpha\n"
        "# 与 OF 一致得重拟合 kappa_eff 或走 eucken 通道（那条通道在 2026-10-20\n"
        "# 树上 step 700 NaN，根因未定位）。\n"
        "# Trange 取 OF 的 Tlow/Tcommon/Thigh；本腿气相温度带 250-2300 K 在带内。"
    )
    text = _header(text, "capNASA7", "气相热容 constant 1000 -> NASA7（OF janaf 质量基系数）", body)
    text = _identity(text, "capNASA7")
    text = _replace_once(
        text,
        "  capacity:\n"
        "    type: constant\n"
        "    value: 1000\n",
        "  capacity:\n"
        f"    type: NASA7\n"
        f"    Trange: {OF_NASA7_TRANGE}   # OF Tlow/Tcommon/Thigh\n"
        f"    data:\n"
        f"    - {OF_NASA7_ROWS[0]}\n"
        f"    - {OF_NASA7_ROWS[1]}\n",
        "thermalPropertiesFluid.capacity",
    )
    return text


def leg_solidderived(text: str) -> str:
    body = (
        "# 物理改动（唯一一处）：thermalPropertiesSolid.thermalDiff\n"
        "#   {type: constant, value: 1.6534391534391534e-07} -> {type: derived}\n"
        "# derived = alpha_s = k_s/(rho_s*cp_s) 运行时求值；本腿的固相 conductivity /\n"
        "# capacity 已经在 {type: mixture} 通道上（每个固相组分用自己的 k/cp）。\n"
        "# 不设 derivedK: solidFraction —— ax 侧那是个已知失效的 no-op（会双算\n"
        "# 一次分母，alpha 掉一半：1.084e-07 -> 2.168e-08，devlog 2026-10-20）。\n"
        "# 基线常数 1.6534391534391534e-07 = wood 的 k/(rho*cp) = 0.25/(630*2400)。"
    )
    text = _header(text, "solidderived", "固相热扩散 constant -> derived（α_s 由物种 k/cp 导出）", body)
    text = _identity(text, "solidderived")
    text = _replace_once(
        text,
        "  thermalDiff:\n"
        "    type: constant\n"
        "    value: 1.6534391534391534e-07 # 参考值（wood 锚定）；传输容量走 mixture\n",
        "  thermalDiff:\n"
        "    type: derived          # alpha_s = k_s/(rho_s*cp_s)，runtime 求值；见本文件头\n",
        "thermalPropertiesSolid.thermalDiff",
    )
    return text


def _schmidt_block(old_value: str, old_comment: str = "") -> str:
    return (
        "      diffusitivity:\n"
        "        # 固定 Schmidt（Sc = Pr_N2，单位 Lewis ⇒ D = alpha(736 K)）+ 逐物种\n"
        "        # Sutherland 动力黏度（OF sutherlandTransport 口径，As 是 [Pa s]）。\n"
        "        # ax 的 Schmidt 通道在载入期只解一个常数 D = nu(Tref)/Sc（不是 D(T)）：\n"
        "        #   nu(736) = mu/RT/P0 = 3.682425e-5/(296.945*736/101325) = 7.9444e-5\n"
        "        #   D      = 7.9444e-5/0.694 = 1.1447e-4 m2/s  (基线常数值 1e-5 的 11.4 倍)\n"
        f"        # 注：基线常数 {old_value} 是仓库标定值，OF 快照里没有逐物种 D/Sc 真值。\n"
        "        type: Schmidt\n"
        f"        Sc: {OF_PR_736}\n"
        "        Tref: 736.0\n"
        "      viscosity:\n"
        "        type: sutherland\n"
        f"        As: {OF_AS}\n"
        f"        Ts: {OF_TS}\n"
        "        Tref: 736.0\n"
        "        dynamic: true\n"
    )


def leg_scmschmidt(text: str) -> str:
    body = (
        "# 物理改动（唯一一处）：全部流体组分的扩散系数\n"
        "#   {type: constant, value: X} -> {type: Schmidt, Sc: 0.694, Tref: 736}\n"
        "#   并给每个流体组分补一条逐物种 Sutherland 动力黏度记录（OF\n"
        "#   sutherlandTransport 的 As/Ts），因为 ax 的 Schmidt 通道需要从该组分自己的\n"
        "#   黏度记录解 D = nu(Tref)/Sc（src/LBM/LBM_ax/_io.py:4102-4166）。\n"
        "# 本腿的动量黏度仍是 standalone sutherland（未改 flowProperties.viscosity），\n"
        "# 逐物种记录只服务于 Schmidt 换算。\n"
        "# Sc=0.694 = OF N2 块的 Pr（736 K）⇒ 单位 Lewis，Sc 换成别的值只改 D 标度；\n"
        "# OF 快照没有 Pr/D/Sc 真值（multiComponentMixture 自带输运表），所以这是\n"
        "# 仓库口径，不是 OF 真值。H2O 的基线 1.15e-4（Fuller-Schettler-Giddings）\n"
        "# 在同一 Sc 下变成 1.1447e-4（-0.5%）。"
    )
    text = _header(text, "scmschmidt", "组分扩散：常数 -> 固定 Schmidt + 逐物种 Sutherland 黏度", body)
    text = _identity(text, "scmschmidt")

    for specie, old_block in (
        (
            "N2",
            "    N2:\n"
            "      type: fluid\n"
            "      molemass: 28\n"
            "      diffusitivity:\n"
            "        type: constant\n"
            "        value: 1e-5\n",
        ),
        (
            "tar",
            "    tar:\n"
            "      type: fluid\n"
            "      molemass: 100\n"
            "      diffusitivity:\n"
            "        type: constant\n"
            "        value: 1e-5\n",
        ),
        (
            "syngas",
            "    syngas:\n"
            "      type: fluid\n"
            "      molemass: 100\n"
            "      diffusitivity:\n"
            "        type: constant\n"
            "        value: 1e-5\n",
        ),
        (
            "H2O",
            "      diffusitivity:\n"
            "        type: constant\n"
            "        value: 1.15e-4          # Fuller-Schettler-Giddings, H2O-N2 @688 K/1 atm.\n",
        ),
    ):
        if specie == "H2O":
            new_block = _schmidt_block("1.15e-4")
        else:
            new_block = _schmidt_block("1e-5")
        text = _replace_once(text, old_block, old_block.split("      diffusitivity:")[0] + new_block,
                             f"diffusivity block of {specie}")
    return text


LEGS = {
    "darcy6e10": leg_darcy6e10,
    "capNASA7": leg_capNASA7,
    "solidderived": leg_solidderived,
    "scmschmidt": leg_scmschmidt,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--check", action="store_true",
                    help="only verify that the generated legs still match the base (idempotence)")
    args = ap.parse_args()

    base_path = Path(args.base)
    outdir = Path(args.outdir)
    text = base_path.read_text(encoding="utf-8")

    if args.check:
        ok = True
        for tag, fn in LEGS.items():
            p = outdir / f"ax_T736_{tag}.yaml"
            if not p.exists():
                print(f"MISSING {p}")
                ok = False
                continue
            again = fn(text)
            same = again == p.read_text(encoding="utf-8")
            print(f"{'OK  ' if same else 'DIFF'} {p.relative_to(REPO)}")
            ok = ok and same
        return 0 if ok else 1

    outdir.mkdir(parents=True, exist_ok=True)
    for tag, fn in LEGS.items():
        out = fn(text)
        p = outdir / f"ax_T736_{tag}.yaml"
        p.write_text(out, encoding="utf-8", newline="\n")
        # YAML must still parse (the loader uses ruamel; PyYAML is only a syntax check)
        import yaml  # noqa: PLC0415  (local import keeps the module import-light)

        data = yaml.safe_load(out)
        assert isinstance(data, dict), tag
        print(f"wrote {p.relative_to(REPO)}  ({len(out.splitlines())} lines, LF)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
