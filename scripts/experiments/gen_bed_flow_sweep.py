#!/usr/bin/env python
"""Emit packed-bed particle-size flow configs (LBM2D + LBM3D).

Role:
    Generates ``configs/bed2d_flow_dp*.yaml`` / ``configs/bed3d_flow_dp*.yaml``:
    the stage-1 (flow-only) half of a biomass particle-size study.  The numbers
    (lattice period, centres, realised void fraction) are computed here so the
    2D and 3D members share one bed porosity by construction instead of by
    hand arithmetic.
Callers:
    none (developer tool; run by hand, output is committed).

Design decisions (mirrored in every generated header):
  * Minimal periodic unit cell = ONE particle per transverse periodic cell,
    in-line square array.  Geometry is CLIPPED at the domain box, so a
    staggered/hexagonal lattice (whose particles must straddle the periodic
    seam) cannot be represented without losing the wrapped part; a square
    array with the particle centred in the cell is the only faithful
    one-particle cell.
  * In 3D that makes simple cubic the tightest lattice available: its contact
    packing fraction is pi/6 = 0.5236.  Tighter beds need BCC/FCC
    (2 / 4 particles per cell) -- a separate, much larger case.
  * Periodic on the two transverse faces only; inlet (x-) and pressure outlet
    (x+) close the flow axis.
  * ``a/Dp`` is held EXACTLY constant across sizes (2D 7/5, 3D 12/11) so the
    solid fraction is identical for every diameter and a size change is a pure
    rescale of the same bed.
  * Stage 1 keeps the particles impermeable (``type: concrete`` -> hard
    bounce-back): no Darcy lane, no stability ceiling.  Stage 2 flips the same
    file to ``type: poro`` + ``porosity`` + ``porousModel: darcy`` and turns
    ``module.temperature`` / ``module.chemistry`` on.

Run:
    .venv/Scripts/python.exe scripts/experiments/gen_bed_flow_sweep.py
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

DX = 1.0e-3          # m   grid spacing (1 mm for every member of the sweep)
DT = 2.0e-3          # s   nu_lu = 0.03, u_lu = 0.02
NU = 1.5e-5          # m^2/s  air at ~300 K
U_IN = 0.01          # m/s   inlet velocity (x)
RHOS = 630.0         # kg/m^3  apparent wood density
PORE_EPS = 0.4       # intra-particle porosity (-)
DARCY = 1.0e7        # 1/m^2  particle drag coefficient (K = 1e-7 m^2)
N_LAYERS = 3         # particles along the flow axis (entrance/exit buffers of ~1 a)

# (Dp [mm], a [mm]): a/Dp = 7/5 exactly  ->  phi_2d = pi/(4*(7/5)^2) = 0.4009
CASES_2D = [(10.0, 14.0), (15.0, 21.0), (20.0, 28.0)]
# (Dp [mm], a [mm]): a/Dp = 12/11 exactly -> phi_3d = pi/6*(11/12)^3 = 0.4033
CASES_3D = [(16.5, 18.0), (22.0, 24.0), (27.5, 30.0)]

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class _Dumper(yaml.SafeDumper):
    """Block style everywhere except flat scalar lists (``center: [x, y, z]``)."""


def _repr_seq(dumper, data):
    flat = all(not isinstance(v, (dict, list, tuple)) for v in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flat)


_Dumper.add_representer(list, _repr_seq)


def _num(x: float) -> float:
    """Round to a printable value that still round-trips through the loader."""
    return float(f"{x:.9g}")


def _dp_tag(dp_mm: float) -> str:
    return f"dp{dp_mm:g}".replace(".", "p")


def _flow_block(u_in: float, face: str) -> dict:
    return {"flow": {"type": "inlet", "velocity": [u_in, 0.0, 0.0], "rho": 1.0}}


def _bc(three_d: bool, u_in: float) -> dict:
    bc = {
        "left": _flow_block(u_in, "left"),
        "right": {"flow": {"type": "outlet_pressure", "rho": 1.0}},
        "down": {"flow": {"type": "periodic"}},
        "up": {"flow": {"type": "periodic"}},
    }
    if three_d:
        bc["forward"] = {"flow": {"type": "periodic"}}
        bc["back"] = {"flow": {"type": "periodic"}}
    return bc


def _output(name: str, end_time: float) -> dict:
    return {
        "outputControl": {
            "log": {"interval": 1.0, "LOD": 1},
            "vtk": {
                "interval": end_time / 4.0,   # ~4 frames, PHYISCAL seconds
                "path": f"runs/{name}",
                "LOD": 1,
                "clear": False,
            },
            "snapshot": {"interval": 1.0e9, "path": f"runs/{name}_snapshot.yaml"},
        }
    }


def build_2d(dp_mm: float, a_mm: float) -> tuple[str, dict]:
    dp, a = dp_mm * 1e-3, a_mm * 1e-3
    lx = N_LAYERS * a + a          # one empty period in front of the bed
    ly = a                         # transverse period = one cell
    phi = math.pi * dp**2 / (4.0 * a**2)
    eps = 1.0 - phi
    gap_mm = a_mm - dp_mm
    re_d = U_IN * dp / NU
    end_time = 10.0
    steps = int(round(end_time / DT))
    name = f"bed2d_flow_{_dp_tag(dp_mm)}"

    header = f"""\
# =============================================================================
# {name}.yaml
#   2D 紧密堆积生物质床 · 粒径 Dp = {dp_mm:g} mm · 纯流场烟测 (stage 1)
#
# 用途: 「粒径对生物质床层热解行为」系列的 2D 成员之一。本文件只跑流场
#       (temperature / chemistry / radiation 全关)，用来先回答一个问题:
#       这套几何 + 周期边界在求解器里会不会崩、会不会被掩膜吃掉。
#
# 最小周期晶胞 (2D)
#   正方排列 (square array)，横向周期内 1 个圆盘 —— 2D 单粒子周期晶胞的最小取值。
#     周期 a        = {a_mm:g} mm = {a_mm:g} 格
#     粒径 Dp       = {dp_mm:g} mm = {dp_mm:g} 格
#     面内间隙 a-Dp = {gap_mm:g} mm = {gap_mm:g} 格  (周期缝落在间隙正中)
#     固体分数 phi  = pi*Dp^2/(4a^2) = {phi:.4f}  =>  床层空隙率 eps = {eps:.4f}
#   三个粒径共用同一 eps: a/Dp = 7/5 严格恒定，粒径变化是同一张床的纯尺度放大。
#   流向放 {N_LAYERS} 层 (间距 = a)，入口/出口各留约 1 个周期的空段。
#
# 边界
#   左  = 速度入口 u = {U_IN:g} m/s (x)
#   右  = 压力出口
#   下/上 = 周期  <- 除入口/出口外全部周期
#   注意: 几何在域边界被体素化裁切，所以颗粒必须整颗落在域内 —— 这就是选「颗粒
#         居中」正方排列而不是六角交错的原因 (交错颗粒必然跨过周期缝，被裁掉的那
#         半颗会让床层不再周期)。
#
# solid 设计 (2D / 3D 同构，便于跨维对比)
#   颗粒 = 多孔生物质: type: poro, porosity 0.4 (颗粒内孔), porousModel: darcy,
#   darcy = 1.0e7 [1/m^2] (K = 1e-7 m^2)。solid 场 = (1-porosity)*占用 = 0.6，所以
#   颗粒不是"全固"格 —— 流场仍可极少量渗入，与真实生物质一致。
#   稳定判据 (2D 显式 darcy): beta = eps*nu_lu*darcy*dx^2 = 0.4*0.03*10 = 0.12 ✓
#   (显式 lane 上限 beta < 2；本系列刻意停在 1e7 是为了六个粒径共用同一个 darcy，
#    粒径是唯一变量。要真实木材 K 请换 porousModel: darcy-high —— 隐式 lane
#    (2D: AB/AA/ET；3D: AB)，任意 darcy 无条件稳定，见下。)
#
#   几何占用用 volumeFraction: true (PLIC 解析切格，不是 0/1 体素)：裸体素在 Dp≈10 格
#   时球体积会少 7~15%，而且小颗粒少得更多 —— 那会把「粒径效应」和「离散误差」搅在一起。
#   PLIC 把每个颗粒的体积误差压到 <0.1%（构建日志会打 target/integrated 两个数）。
#
#   stage 2 (热解) 只需再加三处，solid 段不用动:
#     1) module.temperature / chemistry: true，并补 thermalProperties* /
#        chemicalProperties 两节 (模板: configs/park_2d_sphere_demo_683.yaml)
#     2) initialCondition.thermal / chemical (wood 只在颗粒 zone 里种)
#     3) boundaryCondition 每个面补 thermalFluid / thermalSolid / chemical
#   注意: 真实木材 K~1e-13 m^2 (darcy=1e13) 在 2D 显式 darcy 里 beta≈1e5 -> 400 步内
#   就 NaN（实测）。同一张网格上换成 porousModel: darcy-high 后 400 步全程有限
#   （rho 仅 +4.2%，是被入口 1 mm/s 顶住的暂态鼓包，不是收敛压降；3D 同样条件下
#   撑得更久就翻车，见 3D 文件头）。隐式 lane 只解决"稳定性"，不解决"约束"：
#   1e-13 的床要过 1 mm/s 需要 dp/dx≈9e5 Pa/m，弱可压 carrier 撑不住 —— 真实 K
#   的收敛腿要用体积力/压差驱动或 eos: incompressible。
#
# 网格 / 时间
#   DX = {DX * 1e3:g} mm, DT = {DT * 1e3:g} ms, nu = {NU:g} m^2/s
#     -> nu_lu = {NU * DT / DX**2:.3f} (tau = {3 * NU * DT / DX**2 + 0.5:.3f})，u_lu = {U_IN * DT / DX:.3f}
#   Re_Dp = u*Dp/nu = {re_d:.1f}
#   域 {lx * 1e3:.0f} x {ly * 1e3:.0f} mm = {round(lx / DX)} x {round(ly / DX)} 格
#   endTime = {end_time:g} s = {steps} 步 (烟测)；贯穿时间 Lx/u = {lx / U_IN:.1f} s，
#   要看稳态压降请把 endTime 拉到 ~2 倍贯穿时间。
# =============================================================================
"""
    cfg = {
        "basic": {
            "units": "si",
            "name": name,
            "author": "2D packed-bed particle-size sweep (flow stage)",
            "date": "2026-11",
            "dimension": 2,
            "axisym": False,
            "arch": "cpu",
            "type": "configuration",
            "collision": "bgk",
            "streaming": "ab",
            # 2D/3D 都有多孔固相时必须显式声明气体热容记账口径，否则按格式默认
            # (2D/3D OFF, ax ON)，跨维对比会凭空差上百 K。热解阶段需要 pore-volume。
            "fluidCapacityVolumetric": True,
        },
        "module": {
            "flow": True,
            "porous_media": True,   # concrete 走几何 wall mask，此开关仅占位
            "temperature": False,
            "chemistry": False,
            "radiation": False,
        },
        "spaceControl": {"geometry": [_num(lx), _num(ly)], "DX": DX},
        "timeControl": {"startTime": 0, "endTime": end_time, "DT": DT},
        "flowProperties": {
            "eos": "incompressible",
            "viscosity": {"type": "constant", "value": NU},
        },
        "geometry": {
            f"p{k + 1}": {
                "type": "cylinder",
                "center": [_num((k + 1) * a), _num(0.5 * a), 0.0],
                "radius": _num(0.5 * dp),
                "height": _num(2 * DX),
                "axis": [0, 0, 1],
                "volumeFraction": True,
            }
            for k in range(N_LAYERS)
        },
        "initialCondition": {
            "flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]},
            "solid": {
                "bed": {
                    "type": "poro",
                    "zone": [f"p{k + 1}" for k in range(N_LAYERS)],
                    "rho": RHOS,
                    "porosity": PORE_EPS,
                    "porousModel": "darcy",
                    "darcy": DARCY,
                    "exchangeSurface": 1000.0,
                    "exchangeCoef": 100.0,
                }
            },
        },
        "boundaryCondition": _bc(False, U_IN),
    }
    cfg.update(_output(name, end_time))
    return header, cfg


def build_3d(dp_mm: float, a_mm: float) -> tuple[str, dict]:
    dp, a = dp_mm * 1e-3, a_mm * 1e-3
    lx = N_LAYERS * a + a
    ly = lz = a
    phi = math.pi * dp**3 / (6.0 * a**3)
    eps = 1.0 - phi
    gap_mm = a_mm - dp_mm
    re_d = U_IN * dp / NU
    end_time = 5.0
    steps = int(round(end_time / DT))
    name = f"bed3d_flow_{_dp_tag(dp_mm)}"
    nx, ny = round(lx / DX), round(ly / DX)

    header = f"""\
# =============================================================================
# {name}.yaml
#   3D 紧密堆积生物质床 · 粒径 Dp = {dp_mm:g} mm · 纯流场烟测 (stage 1)
#
# 用途: 「粒径对生物质床层热解行为」系列的 3D 成员之一。只跑流场，先验证
#       几何/周期边界/掩膜在 3D 上不崩。
#
# 最小周期晶胞 (3D)
#   正方排列 (simple cubic)，横截面周期内 1 颗球 —— 3D 单粒子周期晶胞的最小取值。
#     周期 a x a    = {a_mm:g} x {a_mm:g} mm
#     粒径 Dp       = {dp_mm:g} mm
#     间隙 a-Dp     = {gap_mm:g} mm = {gap_mm:g} 格  (三个方向同宽)
#     固体分数 phi  = pi*Dp^3/(6a^3) = {phi:.4f}  =>  床层空隙率 eps = {eps:.4f}
#   a/Dp = 12/11 严格恒定 -> 三个粒径同一 eps，粒径变化是纯尺度放大。
#   流向放 {N_LAYERS} 层 (间距 = a)，入口/出口各留约 1 个周期的空段。
#
#   ⚠ 几何上限: simple cubic 的接触堆积分数只有 pi/6 = 0.5236，所以 3D 的
#     eps >= 0.476 是「1 粒子/晶胞」这个前提决定的，不是没贴紧。要 eps~0.36
#     (随机密堆) 必须 BCC/FCC (2/4 粒子每晶胞)，属于另一组算例。
#
# 边界
#   左  = 速度入口 u = {U_IN:g} m/s (x)
#   右  = 压力出口
#   下/上/前/后 = 周期  <- 除入口/出口外全部周期
#   几何在域边界被裁切 -> 球必须整颗落在域内，故用「球心居中」正方排列
#   (交错排列的球必然跨过周期缝而被裁掉)。
#
# solid 设计 (与 2D 同构)
#   球 = 多孔生物质: type: poro, porosity 0.4, porousModel: darcy, darcy = 1.0e7 [1/m^2]
#   为什么不用 type: concrete (全固): 3D 的 init_simulation 有硬门
#     "fully solid (solid>=1) but rhos=0" -> ValueError (README 8.74.7)，而 rhos 只在
#     temperature=true 时才播种；纯流场 + 全固球在 3D 里是跑不起来的组合。
#   porosity 0.4 让 solid 场 = 0.6 < 1，既避开该门，又是真实生物质该有的形态。
#   稳定: 3D 显式 darcy beta = 0.4*0.03*10 = 0.12 ✓ (要真实 K=1e-13 时把
#   porousModel 换成 darcy-high：2D(AB/AA/ET) 与 3D(AB) 是同一份算术，任意 darcy
#   无条件稳定。但 2026-11-26 实测：1e13 + 入口 1 cm/s 在 3D 里照样崩（rho → −84）——
#   崩的是「约束」不是「lane」：把入口关掉（u_in=0）同一条 1e13 腿 rho=1±1e-6、
#   |u|=2e-6，床层纹丝不动。物理上 1e-13 的床过 1 cm/s 要 dp/dx≈9e5 Pa/m，
#   弱可压 carrier 撑不住。真实 K 的收敛腿要用体积力/压差驱动。)
#
#   几何占用用 volumeFraction: true (PLIC 解析切格，不是 0/1 体素)：裸体素在 Dp≈10 格
#   时球体积会少 7~15%，而且小颗粒少得更多 —— 那会把「粒径效应」和「离散误差」搅在一起。
#   PLIC 把每个颗粒的体积误差压到 <0.1%（构建日志会打 target/integrated 两个数）。
#
#   stage 2 (热解) 只需再加三处，solid 段不用动:
#     1) module.temperature / chemistry: true + thermalProperties* / chemicalProperties
#     2) initialCondition.thermal / chemical (wood 只在颗粒 zone 里种)
#     3) 每个面补 thermalFluid / thermalSolid / chemical
#
# 网格 / 时间
#   DX = {DX * 1e3:g} mm, DT = {DT * 1e3:g} ms, nu = {NU:g} m^2/s
#     -> nu_lu = {NU * DT / DX**2:.3f} (tau = {3 * NU * DT / DX**2 + 0.5:.3f})，u_lu = {U_IN * DT / DX:.3f}
#   Re_Dp = u*Dp/nu = {re_d:.1f}
#   域 {lx * 1e3:.0f} x {ly * 1e3:.0f} x {lz * 1e3:.0f} mm = {nx} x {ny} x {ny} 格
#     = {nx * ny * ny} 格
#   endTime = {end_time:g} s = {steps} 步 (烟测)；贯穿时间 Lx/u = {lx / U_IN:.1f} s。
# =============================================================================
"""
    cfg = {
        "basic": {
            "units": "si",
            "name": name,
            "author": "3D packed-bed particle-size sweep (flow stage)",
            "date": "2026-11",
            "dimension": 3,
            "axisym": False,
            "arch": "cpu",
            "type": "configuration",
            "collision": "bgk",
            "streaming": "ab",
            # 2D/3D 都有多孔固相时必须显式声明气体热容记账口径，否则按格式默认
            # (2D/3D OFF, ax ON)，跨维对比会凭空差上百 K。热解阶段需要 pore-volume。
            "fluidCapacityVolumetric": True,
        },
        "module": {
            "flow": True,
            "porous_media": True,
            "temperature": False,
            "chemistry": False,
            "radiation": False,
        },
        "spaceControl": {"geometry": [_num(lx), _num(ly), _num(lz)], "DX": DX},
        "timeControl": {"startTime": 0, "endTime": end_time, "DT": DT},
        "flowProperties": {
            "eos": "incompressible",
            "viscosity": {"type": "constant", "value": NU},
        },
        "geometry": {
            f"p{k + 1}": {
                "type": "sphere",
                "center": [_num((k + 1) * a), _num(0.5 * a), _num(0.5 * a)],
                "radius": _num(0.5 * dp),
                "volumeFraction": True,
            }
            for k in range(N_LAYERS)
        },
        "initialCondition": {
            "flow": {"rho": 1.0, "velocity": [0.0, 0.0, 0.0]},
            "solid": {
                "bed": {
                    "type": "poro",
                    "zone": [f"p{k + 1}" for k in range(N_LAYERS)],
                    "rho": RHOS,
                    "porosity": PORE_EPS,
                    "porousModel": "darcy",
                    "darcy": DARCY,
                    "exchangeSurface": 1000.0,
                    "exchangeCoef": 100.0,
                }
            },
        },
        "boundaryCondition": _bc(True, U_IN),
    }
    cfg.update(_output(name, end_time))
    return header, cfg


def main() -> int:
    written = []
    for builder, cases in ((build_2d, CASES_2D), (build_3d, CASES_3D)):
        for dp_mm, a_mm in cases:
            header, cfg = builder(dp_mm, a_mm)
            path = CONFIG_DIR / f"{cfg['basic']['name']}.yaml"
            body = yaml.dump(cfg, Dumper=_Dumper, sort_keys=False,
                             default_flow_style=False, allow_unicode=True,
                             width=120)
            path.write_text(header + "\n" + body, encoding="utf-8")
            written.append(path)
    for path in written:
        print(f"wrote {path.relative_to(CONFIG_DIR.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
