"""Park ax 对标腿的「口径溯源」普查：它跑的是哪个求解器、哪些数是量出来的。

两个问题来自用户（）：
  Q1 最新的 park ax 仿真用的是**当前**求解器吗？
  Q2 当时对上基准，有没有靠**钳位或魔法数**？

本工具只做静态可判的部分（解析 YAML，不建求解器），输出全是 ASCII（本机控制台 GBK）：

  * 求解器口径：`streaming` / `collision` + 是否还带着**已退役/已删除的键**
    （`flowFormat`、`scalarStreamMode`、`pyroMassSourceCap`、`pyroMassSourceTCalib`、`coolEnhance`、
    `cylCorrection` 等 —— 这些在当前树上加载即 raise，所以「配置存在」!=「能跑」）。
  * 内部自洽：声明了 `thermalDiff: constant` 又同时声明 k 与 cp 时，核里跑的是前者，
    后者只是文档（`jet_bed_ax_leg2` 那条 4.65x 的教训）。比值 |declared / (k/(rho*cp))|
    超过 `SELF_CONSISTENCY_TOL` 就点出来。密度 rho 的取法（**每一行都打印出处**，
    因为错基准的比值和对基准的比值是两句不同的话）：
      - 气相 `thermalPropertiesFluid`：有 `flowProperties.gasState` ⇒
        `rho_phys = referencePressure / (R * T_anchor)`，R 取
        `gasState.specificGasConstant` 或由 `chemicalProperties.inertSpecie` 的
        `molemass` 推 `R_u/M`（与 loader `_load_gas_state` 同式）；
        `T_anchor` 依次取 `initialCondition.thermal.T` / `.TF` /
        `radiationProperties.Tambient` / `flowProperties.thermalPressure.TRef`。
        没有 gasState ⇒ 退回 `initialCondition.flow.rho`（格子归一化，核内 DERIVED
        分支默认除的就是它；`fluidDiffusivityDensityBasis: physical` 才换物理密度）。
        两者都没有 ⇒ 打印 `check skipped: no density basis` 并计入汇总。
        （原实现读的是 `gasState.density` —— 仓库词汇里**没有这个键**，所以那条检查
        对任何配置都静默 `continue`，一行都不出。 修。）
      - 固相 `thermalPropertiesSolid`：`initialCondition.solid.<zone>.rho/(1-eps)`
        = 骨骼(matrix)密度，与 ax 核 `_solid_diffusivity` 里 `rhos/solid` 的除数一致；
        表观密度只在标签里给出。多区不同密度 ⇒ 不猜，打印 skipped 理由。
    不能判定的情形（`thermalDiff: derived` / `conductivity: polynomial` / `mixture`
    之类没有标量 k、cp 的）**逐条给理由**，不再静默跳过。
    本工具不建求解器：它判的是配置自洽性，判不了核内逐步实际使用的 rho(T)、
    k(T) 多项式、porosityEvolution 之后的 rhos，也判不了 MIXTURE/solidK 逐相加权——
    那些要跑起来量。
  * 密度口径：`solid.rho` 按约定是**每格体积密度**（体积源除的是 cp*rhos），
    所以骨骼密度 = rho/(1-eps)。骨骼密度落到 >SKELETON_MAX 就是 2200-那种
    「把骨骼值当体积值填」的错（jet_bed 石英棉那条）。
  * 钳位工作点：`D_lu = value*dt/dx^2` 换成 ω 再与两个时代的上限比 ——
    `OMEGA_CAP_PRE = 1.95`（`5ccf164e` 之前）与 `OMEGA_CAP_NOW = 1/TAU_MIN ≈ 1.9996`。
    标签分格式（否则是狼来了）：ax **温度**通道从不吃 ω 上限（归档树 `a4f2e018` 的
    `_flow.py:1669` 就给 TF/TS 传 `uncapped`， 又删掉 ax 物种那 4 处
    `ti.min`），所以 ax 的 TF/TS 行只报 ω 并对照**实测精度界** 1.99703；只有 2D/3D
    的 constant 标量才可能真被地板抬高，那条才打 `!!` 并给出被抬的倍数。
    物种逐个取最大 ω，同时报「距 1.95 / 距 1.9996 是否越界」。
  * 归档钉位：`pyroMassSource` / `pyroMassSourceEnthalpy` / `dragSeedCompensation` /
    `wallMassProjection` / `darcyExactIntegrator` 的显式值（= 这条腿的归档数是在哪套
    物理上产的）。

用法：
    python scripts/experiments/park_ax_leg_provenance_audit.py
    python scripts/experiments/park_ax_leg_provenance_audit.py \
        --glob 'park_macro_ax*.yaml' --glob 'configs/studies/*.yaml'
`--glob` 给了就**替换**缺省语料（不是追加），模式同时按文件名与 `configs/` 相对路径
匹配；一份都没匹配上时打印 `NO TEETH`（空语料的“干净”不是证据）。
退出码恒 0（这是台账，不是门）。
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import subprocess
import sys
from pathlib import Path

try:  # the solver's own YAML reader is ruamel (`LBM/config/_config_codec.py`)
    from ruamel.yaml import YAML as _RuamelYAML
except ImportError:  # pragma: no cover - fallback keeps the tool runnable
    _RuamelYAML = None
import yaml

ROOT = Path(__file__).resolve().parents[2]


def read_cfg(path: Path):
    """解析配置，**用求解器那一套标量类型**。

    pyyaml 在 YAML 1.1 下把 `1e-4`（无小数点、无符号指数）读成**字符串**，而
    ruamel（= `load_config` 走的那条路）读成 `0.0001`。本普查比的是"声明的数"，
    按 pyyaml 读会把一堆腿误报成「没声明 alpha 值」——正是「读了东西却报没读到」
    的反面。ruamel 不可用时退回 pyyaml 并在行首标注解析器，绝不静默换口径。
    """
    text = path.read_text(encoding="utf-8")
    if _RuamelYAML is not None:
        return _RuamelYAML(typ="safe").load(io.StringIO(text)), "ruamel"
    return yaml.safe_load(text), "pyyaml"


# 加载即 raise 的退役键（当前树 app/_config_loader 的改名拒绝）
RETIRED_KEYS = {
    "flowFormat": ("basic", "flowFormat", None),
    "scalarStreamMode": ("basic", "scalarStreamMode", None),
    "pyroMassSourceCap": ("basic", "pyroMassSourceCap", None),
    "pyroMassSourceTCalib": ("basic", "pyroMassSourceTCalib", None),
    "coolEnhance": ("radiationProperties", "coolEnhance", None),
    "cylCorrection": ("radiationProperties", "cylCorrection", None),
}
# 内部自洽：declared alpha vs k/(rho*cp)
SELF_CONSISTENCY_TOL = 2.0
# 骨骼密度上限（木/炭/石英的骨架都在 700..2600 kg/m3）
SKELETON_MAX = 4000.0
# 标量地板的两个时代（`5ccf164e` 把 ω 上限从 1.95 改成 1/TAU_MIN≈1.9996）
D_FLOOR_CURRENT = 3.3333e-5
D_FLOOR_PRE = 4.2735e-3      # = (1/1.95 - 0.5)/3, the pre-5ccf164e floor
OMEGA_CAP_PRE = 1.95        # 上限的旧值（那个注释自称"与 MRT 一致"的数）
OMEGA_CAP_NOW = 1.9996      # = 1/TAU_MIN，稳定性界的推导值，只兜底
# D2Q5 的**实测精度界**（measure_scalar_omega_bound.py，门 0.06 轨迹最差 RMS）
OMEGA_ACCURACY_EDGE = 1.99703
# 通用气体常数 [J/(kmol K)]，与 src/LBM/util/constant.py::R 同一个数
# （loader `_load_gas_state` 用它推载体气体的比气体常数 R_u/M）。
R_UNIVERSAL = 8.314441
# Q2a 行的三种结局（汇总按子串数，不靠行首格式）
RATIO_TAG = "-> ratio"
SKIP_TAG = "check skipped"
NA_TAG = "check not applicable"



# 默认语料：park ax 家族 + ax688 诊断族 + 微尺度 + ax 泊肃叶（--glob 给了就替换它）
DEFAULT_GLOBS = ["park_macro_ax*.yaml", "ax688*.yaml", "_ax688*.yaml",
                 "park_micro_tga_ax*.yaml", "ax_poi*.yaml"]


def tracked(patterns: list[str]) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "configs"], capture_output=True,
                         text=True, check=True, cwd=str(ROOT),
                         encoding="utf-8", errors="replace").stdout.split()
    paths = []
    for rel in out:
        rel_posix = rel.replace("\\", "/")
        if not rel_posix.endswith(".yaml"):
            continue
        name = Path(rel_posix).name
        # 同时按文件名与仓库相对路径匹配：`--glob configs/park_macro_ax*.yaml`
        # （docstring 里那条用法）只按文件名匹配会**静默数到 0 份**。
        if any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat)
               for pat in patterns):
            p = ROOT / rel_posix
            if p.is_file():
                paths.append(p)
    return sorted(paths)



def get(cfg: dict, path: tuple, default=None):
    node = cfg
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def scalar_value(block):
    """`{type: constant, value: X}` 或裸数。返回 (type, value)。"""
    if isinstance(block, dict):
        return str(block.get("type")), block.get("value")
    return None, block


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def temperature_anchor(cfg):
    """(T, 出处) —— 配置自己锚定的气体温度 [K]；找不到返回 (None, 查过的键)。"""
    for path in (("initialCondition", "thermal", "T"),
                 ("initialCondition", "thermal", "TF"),
                 ("radiationProperties", "Tambient"),
                 ("flowProperties", "thermalPressure", "TRef")):
        v = get(cfg, path)
        if is_num(v) and v > 0:
            return float(v), ".".join(path[1:])
    return None, "initialCondition.thermal.T/TF, radiationProperties.Tambient, flowProperties.thermalPressure.TRef"


def fluid_density_basis(cfg):
    """气相检查该用的密度：返回 (rho, 标签) 或 (None, 跳过理由)。

    与 loader `_load_gas_state` + ax 核 `_fluid_diffusivity` 同式：
    `rho_phys = rho_lattice * P0/(R*T)`，默认（归档）核内除的是**格子** rho，
    只有 `fluidDiffusivityDensityBasis: physical` 才用物理密度——两种基准
    在标签里分开写，绝不静默混用。
    """
    gas = get(cfg, ("flowProperties", "gasState"))
    rho_lat = get(cfg, ("initialCondition", "flow", "rho"))
    basis_flag = get(cfg, ("flowProperties", "fluidDiffusivityDensityBasis"))
    if gas is not None:
        if not isinstance(gas, dict):
            return None, "flowProperties.gasState is not a mapping (no referencePressure to read)"
        p0 = gas.get("referencePressure")
        if not (is_num(p0) and p0 > 0):
            return None, "flowProperties.gasState has no positive referencePressure [Pa]"
        r_spec = gas.get("specificGasConstant")
        r_src = "gasState.specificGasConstant"
        if not (is_num(r_spec) and r_spec > 0):
            chem = cfg.get("chemicalProperties") or {}
            inert = chem.get("inertSpecie")
            molemass = get(chem, ("species", str(inert), "molemass"))
            if not (is_num(molemass) and molemass > 0):
                return None, (f"gasState.specificGasConstant absent and inert species "
                              f"{inert!r} has no molemass -> R = R_u/M cannot be derived")
            r_spec = R_UNIVERSAL / (float(molemass) * 1e-3)
            r_src = f"R_u/M from chemicalProperties.species.{inert}.molemass={molemass:g}"
        t_anchor, t_src = temperature_anchor(cfg)
        if t_anchor is None:
            return None, f"gasState present but no temperature anchor among: {t_src}"
        rho = float(p0) / (float(r_spec) * t_anchor)
        label = (f"gasState rho_phys=P0/(R*T)={rho:.4g} kg/m3 [P0={p0:g} Pa, R={r_spec:.4g} "
                 f"J/(kg K) from {r_src}, T_anchor={t_anchor:g} K from {t_src}]")
        if is_num(rho_lat):
            if str(basis_flag or "lattice") != "physical":
                label += (f"; NOTE kernel divides by lattice rho={rho_lat:g} unless "
                          f"flowProperties.fluidDiffusivityDensityBasis: physical")
            else:
                label += f"; kernel basis=physical (lattice rho={rho_lat:g})"
        return rho, label
    if is_num(rho_lat) and rho_lat > 0:
        return float(rho_lat), (f"initialCondition.flow.rho={rho_lat:g} "
                                f"(lattice normalisation; no flowProperties.gasState)")
    return None, None  # -> 调用方打 'check skipped: no density basis'


def solid_density_basis(cfg):
    """固相检查该用的密度：骨骼(matrix)密度 = zone rho/(1-eps)。

    与 ax 核 `_solid_diffusivity` 的除数 `rhos/solid`（= matrix density）一致：
    zone 的 `rho` 是每格**体积**密度（表观），`solid = rho/rho_matrix`。
    多区给出不同密度时不取其一，直接打跳过理由。
    """
    zones = (cfg.get("initialCondition") or {}).get("solid") or {}
    cands = {}
    for zname, spec in zones.items():
        if not isinstance(spec, dict):
            continue
        rho, eps = spec.get("rho"), spec.get("porosity")
        if not (is_num(rho) and rho > 0):
            continue
        if is_num(eps) and 0 <= eps < 1:
            val = float(rho) / (1.0 - float(eps))
            kind = (f"matrix rho/(1-eps) [{zname}: rho={rho:g}, eps={eps:g}]"
                    f" -- the kernel divisor (rhos/solid)")
        else:
            val = float(rho)
            kind = (f"zone rho as declared [{zname}: rho={rho:g}] -- NOTE no usable porosity "
                    f"key, so the matrix density rhos/solid the kernel divides by cannot be formed")
        cands[round(val, 9)] = kind
    if not cands:
        return None, "no initialCondition.solid zone declares a positive rho"
    if len(cands) > 1:
        return None, (f"{len(cands)} solid zones with different densities "
                      f"-> no single basis (refusing to pick one)")
    val, kind = next(iter(cands.items()))
    return val, f"solid {kind}"



def audit(path: Path) -> list[str]:
    cfg, parser = read_cfg(path)
    if not isinstance(cfg, dict):
        return ["  unparsable"]
    tc = cfg.get("timeControl") or {}
    sc = cfg.get("spaceControl") or {}
    dx, dt = sc.get("DX") or tc.get("DX"), tc.get("DT")
    notes: list[str] = []
    if parser != "ruamel":
        notes.append(f"  NOTE parsed with {parser}: YAML 1.1 scalars such as '1e-4' read as "
                     f"strings, so Q2a may report a missing value the solver does see")

    # --- Q1: 求解器口径 + 退役键 -------------------------------------------------
    basic = cfg.get("basic") or {}
    notes.append(f"  solver: streaming={basic.get('streaming', '(absent=>ab)')}"
                 f" collision={basic.get('collision', '(absent=>bgk)')}"
                 f" solver_type={basic.get('solver_type', '(absent=>lbm)')}")
    dead = []
    for label, (sect, key, values) in RETIRED_KEYS.items():
        v = get(cfg, (sect, key))
        if v is None:
            continue
        if values is None or str(v) in values:
            dead.append(f"{sect}.{key}={v}")
    if dead:
        notes.append("  RETIRED-KEY (current tree refuses to load): " + ", ".join(dead))

    # --- Q2a: declared alpha vs its own k/(rho*cp) -------------------------------
    # 判得了的只有「声明了常数 alpha，同时把 k 与 cp 也写成标量」这一种配置；
    # 其余分支一律打理由（derived / prandtl / polynomial / mixture / 无密度基准），
    # 不再像原实现那样静默 continue（它读 gasState.density —— 仓库无此键 ⇒ 恒 None）。
    for sect in ("thermalPropertiesFluid", "thermalPropertiesSolid"):
        if sect not in cfg:
            continue  # 纯流算例：这个量压根没声明，不算"跳过"
        ttype, alpha = scalar_value(get(cfg, (sect, "thermalDiff")))
        k_type, k_val = scalar_value(get(cfg, (sect, "conductivity")))
        cp_type, cp_val = scalar_value(get(cfg, (sect, "capacity")))

        if ttype == "derived":
            notes.append(f"   {sect}: {NA_TAG}: thermalDiff type=derived -- the kernel computes "
                         f"k/(cp*rho) itself"
                         + (f"; the declared value {alpha:g} is documentation only"
                            if is_num(alpha) else ""))
            continue
        if ttype not in (None, "constant"):
            notes.append(f"   {sect}: {NA_TAG}: thermalDiff type={ttype} -- alpha is not a "
                         f"declared constant")
            continue
        if not is_num(alpha):
            notes.append(f"   {sect}: {NA_TAG}: thermalDiff declares no constant alpha value")
            continue
        uncomputable = []
        if not is_num(k_val):
            uncomputable.append(f"{sect}.conductivity (type={k_type or 'absent'}, no scalar value)")
        if not is_num(cp_val):
            uncomputable.append(f"{sect}.capacity (type={cp_type or 'absent'}, no scalar value)")
        if uncomputable:
            notes.append(f"   {sect}: {NA_TAG}: k/(rho*cp) not computable -- "
                         + ", ".join(uncomputable))
            continue
        if sect == "thermalPropertiesFluid":
            rho, basis = fluid_density_basis(cfg)
        else:
            rho, basis = solid_density_basis(cfg)
        if rho is None:
            why = basis or ("neither flowProperties.gasState nor initialCondition.flow.rho "
                            "declares a density")
            notes.append(f"   {sect}: {SKIP_TAG}: no density basis -- {why}")
            continue
        implied = float(k_val) / (float(rho) * float(cp_val))
        ratio = float(alpha) / implied if implied else 0.0
        flag = "!! " if (ratio > SELF_CONSISTENCY_TOL or ratio < 1.0 / SELF_CONSISTENCY_TOL) else "   "
        notes.append(f"{flag}{sect}: declared alpha={alpha:.4g} vs k/(rho*cp)="
                     f"{implied:.4g} -> ratio {ratio:.2f}x  |  rho={rho:.6g} kg/m3, basis={basis}  |  "
                     f"[thermalDiff type={ttype or 'constant'}; under constant the kernel runs the "
                     f"declared alpha and k/cp are documentation only]")

    # --- Q2b: bulk-vs-skeleton density ------------------------------------------
    ic = cfg.get("initialCondition") or {}
    for zname, spec in (ic.get("solid") or {}).items():
        if not isinstance(spec, dict):
            continue
        rho, eps = spec.get("rho"), spec.get("porosity")
        if not all(isinstance(x, (int, float)) for x in (rho, eps)) or eps >= 1:
            continue
        skeleton = float(rho) / (1.0 - float(eps))
        flag = "!! " if skeleton > SKELETON_MAX else "   "
        notes.append(f"{flag}solid.{zname}: rho={rho:g} eps={eps:g} -> skeleton "
                     f"{skeleton:g} kg/m3 (convention: rho is the per-cell VOLUMETRIC density)")

    # --- Q2c: 钳位工作点（D_lu vs 标量地板 / 实测精度界）------------------------
    # The label must be format-aware, or it cries wolf: ax TEMPERATURE was never
    # omega-capped (the archive tree a4f2e018 already passed `uncapped` for TF/TS at
    # _flow.py:1669, and deleted the four ax species caps), so printing
    # "!! ... OLD-floor band" on an ax TS line asserts a clamp that never bit.
    # For ax TF/TS the meaningful number is instead the MEASURED accuracy edge.
    if dx and dt:
        axial = bool(get(cfg, ("basic", "axisym"), False))
        for sect in ("thermalPropertiesFluid", "thermalPropertiesSolid"):
            ttype, alpha = scalar_value(get(cfg, (sect, "thermalDiff")))
            if ttype != "constant" or alpha is None:
                continue
            d_lu = float(alpha) * float(dt) / float(dx) ** 2
            om = 1.0 / (3.0 * d_lu + 0.5)
            if axial:
                edge = "  (at/above the measured accuracy edge 1.99703)" \
                    if om >= OMEGA_ACCURACY_EDGE else ""
                notes.append(f"     {sect}: D_lu={d_lu:.4g} -> omega={om:.5f}; ax "
                             f"temperature is NOT omega-capped (no floor applies)"
                             f"{edge}")
            elif D_FLOOR_CURRENT <= d_lu < D_FLOOR_PRE:
                notes.append(f"  !! {sect}: D_lu={d_lu:.4g} sits in the band re-tuned "
                             f"by 5ccf164e (floor {D_FLOOR_PRE} -> {D_FLOOR_CURRENT}); "
                             f"before that commit this field ran at omega "
                             f"{OMEGA_CAP_PRE}, i.e. an effective D_lu of "
                             f"{D_FLOOR_PRE} = {D_FLOOR_PRE / d_lu:.2f}x the declared "
                             f"value")
        # Species: the fields that DID carry an ax cap until, and still do
        # in 2D/3D -- their headroom against the cap is the clamp question that bites.
        sp_worst = None
        for sname, spec in (get(cfg, ("chemicalProperties", "species")) or {}).items():
            if not isinstance(spec, dict):
                continue
            stype, sval = scalar_value(spec.get("diffusitivity"))
            if stype != "constant" or sval is None:
                continue
            d_lu = float(sval) * float(dt) / float(dx) ** 2
            om = 1.0 / (3.0 * d_lu + 0.5)
            if sp_worst is None or om > sp_worst[1]:
                sp_worst = (sname, om, d_lu)
        if sp_worst is not None:
            notes.append(f"     species max omega = {sp_worst[1]:.5f} "
                         f"({sp_worst[0]}, D_lu={sp_worst[2]:.4g}): "
                         f"{'CLAMPED' if sp_worst[1] > OMEGA_CAP_PRE else 'clear'} of the "
                         f"pre-5ccf164e cap {OMEGA_CAP_PRE}; "
                         f"{'CLAMPED' if sp_worst[1] > OMEGA_CAP_NOW else 'clear'} of the "
                         f"current floor {OMEGA_CAP_NOW} (= 1/TAU_MIN)")

    # --- Q2d: 归档钉位 -----------------------------------------------------------
    pins = {k: basic[k] for k in ("pyroMassSource", "pyroMassSourceEnthalpy",
                                  "dragSeedCompensation", "wallMassProjection",
                                  "darcyExactIntegrator", "pyroVolumeProjection")
            if isinstance(basic, dict) and k in basic}
    if pins:
        notes.append("  archive pins: " + ", ".join(f"{k}={v}" for k, v in pins.items()))
    else:
        notes.append("  archive pins: (none declared -> constructor defaults, which have "
                     "flipped repeatedly this month)")
    rp = cfg.get("radiationProperties") or {}
    if rp:
        notes.append(f"  radiation: type={rp.get('type')} surfaceAreaMode="
                     f"{rp.get('surfaceAreaMode', '(absent=>auto)')} surfaceSV="
                     f"{rp.get('surfaceSV', '(absent=>exchangeSurface)')} absorptionCoeff="
                     f"{rp.get('absorptionCoeff', '(absent)')} Tambient={rp.get('Tambient')}")
    return notes


def count(lines: list[str], sect: str, tag: str) -> int:
    """Q2a 汇总尺子：某 section 里带某结局标签的行数。"""
    return sum(1 for l in lines if sect in l and tag in l)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", action="append", default=None,
                    help=f"pattern(s) for the file name or the configs/-relative path; "
                         f"g replaces the defaults {DEFAULT_GLOBS}")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    # argparse 的 append + default 会**追加到缺省**，那样 "--glob 收窄" 根本收不窄
    # （ 实测：h300 限定跑出 130 份 = 全语料）。给了就替换。
    patterns = args.glob if args.glob else DEFAULT_GLOBS
    paths = tracked(patterns)
    if args.limit:
        paths = paths[:args.limit]
    notes = {p: audit(p) for p in paths}
    parser = read_cfg(paths[0])[1] if paths else "(no files)"
    print(f"park/ax688 family tracked configs: {len(paths)}  |  YAML parser: {parser}"
          f"  |  globs: {patterns}")
    if not paths:
        print("NO TEETH: no tracked config matched the globs above -- this run reads "
              "nothing, so its 'clean' is not evidence. Check the pattern.")
        return 0
    retired = [p for p in paths if any("RETIRED-KEY" in n for n in notes[p])]
    print(f"configs the CURRENT tree refuses to load (retired keys): {len(retired)}")
    for p in retired[:12]:
        print(f"  {p.relative_to(ROOT).as_posix()}")

    print("\n--- Q2a self-consistency: did the check actually read anything? ---")
    for sect in ("thermalPropertiesFluid", "thermalPropertiesSolid"):
        fired = sum(1 for p in paths if count(notes[p], sect, RATIO_TAG))
        na = sum(1 for p in paths if count(notes[p], sect, NA_TAG))
        skipped = sum(1 for p in paths if count(notes[p], sect, SKIP_TAG))
        flagged = sum(1 for p in paths
                      if any(l.startswith("!! ") and sect in l for l in notes[p]))
        print(f"  {sect}: evaluated {fired}/{len(paths)} configs "
              f"(flagged outside [1/{SELF_CONSISTENCY_TOL:g}, {SELF_CONSISTENCY_TOL:g}]: {flagged}), "
              f"not applicable {na}, CHECK SKIPPED (no density basis): {skipped}")

    print("\n--- detail for the newest legs (last 6 by mtime) ---")
    for p in sorted(paths, key=lambda q: q.stat().st_mtime)[-6:]:
        print(p.relative_to(ROOT).as_posix())
        for line in notes[p]:
            print(line)
    print("\n--- full corpus summary ---")
    hard = 0
    for p in paths:
        bad = [l for l in notes[p] if l.lstrip().startswith("!! ")]
        if bad:
            hard += 1
            print(p.relative_to(ROOT).as_posix())
            for b in bad:
                print(b)
    print(f"configs with at least one internal-consistency flag: {hard}/{len(paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
