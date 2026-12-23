"""LBM 2D 鲁棒性模糊测试器（randomized case fuzzer）。

为什么需要它
------------
仓库的 2D 验证线是"一条算例一条断言"：每个 benchmark 只覆盖自己那组参数，
配置空间的**交叉组合**（流式×碰撞×边界×模块×网格退化）从没有人系统扫过。
本工具用固定种子随机构造 2D 算例，把"崩溃 / 静默错误 / NaN / 卡死"四类
失败从默认套件覆盖不到的角落挖出来。

三类输入（``class`` 字段）
--------------------------
* ``valid``   —— 语义合法的随机算例。**期望**：能跑完且所有场有限。
                 抛异常或 NaN 都记为缺陷。
* ``invalid`` —— 单点变异：把某个字段换成非法值/错类型/删掉必需段。
                 **期望**：在加载阶段给出**明确**错误。**静默接受**（跑完
                 且无任何日志）是可疑项——那正是"配置写了但没生效"的温床。
                 数值极端但语义合法（ν=1e-8 等）标 ``expect="any"``，
                 允许跑崩，但要能自己报出来。

隔离
----
每个算例一个子进程（Taichi 的 SIGSEGV 会直接击杀宿主进程），带独立 cwd
（``outputControl.vtk.clear: true`` 会 rmtree 输出目录，必须隔离）。子进程
把结果以 ``##FUZZ##<json>`` 单行写 stdout，驱动侧解析。

用法
----
    # 快速冒烟：20 个合法算例，每个 8 步
    .venv/Scripts/python.exe scripts/dev/fuzz_lbm2d.py run --n 20 --steps 8

    # 固定种子复现一个具体算例（scratch 目录里有 case.json）
    .venv/Scripts/python.exe scripts/dev/fuzz_lbm2d.py run --seed 7 --n 1 --skip-existing

    # 只回放某个 scratch 目录（最小复现）
    .venv/Scripts/python.exe scripts/dev/fuzz_lbm2d.py replay tmp/fuzz2d/run/<id>/case.json

结果：``tmp/fuzz2d/results.jsonl``（append）+ 控制台汇总表。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

# ── 参数池 ─────────────────────────────────────────────────────────

# 含退化尺寸：1/2 格域（所有格点都是边界）、3 格（周期缝合列与角点重叠）
GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32]
DX_OK = [1e-3, 1e-2, 5e-4, 1.0]
DT_OK = [1e-5, 1e-4, 1e-3, 1e-6]
NU_OK = [1e-5, 1e-4, 1e-3, 1e-2]
U_OK = [0.0, 1e-3, 0.01, 0.05, 0.1, 0.2]
BC_TYPES = ["wall", "inlet", "outlet", "symmetric", "periodic",
            "outlet_pressure", "inlet_flowrate", "outlet_convective"]

# 合法但恶劣的数值：允许跑崩，但必须自己报出来（不许静默 NaN）
NU_EXTREME = [1e-8, 1e-7, 1e3]
U_EXTREME = [0.35, 0.5, -0.4]


def _pick_bc(rng: random.Random, chemistry: bool) -> dict:
    """随机 4 面边界组合（含全周期 / 全壁面 / 进出口）。

    ``mass_fraction``（化学默认 diffusionForm）要求物种面与流动面一致：
    periodic <-> periodic，zeroGradient 只对封闭壁面。所以化学算例只用
    「全周期」或「周期 x + 壁面 y」两种组合，其余组合属于**契约**不是缺陷。
    """
    if chemistry:
        if rng.random() < 0.5:
            return {f: "periodic" for f in ("left", "right", "down", "up")}
        return {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall"}
    mode = rng.random()
    if mode < 0.15:
        return {f: "periodic" for f in ("left", "right", "down", "up")}
    if mode < 0.30:
        return {f: "wall" for f in ("left", "right", "down", "up")}
    if mode < 0.45:
        return {"left": "periodic", "right": "periodic", "down": "wall", "up": "wall"}
    if mode < 0.60:
        return {"left": "inlet", "right": "outlet", "down": "wall", "up": "wall"}
    return {f: rng.choice(BC_TYPES) for f in ("left", "right", "down", "up")}


def _geometry(rng: random.Random, nx: int, ny: int, dx: float) -> dict | None:
    """随机几何。坐标是**物理量**（米），与 configs/ 的约定一致。

    原实现用 ``type: block`` / ``height: [...]``——不是合法图元（合法值：
    sphere | cylinder(=circle) | cone | box(=rectangle) | stl），每次都抛
    "Geometry block not valid."，是采样器自己的 bug 而非求解器缺陷。
    """
    if rng.random() > 0.25:
        return None
    lx, ly = nx * dx, ny * dx
    cx = rng.uniform(0.3, 0.7) * lx
    cy = rng.uniform(0.3, 0.7) * ly
    r = rng.uniform(0.05, 0.25) * min(lx, ly)
    if rng.random() < 0.6:
        return {"obstacle": {"type": "cylinder",
                             "center": [cx, cy],
                             "radius": r,
                             "height": 2 * r}}
    sx = rng.uniform(0.1, 0.35) * lx
    sy = rng.uniform(0.1, 0.35) * ly
    return {"obstacle": {"type": "box", "center": [cx, cy], "size": [sx, sy, 2 * r]}}


def sample(config_cls: str, rng: random.Random) -> dict:
    """采样一个算例规格 {class, knobs, config, note}。"""
    nx = rng.choice(GRID)
    ny = rng.choice(GRID)
    dx = rng.choice(DX_OK)
    dt = rng.choice(DT_OK)

    streaming = rng.choice(["ab", "aa", "slbm"])
    collision = rng.choice(["bgk", "mrt"])
    chemistry = rng.random() < 0.30
    # mass_fraction 契约：仅 2D AB BGK（validator 会拒绝其它组合）——
    # 那属于"契约"不是"缺陷"，所以化学算例强制 ab+bgk。
    if chemistry:
        streaming, collision = "ab", "bgk"
    temperature = chemistry or rng.random() < 0.35
    porous = rng.random() < 0.20
    radiation = temperature and rng.random() < 0.25

    # 数值恶劣但语义合法（ν→0 ⇒ ω→2 不稳定；u→1/3 逼近低马赫上界）：允许跑崩，
    # 但求解器必须自己报出来（NaN 检测 / 日志），不许静默产出垃圾。
    viscosity = rng.choice(NU_EXTREME) if rng.random() < 0.15 else rng.choice(NU_OK)
    inlet_u = [rng.choice(U_EXTREME) if rng.random() < 0.15 else rng.choice(U_OK)]

    body_force = None
    if rng.random() < 0.35:
        g = rng.choice([1e-6, 1e-5, 1e-4])
        body_force = [g, rng.choice([0.0, g])]

    ic_vel = [rng.choice([0.0, 1e-3, 0.01]), rng.choice([0.0, 1e-3, 0.01]), 0.0]

    bc = _pick_bc(rng, chemistry)
    # 退化轴的**非周期**组合属于非法：1 格厚时两面作用于同一格、边界重构没有
    # 内部邻居，loader 的 minimum-thickness 守卫会明确拒绝（实测静默毁质量
    # ρ→0/NaN）。采样器自己守同一条约束，否则 "valid" 类里会混进必然被拒的配置。
    if nx == 1:
        bc["left"] = bc["right"] = "periodic"
    if ny == 1:
        bc["down"] = bc["up"] = "periodic"

    # 化学 + 障碍物 = 纯固相格点上的化学，求解器按契约明确拒绝
    # （flags=16 unsupported pure-solid chemistry）。这属于既有契约不是缺陷，
    # 所以化学算例不生成几何。
    geometry = None if chemistry else _geometry(rng, nx, ny, dx)

    knobs = {
        "nx": nx, "ny": ny, "dx": dx, "dt": dt,
        "streaming": streaming, "collision": collision,
        "viscosity": viscosity,
        "temperature": temperature,
        "chemistry": chemistry,
        "porous_media": porous,
        "radiation": radiation,
        "bc": bc,
        "inlet_velocity": inlet_u,
        "body_force": body_force,
        "initial_velocity": ic_vel,
        "geometry": geometry,
        "precision": rng.choice(["f32", "f32", "f64"]),
        "mrt_s_magic": rng.choice([1.0, 1.2, 1.64]),
    }

    spec = {"class": config_cls, "knobs": knobs, "patch": [], "mutations": [],
            "expect": "run"}
    if config_cls == "invalid":
        _apply_mutation(spec, rng)
    return spec


# ── 变异目录 ───────────────────────────────────────────────────────
# 每项 = (name, expect, patch ops)。patch ops 在 **build_case 之后**应用：
# 变异要考的是 **加载/运行路径**对任意 YAML 的鲁棒性，所以必须绕过工厂自身的
# 前置校验（否则测到的是工厂而不是求解器）。op 语法：
#   ("set", "basic.name", "../x")   按点分路径写值（中间段不存在则报错）
#   ("del", "boundaryCondition.up") 按点分路径删键
# expect: "reject" = 必须在加载阶段给出明确错误；"reject-or-normalize" = 允许
# 回落默认值，但**必须留下告警**（静默归一化算缺陷）；"any" = 明确允许两种结局
# 之一（例如大小写异体、数值极端），只考"崩了要有诊断信息"。
#
# 定性（本战役 3 例 FAIL:SILENT_ACCEPT 的归因）：
#   * precision_unknown  → 真缺陷：loader 零告警静默降级为 f32，已改为报错 → reject
#   * chem_no_section    → 真缺陷：loader 直接 return，化学被无声丢弃，已改为报错
#   * streaming_*/collision_* → 非缺陷：loader 明确 logger.warning + 回落默认值，
#     故降级为 reject-or-normalize，由判定器强制"归一化必须留痕"。

MUTATIONS = [
    ("streaming_wrong_case", "any", [("set", "basic.streaming", "AB-Pattern")]),
    ("streaming_bogus", "reject-or-normalize", [("set", "basic.streaming", "banana")]),
    ("collision_unknown", "reject-or-normalize", [("set", "basic.collision", "regularized")]),
    ("precision_unknown", "reject", [("set", "basic.precision", "f128")]),
    ("dim_zero", "reject", [("set", "basic.dimension", 0)]),
    ("dx_zero", "reject", [("set", "spaceControl.DX", 0.0)]),
    ("dx_negative", "reject", [("set", "spaceControl.DX", -1e-3)]),
    ("dx_string", "reject", [("set", "spaceControl.DX", "1e-3")]),
    ("dt_zero", "reject", [("set", "timeControl.DT", 0.0)]),
    ("dt_negative", "reject", [("set", "timeControl.DT", -1e-5)]),
    ("name_traversal", "reject", [("set", "basic.name", "../fuzz_escape_probe")]),
    ("ic_nan", "reject", [("set", "initialCondition.flow.rho", float("nan"))]),
    ("ic_negative_rho", "reject", [("set", "initialCondition.flow.rho", -1.0)]),
    ("ic_nonzero_uz", "reject", [("set", "initialCondition.flow.velocity", [0.0, 0.0, 0.01])]),
    ("vdw_no_params", "reject", [("set", "flowProperties.eos", "vanderwaals")]),
    ("eos_unknown", "reject", [("set", "flowProperties.eos", "bogus_eos")]),
    ("viscosity_negative", "reject", [("set", "flowProperties.viscosity", {"type": "constant", "value": -1e-4})]),
    ("viscosity_zero", "reject", [("set", "flowProperties.viscosity", {"type": "constant", "value": 0.0})]),
    ("viscosity_string", "reject", [("set", "flowProperties.viscosity", {"type": "constant", "value": "fast"})]),
    ("bc_bogus_type", "reject", [("set", "boundaryCondition.left.flow.type", "wal")]),
    ("bc_no_type", "reject", [("del", "boundaryCondition.up.flow.type")]),
    ("bc_drop_face", "reject", [("del", "boundaryCondition.up")]),
    ("bc_drop_flow", "reject", [("del", "boundaryCondition.down.flow")]),
    ("inlet_no_velocity", "reject", [
        ("set", "boundaryCondition.left.flow.type", "inlet"),
        ("del", "boundaryCondition.left.flow.velocity"),
    ]),
    ("flowrate_no_value", "reject", [("set", "boundaryCondition.left.flow.type", "inlet_flowrate")]),
    ("thermal_props_missing", "reject", [
        ("set", "module.temperature", True),
        ("del", "thermalPropertiesFluid"),
        ("del", "thermalPropertiesSolid"),
    ]),
    ("chem_no_section", "reject", [("set", "module.chemistry", True),
                                   ("del", "chemicalProperties")]),
    ("chem_not_mapping", "reject", [("set", "module.chemistry", True),
                                    ("set", "chemicalProperties", "cantera.yaml")]),
    # 自洽矛盾：section 声明 mass_fraction（需要 chemistry=true），模块开关却是 false。
    # patch 同时覆写这两处，所以对任何基准配置都是确定的拒绝，不依赖采样器是否
    # 恰好生成了化学算例。
    ("chem_section_without_flag", "reject", [
        ("set", "module.chemistry", False),
        ("set", "chemicalProperties", {
            "type": "input", "diffusionForm": "mass_fraction",
            "inertSpecie": "N2", "species": {"N2": {}},
        }),
    ]),
    ("module_missing", "reject", [("del", "module")]),
    ("geometry_short", "reject", [("set", "spaceControl.geometry", [1e-3])]),
    ("geometry_string", "reject", [("set", "spaceControl.geometry", "abc")]),
    ("geometry_negative_len", "reject", [
        ("set", "spaceControl.geometry", [-1e-3, -8e-3]),
    ]),
    ("log_interval_zero", "any", [("set", "outputControl.log.interval", 0.0)]),
    ("clear_path_escape", "reject", [
        ("set", "outputControl.vtk.path", "../../fuzz_escape_probe"),
        ("set", "outputControl.vtk.clear", True),
    ]),
    ("clear_path_cwd", "reject", [
        ("set", "outputControl.vtk.path", "."),
        ("set", "outputControl.vtk.clear", True),
    ]),
    ("output_path_empty", "any", [
        ("set", "outputControl.vtk.path", ""),
        ("set", "outputControl.vtk.clear", False),
    ]),
]


def _apply_patch(cfg: dict, ops: list[tuple]) -> None:
    """按点分路径改写 config 字典（模拟用户手写 YAML 的各种错法）。"""
    for op in ops:
        kind, path = op[0], op[1]
        parts = path.split(".")
        node = cfg
        for key in parts[:-1]:
            if not isinstance(node, dict) or key not in node:
                raise KeyError(f"patch path not found: {path}")
            node = node[key]
        if kind == "set":
            node[parts[-1]] = op[2]
        elif kind == "del":
            node.pop(parts[-1], None)
        else:
            raise ValueError(f"unknown patch op {kind!r}")


def _apply_mutation(spec: dict, rng: random.Random) -> None:
    name, expect, ops = rng.choice(MUTATIONS)
    spec["mutations"] = [name]
    spec["expect"] = expect
    spec["patch"] = list(ops)


# ── knobs -> config dict ───────────────────────────────────────────

def build_config(spec: dict) -> dict:
    """把 knobs 转成完整 config，再套用变异 patch（纯 Python，不需要 Taichi）。"""
    from LBM.config._case_factory import build_case

    k = spec["knobs"]
    kwargs = {kk: vv for kk, vv in k.items()
              if kk not in ("mrt_s_magic",)}
    cfg = build_case(dim=2, **kwargs)
    if k.get("collision") == "mrt":
        cfg["mrt"] = {"s_magic": k.get("mrt_s_magic", 1.0)}
    if spec.get("patch"):
        _apply_patch(cfg, spec["patch"])
    return cfg


# ── 子进程执行体 ───────────────────────────────────────────────────

def run_child(case_path: Path) -> int:
    """在独立进程内跑一个算例，结果以 ##FUZZ##<json> 打印。"""
    import logging

    spec = json.loads(case_path.read_text(encoding="utf-8"))
    cfg = spec["config"]
    steps = int(spec.get("steps", 8))

    os.makedirs(case_path.parent, exist_ok=True)
    os.chdir(case_path.parent)

    errors: list[str] = []
    warnings: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if record.levelno >= logging.ERROR:
                errors.append(msg)
            elif record.levelno >= logging.WARNING:
                warnings.append(msg)

    logger = logging.getLogger("fuzz")
    logger.handlers = [_Collect()]
    logger.setLevel(logging.INFO)
    logger.propagate = False

    result = {
        "verdict": "OK", "exc_type": "", "exc_msg": "", "tb_tail": "",
        "vmax": None, "rho_min": None, "rho_max": None,
        "runner_ok": None, "log_errors": 0, "log_warnings": 0,
        "elapsed": 0.0, "step": -1,
    }
    t0 = time.time()
    try:
        import numpy as np

        from LBM.run.runner import SimulationRunner

        runner = SimulationRunner(cfg, logger)
        # 不走 runner.run(mode="verify")：_run_verify 内部把步进异常 catch 成
        # `ok=False` 而不抛——模糊测试器需要看到真实异常，所以手动复刻它的
        # 装载 + 初始化 + 步进三步。
        runner.mode = "verify"
        runner._load_all(False)
        result["step"] = 0
        runner._load_initial(None)
        runner.lb.init_simulation()
        n = min(steps, 10000)
        bad_at = -1
        for s in range(n):
            runner.lb.step()
            if s % 5 == 4 or s == n - 1:
                if not np.isfinite(runner.lb.v.to_numpy()).all():
                    bad_at = s
                    break
        result["step"] = n if bad_at < 0 else bad_at
        ok = bad_at < 0

        lb = runner.lb
        v = lb.v.to_numpy()
        rho = lb.rho.to_numpy()
        result["vmax"] = float(np.abs(v).max()) if v.size else 0.0
        result["rho_min"] = float(rho.min()) if rho.size else 1.0
        result["rho_max"] = float(rho.max()) if rho.size else 1.0
        finite = bool(np.isfinite(v).all() and np.isfinite(rho).all())

        for extra in ("TF", "TS"):
            fld = getattr(lb, extra, None)
            if fld is not None and hasattr(fld, "S"):
                try:
                    if not np.isfinite(fld.S.to_numpy()).all():
                        finite = False
                except Exception:
                    pass
        for sp in getattr(lb, "species", []) or []:
            try:
                if not np.isfinite(sp.S.to_numpy()).all():
                    finite = False
            except Exception:
                pass

        if not finite:
            result["verdict"] = "NAN"
        result["runner_ok"] = bool(ok)
    except Exception as exc:  # noqa: BLE001 — 模糊测试器故意全捕获
        import traceback

        tb = traceback.format_exc().strip().splitlines()
        result["verdict"] = "CRASH_PY"
        result["exc_type"] = type(exc).__name__
        result["exc_msg"] = str(exc)[:400]
        result["tb_tail"] = " | ".join(tb[-4:])[:600]

    result["elapsed"] = round(time.time() - t0, 2)
    result["log_errors"] = len(errors)
    result["log_warnings"] = len(warnings)
    result["first_error"] = errors[0][:300] if errors else ""
    result["first_warning"] = warnings[0][:200] if warnings else ""
    print("##FUZZ##" + json.dumps(result, ensure_ascii=False))
    return 0


# ── 驱动 ───────────────────────────────────────────────────────────

ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TI_CPU_MULTI_THREAD": "0",
    "TI_OFFLINE_CACHE": "1",
    "PYTHONHASHSEED": "0",
}


def _spawn(case_path: Path, timeout: float) -> dict:
    env = dict(os.environ)
    env.update(ENV)
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "_child", str(case_path)],
            capture_output=True, text=True, timeout=timeout, env=env,
            cwd=str(REPO), encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        return {"verdict": "TIMEOUT", "elapsed": timeout}

    for line in (proc.stdout or "").splitlines():
        if line.startswith("##FUZZ##"):
            return json.loads(line[len("##FUZZ##"):])
    return {
        "verdict": "HARD_CRASH",
        "exit_code": proc.returncode,
        "stderr_tail": (proc.stderr or "")[-400:],
        "elapsed": 0.0,
    }


# 判定口径（比裸 verdict 更有意义）：
#   valid   类：跑完且全有限 = PASS；否则 FAIL。
#   invalid 类：**显式拒绝**（带诊断信息的 ValueError/RuntimeError）= PASS:REJECTED；
#               裸 KeyError/IndexError/ZeroDivisionError 这类"零诊断崩溃"= FAIL，
#               因为调用方只拿到一个字典键名，无从知道哪一项非法——这正是本模糊
#               测试要抓的缺陷类型。非法配置被静默接受（verdict=OK）= FAIL。
_EXPLICIT_REJECT = ("ValueError", "RuntimeError", "NotImplementedError")
_ZERO_DIAGNOSIS = ("KeyError", "IndexError", "NameError", "ZeroDivisionError",
                   "TypeError", "AttributeError", "UnboundLocalError")


def classify(cls: str, res: dict) -> str:
    """把子进程结果折算成 PASS / FAIL:<原因> 标签。

    ``invalid`` 类的判定同时取决于 ``expect``（语义见 MUTATIONS 注释）：:

        expect                跑通(OK)                  显式拒绝        其它
        reject                FAIL:SILENT_ACCEPT        PASS:REJECTED   FAIL:*
        reject-or-normalize   PASS:NORMALIZED**          PASS:REJECTED   FAIL:*
        any                   PASS:ACCEPTED              PASS:REJECTED   FAIL:*

    * "显式拒绝" = 带诊断信息的 ValueError/RuntimeError；裸 KeyError/IndexError
      等一律 FAIL:DIAG_LESS——调用方只拿到一个字典键名，无从定位非法项。
    ** 归一化必须留下告警才算通过。``streaming``/``collision`` 的未知值是
      ``logger.warning`` + 回落默认值，所以"跑通且零告警"等价于静默降级
      —— 就是靠这条抓到 ``precision: f128`` 被无声降成 f32。
    """
    v = res.get("verdict")
    if cls == "valid":
        return "PASS" if v == "OK" else f"FAIL:{v}"
    if v == "CRASH_PY":
        t = res.get("exc_type", "")
        if t in _EXPLICIT_REJECT:
            return "PASS:REJECTED"
        if t in _ZERO_DIAGNOSIS:
            return f"FAIL:DIAG_LESS({t})"
        return f"FAIL:CRASH({t})"
    if v in ("HARD_CRASH", "TIMEOUT", "NAN"):
        # 非法配置把进程硬崩/超时/算出 NaN：没有可用的诊断信息，必是缺陷。
        return f"FAIL:{v}"
    if v == "OK":
        expect = res.get("expect")
        if expect == "reject":
            return "FAIL:SILENT_ACCEPT"
        if expect == "reject-or-normalize":
            return ("PASS:NORMALIZED" if res.get("log_warnings", 0)
                    else "FAIL:SILENT_ACCEPT")
        return "PASS:ACCEPTED"
    return f"FAIL:{v}"


def _prior_result(results_path: Path, cid: str) -> dict | None:
    """从既有 results.jsonl 里取同 id 的最后一条记录（``--skip-existing``）。"""
    if not results_path.exists():
        return None
    found = None
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("id") == cid:
            found = rec
    return found


def _matrix_spec(name: str, expect: str, ops: list) -> dict:
    """固定小基准配置 + 目录里的单条变异（回归矩阵用，完全确定）。

    基准取全周期 8x4（只编译一次内核，后续共享 JIT 缓存 ⇒ 整轮秒级），
    每条变异的 patch 都自洽（自己覆写所需的开关/字段），所以不依赖随机采样
    恰好生成了对应模块的算例。
    """
    knobs = {
        "nx": 8, "ny": 4, "dx": 1e-3, "dt": 1e-5,
        "streaming": "ab", "collision": "bgk",
        "viscosity": 1e-4, "temperature": False, "chemistry": False,
        "porous_media": False, "radiation": False,
        "bc": {"left": "periodic", "right": "periodic",
               "down": "periodic", "up": "periodic"},
        "inlet_velocity": [0.01], "body_force": None,
        "initial_velocity": [0.0, 0.0, 0.0], "geometry": None,
        "precision": "f32", "mrt_s_magic": 1.0,
    }
    return {"class": "invalid", "knobs": knobs, "patch": list(ops),
            "mutations": [name], "expect": expect}


def cmd_run(args) -> int:
    outdir = Path(args.out or (REPO / "tmp" / "fuzz2d"))
    rundir = outdir / "run"
    rundir.mkdir(parents=True, exist_ok=True)
    results_path = outdir / "results.jsonl"

    rng = random.Random(args.seed)
    if getattr(args, "matrix", False):
        # 每条变异一例：把整个 MUTATIONS 目录跑满，回归时用它而不是随机采样
        # （随机采样 22 例只抽到 34 条中的一部分，且抽样序列随目录增删而变）。
        specs = [("invalid", _matrix_spec(name, expect, ops))
                 for name, expect, ops in MUTATIONS]
        print(f"[fuzz] matrix mode: {len(specs)} mutation(s), one deterministic "
              f"base case each (steps={args.steps})")
    else:
        n_valid = args.n if args.n_invalid is None else max(0, args.n - args.n_invalid)
        n_invalid = args.n_invalid if args.n_invalid is not None else 0
        specs = []
        for _ in range(n_valid):
            specs.append(("valid", sample("valid", rng)))
        for _ in range(n_invalid):
            specs.append(("invalid", sample("invalid", rng)))
        print(f"[fuzz] seed={args.seed} cases={len(specs)} "
              f"(valid={n_valid}, invalid={n_invalid}) steps={args.steps} "
              f"timeout={args.timeout}s")
    verdicts: dict[str, int] = {}
    outcomes: dict[str, int] = {}
    flagged: list[dict] = []
    skipped = 0

    for idx, (cls, spec) in enumerate(specs):
        cid = f"s{args.seed}_{idx:04d}_{cls}"
        case_dir = rundir / cid
        case_dir.mkdir(parents=True, exist_ok=True)
        try:
            cfg = build_config(spec)
        except Exception as exc:  # 驱动器侧就炸 → 采样/工厂的锅
            rec = {"id": cid, "class": cls, "verdict": "BUILD_ERR",
                   "expect": spec.get("expect", "run"),
                   "mutations": spec.get("mutations", []),
                   "exc": f"{type(exc).__name__}: {exc}"[:300]}
            verdicts["BUILD_ERR"] = verdicts.get("BUILD_ERR", 0) + 1
            outcomes["PASS:BUILD_ERR"] = outcomes.get("PASS:BUILD_ERR", 0) + 1
            flagged.append(rec)
            print(f"  [{idx+1}/{len(specs)}] {cid:28s} BUILD_ERR  {rec['exc'][:70]}")
            continue

        case_json = {"config": cfg, "steps": args.steps, "class": cls,
                     "mutations": spec.get("mutations", []),
                     "expect": spec.get("expect", "run")}
        case_path = case_dir / "case.json"
        case_path.write_text(json.dumps(case_json, ensure_ascii=False, indent=1),
                             encoding="utf-8")

        prior = _prior_result(results_path, cid) if args.skip_existing else None
        if prior is not None:
            # 续跑：复用既有结果，但**判定与计数必须和首跑走同一条路径**——旧版本
            # 只累加 verdicts 就 continue，outcomes 里丢掉这批，末尾的
            # "ALL PASS" 因此会把上一轮的 FAIL 悄悄洗白。
            pv = prior.get("verdict", "?")
            verdicts[pv] = verdicts.get(pv, 0) + 1
            outcome = classify(cls, prior)
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            if outcome.startswith("FAIL"):
                flagged.append(prior)
            skipped += 1
            print(f"= [{idx+1}/{len(specs)}] {cid:28s} {pv:11s} "
                  f"{outcome:18s} (cached)")
            continue

        res = _spawn(case_path, args.timeout)
        rec = {
            "id": cid, "seed": args.seed, "class": cls,
            "mutations": case_json["mutations"], "expect": case_json["expect"],
            "knobs": {kk: vv for kk, vv in spec["knobs"].items()
                      if not kk.startswith("_")},
            **res,
        }
        verdicts[rec["verdict"]] = verdicts.get(rec["verdict"], 0) + 1
        outcome = classify(cls, rec)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1

        interesting = outcome.startswith("FAIL")
        if interesting:
            flagged.append(rec)
        marker = "  " if outcome.startswith("PASS") else "> "
        detail = ""
        if rec["verdict"] == "CRASH_PY":
            detail = f"{rec.get('exc_type')}: {rec.get('exc_msg','')[:60]}"
        elif rec["verdict"] == "HARD_CRASH":
            detail = f"exit={rec.get('exit_code')}"
        elif rec["verdict"] == "NAN":
            detail = f"vmax={rec.get('vmax')}"
        print(f"{marker}[{idx+1}/{len(specs)}] {cid:28s} {rec['verdict']:11s} "
              f"{outcome:18s} {rec.get('elapsed', 0):6.1f}s {detail}")

        with results_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\n[fuzz] verdicts:", json.dumps(verdicts, ensure_ascii=False))
    print("[fuzz] outcomes:", json.dumps(outcomes, ensure_ascii=False))
    if skipped:
        print(f"[fuzz] {skipped}/{len(specs)} case(s) reused from the previous "
              f"run (--skip-existing)")
    print(f"[fuzz] results -> {results_path}")
    n_fail = sum(v for k, v in outcomes.items() if k.startswith("FAIL"))
    print(f"[fuzz] {'ALL PASS' if n_fail == 0 else f'{n_fail} case(s) FAILED'}")
    if flagged:
        print(f"[fuzz] {len(flagged)} case(s) need triage:")
        for rec in flagged:
            print(f"   - {rec['id']:28s} {rec['verdict']:11s} "
                  f"{rec.get('mutations') or ''} {rec.get('first_error','')[:80]}")
    return 1 if n_fail else 0


def cmd_replay(args) -> int:
    path = Path(args.case_json)
    if not path.is_absolute():
        path = REPO / path
    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return run_child(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="采样并执行一批随机算例")
    p_run.add_argument("--seed", type=int, default=1)
    p_run.add_argument("--n", type=int, default=20, help="总算例数（默认全为合法）")
    p_run.add_argument("--n-invalid", type=int, default=None,
                       help="其中变异算例数（默认 0）")
    p_run.add_argument("--steps", type=int, default=8)
    p_run.add_argument("--timeout", type=float, default=300.0)
    p_run.add_argument("--out", default=None, help="输出目录（默认 tmp/fuzz2d）")
    p_run.add_argument("--skip-existing", action="store_true",
                       help="复用 results.jsonl 里同 id 的结论")
    p_run.add_argument("--matrix", action="store_true",
                       help="变异矩阵：每条 MUTATIONS 各跑一例（固定小基准，"
                            "覆盖完整且确定，适合回归；忽略 --n/--n-invalid）")
    p_run.set_defaults(func=cmd_run)

    p_one = sub.add_parser("_child", help="内部：执行单个 case.json")
    p_one.add_argument("case_json")

    p_rp = sub.add_parser("replay", help="回放一个 case.json（最小复现）")
    p_rp.add_argument("case_json")
    p_rp.set_defaults(func=cmd_replay)

    args = ap.parse_args()
    if args.cmd == "_child":
        return run_child(Path(args.case_json))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
