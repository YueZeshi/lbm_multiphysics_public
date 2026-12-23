"""LBM 性能剖析仪（ax / 2D / 3D 三格式）：MLUPS 吞吐 / 逐函数(host)耗时 /
逐 kernel(self)耗时 / 主机-设备数据交换 / 内存驻留 —— 三个 mode 分开跑，
避免仪器互相污染。

格式支持（）
--------------------
本仪器原为 ax 而写，但 `:145` 一直
把它当作 **2D/3D 配置**的基线仪器在引用。 起它真的跑得动三种格式：
`solver_format()` 按求解器类分派 `grid_size`（ax 用 nr×nz，2D/3D 用
nx×ny×nz），`_PARENTS_BY_FORMAT` 给出各格式自己的嵌套编排入口表（叶子求和
的剔除集必须按格式选，否则要么重复计数、要么把 kernel 叶子误剔）。
ax 分支的读数口径**逐字未动**（`_PARENTS` 仍是原来的那一套），所以
`` 的归档数字仍可比。
新增字段：`format` / `nx` / `ny` / `nz`（ax 的 `nr`/`nz` 保留）。

为什么要三个 mode（本文件的设计约束，）
------------------------------------------------
ax 的生产网格极小（ax688 家族 41x69 ≈ 2.8e3 格），一步 ~1e-3 s量级，**是launch-bound
而不是带宽-bound**：AGENTS 记的基线是「纯 launch 0.85 ms/step ≈ 步时的 30 %」。要把这
三件事分开，只能分别测：

  * ``--mode raw``     —— 不挂任何钩子，纯 ``lb.step()`` 墙钟。唯一的可信 MLUPS 口径。
    Taichi kernel profiler 每 launch 有 ~0.1-0.3 us 的记账开销，在 launch-bound 的
    ax 上就是几个百分点的系统偏差，所以本 mode 显式把 ``kernel_profiler`` 关掉。
  * ``--mode staged``  —— 把 flow/scalar/slbm 子求解器上**每一个 @ti.kernel 属性**
    与若干宿主编排方法包一层 ``perf_counter_ns`` 计数器。读数含 launch + Python
    开销（CPU 后端上 kernel 本来就是同步执行，故 ≈ kernel 真实耗时 + 包一层 Python
    调度的几微秒）。同时统计 ``ti.sync`` 次数/耗时、``Field.to_numpy/from_numpy``
    的次数/字节/耗时（GPU 后端上这就是 PCIe 往返），并遍历求解器对象图统计全部场
    的字节数 + 进程 RSS。
  * ``--mode kernels`` —— 打开 ``kernel_profiler=True``，用 Taichi 运行时自己的
    per-kernel self time。与 raw 的步时之差 = Python/launch 开销（launch-bound 判据）。

三个 mode 各自独立进程（由调用方负责），脚本自己不串起来跑。

用法（仓库根目录）
    $env:PYTHONPATH='src'
    .venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py `
        --config configs/ax688_diag_surf_ofgas.yaml --mode raw --steps 200
    ... --mode staged --out _tmp/perf/ax688_staged.json
    ... --mode kernels

退出码：0 正常；非 0 = 配置/求解器侧真错（不会把异常吞成空读数）。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import taichi as ti

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------
# 1. 参考带宽：numpy copy（≈ 单核 memcpy 带宽，作为「有效带宽 % 峰值」的尺子）
# --------------------------------------------------------------------------
def measure_copy_bandwidth_gbs(nbytes: int = 64 << 20, reps: int = 7,
                               threads: int = 1) -> float:
    """Best-of-N f32 copy bandwidth [GB/s] (read+write counted).

    ``threads`` > 1 splits the arrays into that many chunks copied by a thread
    pool (numpy releases the GIL on large copies), i.e. the STREAM-ish ceiling
    the solver's kernels can be compared against.
    """
    n = max(1, nbytes // 4)
    a = np.ones(n, dtype=np.float32)
    b = np.empty_like(a)
    if threads <= 1:
        best = 0.0
        for _ in range(reps):
            t0 = time.perf_counter()
            np.copyto(b, a)
            dt = time.perf_counter() - t0
            if dt > 0:
                best = max(best, 2.0 * a.nbytes / dt / 1e9)
        return best
    from concurrent.futures import ThreadPoolExecutor
    bounds = np.linspace(0, n, threads + 1).astype(int)
    chunks = [(bounds[i], bounds[i + 1]) for i in range(threads)]

    def one_copy(rng):
        lo, hi = rng
        np.copyto(b[lo:hi], a[lo:hi])

    best = 0.0
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for _ in range(reps):
            t0 = time.perf_counter()
            list(pool.map(one_copy, chunks))
            dt = time.perf_counter() - t0
            if dt > 0:
                best = max(best, 2.0 * a.nbytes / dt / 1e9)
    return best


# --------------------------------------------------------------------------
# 2. 计数器（全部模块级单例，reset() 在测量窗前调用）
# --------------------------------------------------------------------------
_STAGE_MS: dict[str, list[float]] = defaultdict(float)   # name -> total ms
_STAGE_N: dict[str, int] = defaultdict(int)              # name -> call count
_SYNC = {"n": 0, "s": 0.0}
_XFER = {"to_numpy": {"n": 0, "bytes": 0, "s": 0.0},
         "from_numpy": {"n": 0, "bytes": 0, "s": 0.0}}
_XFER_BY_LABEL: dict[str, dict] = defaultdict(
    lambda: {"to_numpy": 0, "from_numpy": 0, "bytes": 0})
_LABEL_STACK: list[str] = []
_MISC = {"n": 0, "s": 0.0}


def reset_counters() -> None:
    _STAGE_MS.clear()
    _STAGE_N.clear()
    _SYNC.update(n=0, s=0.0)
    for v in _XFER.values():
        v.update(n=0, bytes=0, s=0.0)
    _XFER_BY_LABEL.clear()
    _LABEL_STACK.clear()
    _MISC.update(n=0, s=0.0)


def install_hooks(lb) -> list[str]:
    """Patch ti.sync + every field class's to_numpy/from_numpy. Returns notes.

    The field classes must be discovered from the live object graph, not
    imported from one module: in taichi 1.7.4 ``ScalarField`` re-defines
    ``to_numpy`` (it shadows the base ``Field.to_numpy``), and vector/matrix
    fields are their own classes again — patching only the base class silently
    records zero transfers.
    """
    notes: list[str] = []
    orig_sync = ti.sync

    def sync_wrapped(*a, **k):
        t0 = time.perf_counter()
        r = orig_sync(*a, **k)
        _SYNC["n"] += 1
        _SYNC["s"] += time.perf_counter() - t0
        return r

    ti.sync = sync_wrapped
    notes.append("ti.sync wrapped")

    def wrap_field(kind):
        for cls in _field_classes(lb):
            orig = cls.__dict__[kind]

            def f_wrapped(self, *a, _orig=orig, **k):
                t0 = time.perf_counter()
                r = _orig(self, *a, **k)
                rec = _XFER[kind]
                rec["n"] += 1
                rec["s"] += time.perf_counter() - t0
                try:
                    nb = int(r.nbytes)
                except AttributeError:
                    nb = 0
                rec["bytes"] += nb
                if _LABEL_STACK:
                    lab = _XFER_BY_LABEL[_LABEL_STACK[-1]]
                    lab[kind] += 1
                    lab["bytes"] += nb
                return r

            setattr(cls, kind, f_wrapped)
            notes.append(f"{cls.__name__}.{kind} wrapped")

    wrap_field("to_numpy")
    wrap_field("from_numpy")
    return notes


# --------------------------------------------------------------------------
# 3. 逐函数计时：包住每个 @ti.kernel 属性 + 若干宿主编排方法
# --------------------------------------------------------------------------
_HOST_METHODS = [
    "step",
    "update_temperature_BCs",
    "_prepare_scalar_substeps",
    "step_radial_substeps",
    "refresh_evolution_fields",
    # 2D / 3D host orchestrators -- they are reachable through the MRO walk
    # already (every one is a class attribute); listed here as the safety net
    # for any that got attached to the instance.  A name the format does not
    # own resolves to None and is skipped, so a union is safe here.
    "_update_step_bcs",
    "_step_et",
    "_ibm_post_collision",
    "maybe_refresh_evolution",
    "update_bc",
]
# 会被 step()/_step_ab() 嵌套调用 -> 其读数已含内层叶子，求和时必须剔除，
# 否则「各阶段之和」会大于步时（口径错误，不是被测对象慢）。
_PARENTS = {
    "lb.step", "lb._step_ab", "lb._step_aa", "lb._step_slbm",
    "lb._seed_scalars_from_S", "lb._seed_flow", "lb._ibm_pre_collision",
    # host loop that launches the 2*(m_max-1) radial substep kernels
    "lb.step_radial_substeps",
}
# 2D / 3D 的剔除集**必须独立**：把 ax 的表直接并过来会在「同名但是在 2D/3D 里
# 是 kernel 叶子」的入口上少算叶子（例：`flow.ab_step_fluid` 在 2D 是 Python
# 派发器、在 3D 是 @ti.kernel）。所以按格式选表，而不是取并集。
_PARENTS_2D = {
    "lb.step", "lb._step_ab", "lb._step_aa", "lb._step_et", "lb._step_slbm",
    "lb._update_step_bcs", "lb.update_bc", "lb.update_temperature_BCs",
    "lb.maybe_refresh_evolution", "lb._ibm_pre_collision",
    "lb._ibm_post_collision", "lb._warn_explicit_drag_stability",
    "lb._prepare_species_transport_step", "lb._snapshot_mass_fraction_boundary",
    "lb._apply_mass_fraction_boundary", "lb._validate_species_transport_state",
    "lb._check_species_transport_error",
    # Python-level collision / BC-model dispatchers on the flow worker
    "flow.ab_step_fluid", "flow.apply_boundary_model",
}
_PARENTS_3D = {
    "lb.step", "lb._step_ab", "lb._step_aa", "lb._step_slbm",
    "lb.update_bc", "lb.update_temperature_BCs", "lb.maybe_refresh_evolution",
    "lb._ibm_pre_collision", "lb._ibm_post_collision",
    "lb._warn_explicit_drag_stability",
    "lb._prepare_species_transport_step", "lb._snapshot_mass_fraction_boundary",
    "lb._apply_mass_fraction_boundary", "lb._validate_species_transport_state",
    "lb._check_species_transport_error",
    # scalar-macro / SLBM recovery orchestrators (wrap the point+dense kernels)
    "lb.aa_macro_recovery", "lb.slbm_macro_recovery",
    "slbm.step",
}
_PARENTS_BY_FORMAT = {"ax": _PARENTS, "2d": _PARENTS_2D, "3d": _PARENTS_3D}
# 只做指针/列表搬运、不含计算的编排入口：单独列出以便把「纯Python开销」和
# 「真kernel」分开（它们的耗时就是 launch + 解释器开销）。
# 由 install_stage_timers() 按检测到的格式改写（默认 = ax 表，向后兼容）。
_NESTED = _PARENTS
_ACTIVE_FORMAT = "ax"

# --no-scalars 必须一并剥掉的配置段。模块旗标（module.temperature 等）**不足以**
# 关掉标量层：loader 是按键/段取值的。
#   * load_thermal_properties -> load_thermal_properties_fluid 只要
#     thermalPropertiesFluid 段存在就写 lb.set_TF_delay(...)
#     (src/LBM/config/_config_loader.py:1253-1258)，而 temperature=false 时
#     求解器根本没分配 TF_delay -> AttributeError（ 在
#     configs/park_open_2d.yaml 上实测）。
#   * 物种同理：species_diffusion_form() 仍会读到 mass_fraction 形式的
#     diffusionForm 并在 isChemical=False 时 raise。
_SCALAR_SECTIONS = ("thermalPropertiesFluid", "thermalPropertiesSolid",
                    "chemicalProperties", "radiationProperties")


def solver_format(lb) -> str:
    """'ax' | '2d' | '3d' | 'unknown' -- from the solver class, not the config.

    The ax composite owns ``nr`` (radial cells) and never ``ny``; the 2D/3D
    composites own nx/ny/nz.  Class name is the primary key because 2D and 3D
    both expose ``X/Y/Z`` config keys -- the config cannot tell them apart.
    """
    name = type(lb).__name__
    if "Axial" in name or (hasattr(lb, "nr") and not hasattr(lb, "nx")):
        return "ax"
    if name.startswith("LBM2D"):
        return "2d"
    if name.startswith("LBM3D"):
        return "3d"
    return "unknown"


def install_stage_timers(lb) -> list[str]:
    """Wrap every *callable* class attribute of lb / lb.flow / lb.scalar / lb.slbm.

    Duck-typed on purpose: in taichi 1.7.4 a ``@ti.kernel`` method inside a
    ``@ti.data_oriented`` class is a ``_BoundedDifferentiableMethod``, which
    inherits from ``object`` only -- ``isinstance(attr, ti.Kernel)`` is False,
    and a 1.7.4 `Kernel` subclass check misses it too.  The class-dict walk
    (not dir()+getattr) also avoids firing property getters: this repo has
    properties with per-access side effects (e.g. ``solver.TF`` returns a FRESH
    proxy object on every access).
    """
    wrapped: list[str] = []
    global _NESTED, _ACTIVE_FORMAT
    _ACTIVE_FORMAT = solver_format(lb)
    _NESTED = _PARENTS_BY_FORMAT.get(_ACTIVE_FORMAT, _PARENTS)
    targets = [("lb", lb)]
    for sub in ("flow", "scalar", "slbm", "ibm"):
        obj = getattr(lb, sub, None)
        if obj is not None:
            targets.append((sub, obj))

    def make_timer(label, fn):
        def timer(*a, **k):
            t0 = time.perf_counter_ns()
            _LABEL_STACK.append(label)
            try:
                return fn(*a, **k)
            finally:
                _LABEL_STACK.pop()
                _STAGE_MS[label] += (time.perf_counter_ns() - t0) / 1e6
                _STAGE_N[label] += 1
        return timer

    done: set[str] = set()

    def install(obj, prefix, name, attr):
        label = f"{prefix}.{name}"
        if label in done:
            return
        done.add(label)
        # Bind through the class itself, never call the raw class-dict entry:
        #  * a plain method needs its `self`;
        #  * a taichi kernel inside @ti.data_oriented is a
        #    _BoundedDifferentiableMethod that is NOT a descriptor -- its owner
        #    (the instance) is injected by the metaclass on attribute access, so
        #    only the value returned by getattr(obj, name) carries it.  Calling
        #    the class-dict object directly reaches
        #    `assert not hasattr(clsobj, '_data_oriented')` and dies.
        try:
            target = getattr(obj, name)
        except Exception as exc:  # pragma: no cover - defensive
            _MISC["n"] += 1
            wrapped.append(f"!! {label}: getattr {exc!r}")
            return
        if not callable(target):
            return
        try:
            setattr(obj, name, make_timer(label, target))
        except (AttributeError, TypeError) as exc:
            _MISC["n"] += 1
            wrapped.append(f"!! {label}: {exc}")
        else:
            wrapped.append(label)

    for prefix, obj in targets:
        seen = set()
        for klass in type(obj).__mro__:
            for name, attr in list(vars(klass).items()):
                if name.startswith("__") or name in seen:
                    continue
                seen.add(name)
                if not callable(attr) or isinstance(attr, (type, staticmethod)):
                    continue
                install(obj, prefix, name, attr)
    for name in _HOST_METHODS:
        fn = getattr(lb, name, None)
        if fn is None or not callable(fn):
            continue
        if f"lb.{name}" in done:
            continue
        done.add(f"lb.{name}")
        label = f"lb.{name}"
        try:
            setattr(lb, name, make_timer(label, fn))
            wrapped.append(label)
        except (AttributeError, TypeError) as exc:
            wrapped.append(f"!! {label}: {exc}")
    return wrapped


# --------------------------------------------------------------------------
# 3b. 对象图遍历 / 场字节计数
# --------------------------------------------------------------------------
def _is_field_like(o) -> bool:
    """Duck-typed field test: has shape + to_numpy, is not a class/module.

    taichi1.7.4 exposes ScalarField / VectorField / MatrixField as unrelated
    classes, so isinstance against one imported base silently misses the others.
    """
    return (not isinstance(o, type) and hasattr(o, "shape") and hasattr(o, "to_numpy")
            and hasattr(o, "dtype"))


def _iter_graph(root):
    """Yield (path, object) over the solver object graph (fields included)."""
    seen: set[int] = set()
    stack = [("lb", root)]
    while stack:
        path, obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        yield path, obj
        if _is_field_like(obj):
            continue
        if isinstance(obj, dict):
            stack.extend((f"{path}[{k!r}]", v) for k, v in list(obj.items()))
        elif isinstance(obj, (list, tuple, set)):
            stack.extend((f"{path}[{i}]", v) for i, v in enumerate(obj))
        elif hasattr(obj, "__dict__"):
            stack.extend((f"{path}.{k}", v) for k, v in list(vars(obj).items()))


def _field_classes(lb) -> list[type]:
    classes: list[type] = []
    for _, obj in _iter_graph(lb):
        if not _is_field_like(obj):
            continue
        for cls in type(obj).__mro__:
            if cls in classes:
                continue
            if "to_numpy" in cls.__dict__:
                classes.append(cls)
    return classes


_ITEMSIZE = {"f16": 2, "f32": 4, "f64": 8,
             "i8": 1, "i16": 2, "i32": 4, "i64": 8,
             "u8": 1, "u16": 2, "u32": 4, "u64": 8, "bool": 1}


def _field_bytes(f) -> int:
    """Allocated bytes of one field (allocated shape, incl. row padding).

    taichi's DataType is a pybind11 object exposing only element_type()/
    to_string(); it is NOT a numpy dtype, and numpy does not know 'f32'
    either -- so map the taichi name through an explicit table.
    """
    dt = f.dtype
    try:
        dt = dt.element_type()
    except Exception:
        pass
    name = str(dt.to_string())
    itemsize = _ITEMSIZE.get(name)
    if itemsize is None:
        raise KeyError(f"unknown taichi dtype {name!r}")
    n = 1
    for s in f.shape:
        n *= int(s)
    return n * itemsize


def field_memory_report(lb) -> dict:
    fields: dict[str, dict] = {}
    arrays = {"count": 0, "bytes": 0}
    for path, obj in _iter_graph(lb):
        if _is_field_like(obj):
            try:
                fields[path] = {"shape": [int(s) for s in obj.shape],
                                "dtype": str(obj.dtype.to_string()),
                                "bytes": _field_bytes(obj)}
            except Exception as exc:  # pragma: no cover - defensive
                fields[path] = {"error": repr(exc)}
            continue
        if isinstance(obj, np.ndarray):
            arrays["count"] += 1
            arrays["bytes"] += int(obj.nbytes)
    ti_bytes = sum(v["bytes"] for v in fields.values() if "bytes" in v)
    rss = None
    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except Exception:  # pragma: no cover
        pass
    return {
        "ti_fields": len(fields),
        "ti_field_bytes": int(ti_bytes),
        "numpy_arrays": arrays,
        "rss_bytes": rss,
        "largest_fields": sorted(
            ({"path": p, **v} for p, v in fields.items() if "bytes" in v),
            key=lambda d: -d["bytes"])[:15],
        "fields": fields,
    }


# --------------------------------------------------------------------------
# 5. 求解器构建：走真实 yaml -> SimulationRunner._load_all + _load_initial
# --------------------------------------------------------------------------
def build_solver(cfg: dict, log):
    from LBM.run.runner import SimulationRunner
    runner = SimulationRunner(cfg, log)
    runner._load_all()          # ti.init + solver + 所有 config 项
    runner._load_initial(None)   # initialCondition（几何 / IC）
    lb = runner.lb
    lb.init_python()
    lb.init_simulation()
    return lb


def load_cfg(path: Path, dx: float | None, name: str | None, steps: int | None,
             dt: float | None = None, no_scalars: bool = False,
             evo_backend: str | None = None,
             evo_interval: int | None = None) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if dx is not None:
        cfg.setdefault("spaceControl", {})["DX"] = float(dx)
    if dt is not None:
        cfg.setdefault("timeControl", {})["DT"] = float(dt)
    if no_scalars:
        # perf-only ablation: same grid + same flow, scalar/chem layers off.
        # NOT a physics leg -- the point is to price the D2Q5/species layer.
        # The property SECTIONS have to go too (see _SCALAR_SECTIONS): the
        # module flags alone leave the loaders walking scalar paths that the
        # disabled solver cannot service.
        mod = cfg.setdefault("module", {})
        mod["temperature"] = False
        mod["chemistry"] = False
        mod["radiation"] = False
        dropped = [k for k in _SCALAR_SECTIONS if k in cfg]
        for k in dropped:
            cfg.pop(k)
        print(f"[perf] --no-scalars: dropped sections {dropped}; "
              "module.temperature/chemistry/radiation=False")
    if evo_backend is not None or evo_interval is not None:
        part = cfg.setdefault("initialCondition", {}).setdefault("solid", {}).setdefault("particle", {})
        if evo_backend is not None:
            # Since ax is device-only: "numpy" now only triggers the
            # deprecation shim and runs the SAME device kernel.  The flag is
            # kept so pre-change measurements can still be reproduced from the
            # instrument's own help text (it is not a backend switch any more).
            part["refreshBackend"] = evo_backend
        if evo_interval is not None:
            part["refreshInterval"] = int(evo_interval)
    if name:
        cfg.setdefault("basic", {})["name"] = name
    if steps is not None:
        cfg.setdefault("timeControl", {})["steps"] = int(steps)
    return cfg


def grid_size(lb) -> dict:
    """Cells actually stepped. ax: nr*nz (the meridional plane). 2D: nx*ny*nz.

    ``format`` is recorded so a JSON from a different revision can be told
    apart without guessing from the key set (ax has no `ny`, 2D has nz == 1).
    """
    fmt = solver_format(lb)
    if fmt == "ax":
        nr = int(getattr(lb, "nr", lb.nx))
        nz = int(getattr(lb, "nz", getattr(lb, "ny", 1)))
        return {"format": "ax", "nr": nr, "nz": nz, "cells": nr * nz}
    nx = int(getattr(lb, "nx", 0))
    ny = int(getattr(lb, "ny", 0))
    nz = int(getattr(lb, "nz", 1))
    return {"format": fmt, "nx": nx, "ny": ny, "nz": nz,
            "cells": nx * ny * nz}


# --------------------------------------------------------------------------
# 6. 三个 mode
# --------------------------------------------------------------------------
def mode_raw(lb, steps, warmup, meta) -> dict:
    for _ in range(warmup):
        lb.step()
    per_step: list[float] = []
    t_start = time.perf_counter()
    for _ in range(steps):
        t0 = time.perf_counter()
        lb.step()
        per_step.append(time.perf_counter() - t0)
    total = time.perf_counter() - t_start
    cells = grid_size(lb)
    mlups = cells["cells"] * steps / total / 1e6
    return {
        **meta, **cells, "mode": "raw", "steps": steps,
        "total_s": total, "mlups": mlups,
        "step_ms": {
            "mean": statistics.fmean(per_step) * 1e3,
            "median": statistics.median(per_step) * 1e3,
            "min": min(per_step) * 1e3,
            "max": max(per_step) * 1e3,
            "stdev": statistics.pstdev(per_step) * 1e3,
        },
        "mlups_x_traj_per_s": steps / total,
    }


def mode_staged(lb, steps, warmup, meta) -> dict:
    install_hooks(lb)
    wrapped = install_stage_timers(lb)
    for _ in range(warmup):
        lb.step()
    reset_counters()
    t_start = time.perf_counter()
    for _ in range(steps):
        lb.step()
    total = time.perf_counter() - t_start
    cells = grid_size(lb)
    step_ms = total / steps * 1e3
    total_ms = total * 1e3
    leaves = {k: v for k, v in _STAGE_MS.items() if k not in _NESTED}
    leaf_total = sum(leaves.values())
    # 仪器自身的判据（，随 2D/3D 支持一起加）：剔除集配错是本仪器
    # 唯一会**静默**给出错读数的失效模式 —— 少剔一个编排入口 ⇒ 叶子求和大于
    # 墙钟（物理上不可能）；一个 stage 都没包上 ⇒ 全部读数都是空的。
    # 同族规矩见 AGENTS「门出了绿判据之前，先问它是否读到了东西」。
    leaf_gt_wall = leaf_total > total * 1e3 * 1.001
    unattributed_ms = (total_ms - leaf_total) / steps
    if leaf_gt_wall:
        print(f"[perf][WARN] leaf sum {leaf_total:.3f} ms > wall {total * 1e3:.3f} ms "
              f"-> _PARENTS_BY_FORMAT['{_ACTIVE_FORMAT}'] misses a nested "
              f"orchestrator; the stage table is NOT a valid step budget")
    if unattributed_ms < 0.0:
        # 负的「未归因」在物理上不可能：要么剔除集漏了编排入口（叶子多算，上面
        # 那条 WARN 同时会亮），要么两者单位不一致（：首版拿秒做被减数，
        # 读出 -5.572 ms/步，而 leaf_gt_wall 因为用的是 total*1e3 反而是对的）。
        print(f"[perf][WARN] unattributed step time is NEGATIVE "
              f"({unattributed_ms:.3f} ms/step) -> this reading is self-"
              f"inconsistent (leaf_total and total_ms are in different units, or "
              f"a nested orchestrator is missing from _NESTED); do NOT quote it")
    if len(_STAGE_N) <= 1:
        print(f"[perf][WARN] only {len(_STAGE_N)} stage timer(s) installed -> "
              f"this reading has NO TEETH (see install_stage_timers)")
    top = sorted(_STAGE_MS.items(), key=lambda kv: -kv[1])[:14]
    stages = {
        k: {"total_ms": round(v, 3), "calls": _STAGE_N[k],
            "ms_per_step": round(v / steps, 4),
            "calls_per_step": round(_STAGE_N[k] / steps, 3),
            "is_nested_parent": k in _NESTED,
            "pct_of_step": round(100.0 * v / total_ms, 2)}
        for k, v in top
    }
    return {
        **meta, **cells, "mode": "staged", "steps": steps,
        "total_s": total, "step_ms": step_ms,
        "mlups": cells["cells"] * steps / total / 1e6,
        "stages": stages,
        "leaf_sum_ms_per_step": leaf_total / steps,
        # leaf_total 是**全程累计** ms（_STAGE_MS 按 ms 累加），total 是秒 —— 两者
        # 单位不同， 首跑把 (total - leaf_total)/steps 读成 -5.572 ms/步
        # （= total_ms/30 - leaf_total/30 - 5.58）。必须用 total_ms。
        "unattributed_ms_per_step": (total_ms - leaf_total) / steps,
        "leaf_pct_of_step": round(100.0 * leaf_total / total_ms, 2),
        "leaf_gt_wall": leaf_gt_wall,
        "unattributed_negative": unattributed_ms < 0.0,
        "n_stage_timers": len(_STAGE_N),
        "transfers_by_caller": {
            k: {"to_numpy_per_step": round(v["to_numpy"] / steps, 2),
                "from_numpy_per_step": round(v["from_numpy"] / steps, 2),
                "MiB_per_step": round(v["bytes"] / steps / 2**20, 4)}
            for k, v in sorted(_XFER_BY_LABEL.items(),
                                key=lambda kv: -kv[1]["bytes"])[:10]
        },
        "sync_per_step": {"n": _SYNC["n"] / steps, "ms": _SYNC["s"] / steps * 1e3},
        "transfer_per_step": {
            k: {"n": v["n"] / steps, "MiB": v["bytes"] / steps / 2**20, "ms": v["s"] / steps * 1e3}
            for k, v in _XFER.items()
        },
        "host_to_device_note": (
            "on a GPU backend these two counters ARE the PCIe traffic (each "
            "to_numpy/from_numpy is a synchronising copy); on CPU they are plain "
            "numpy copies inside the same address space"
        ),
        "wrapped": wrapped,
        "memory": field_memory_report(lb),
    }


def mode_kernels(lb, steps, warmup, meta) -> dict:
    """Per-kernel SELF time from taichi's own kernel profiler.

    ``print_kernel_profiler_info`` accepts only 'count' | 'trace' in 1.7.4 (a
    third value raises) — 'count' runs the statistics pass, whose results are
    then read out structurally instead of scraping the printed table.
    """
    import contextlib
    import io

    from taichi.profiler.kernel_profiler import get_default_kernel_profiler
    for _ in range(warmup):
        lb.step()
    ti.profiler.clear_kernel_profiler_info()
    t_start = time.perf_counter()
    for _ in range(steps):
        lb.step()
    total = time.perf_counter() - t_start
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ti.profiler.print_kernel_profiler_info("count")
    prof = get_default_kernel_profiler()
    stats = {}
    for name, res in getattr(prof, "_statistical_results", {}).items():
        try:
            counter = int(res.counter)
            ktotal = float(res.total_time)   # NOT `total`: that is the wall clock
            stats[name] = {
                "counter": counter,
                "total_ms": ktotal,
                "avg_ms": ktotal / counter if counter else 0.0,
                "min_ms": float(res.min_time),
                "max_ms": float(res.max_time),
            }
        except Exception as exc:  # pragma: no cover - defensive
            stats[name] = {"error": repr(exc)}
    try:
        kernel_total_s = float(ti.profiler.get_kernel_profiler_total_time())
    except Exception:
        kernel_total_s = float("nan")
    cells = grid_size(lb)
    step_ms = total / steps * 1e3
    return {
        **meta, **cells, "mode": "kernels", "steps": steps,
        "total_s": total, "step_ms": step_ms,
        "mlups": cells["cells"] * steps / total / 1e6,
        "kernel_total_ms_per_step": kernel_total_s / steps * 1e3,
        "kernel_overhead_ms_per_step": step_ms - kernel_total_s / steps * 1e3,
        "kernel_stats": stats,
        "kernel_report": buf.getvalue(),
    }


def _short_path(p: str) -> str:
    """Display name for a profiler frame: repo-relative, or a package tail."""
    try:
        rp = Path(p).resolve()
        try:
            return str(rp.relative_to(REPO_ROOT))
        except ValueError:
            parts = rp.parts
            for marker in ("site-packages", "lib"):
                if marker in parts:
                    return "/".join(parts[parts.index(marker) + 1:])
            return rp.name
    except Exception:
        return p


def mode_profile(lb, steps, warmup, meta) -> dict:
    """cProfile the Python side of the step loop — HOST attribution only.

    Answers the one question the staged table cannot: which host function owns
    the unattributed residual (step − leaf-kernel timers). cProfile inflates
    absolute times several-fold and adds a frame hook to every call, so never
    quote step_ms from this mode — read the ranking, not the magnitude.

    On the CPU arch a kernel launch executes the kernel synchronously, so a
    ``@ti.kernel``'s own tottime contains device work; the host cost is the
    tottime of the ordinary Python frames around it (that is what
    ``stages`` in the staged mode is for, and the two agree by construction).
    """
    import cProfile
    import pstats
    for _ in range(warmup):
        lb.step()
    ti.sync()
    pr = cProfile.Profile()
    t_start = time.perf_counter()
    pr.enable()
    for _ in range(steps):
        lb.step()
    pr.disable()
    total = time.perf_counter() - t_start

    st = pstats.Stats(pr)
    by_func: dict[tuple[str, str], dict] = {}
    for (fn, lineno, func), (cc, nc, tt, ct, _callers) in st.stats.items():
        key = (fn, func)
        a = by_func.setdefault(key, {"file": fn, "func": func, "lineno": lineno,
                                     "nc": 0, "tt": 0.0, "ct": 0.0})
        a["nc"] += nc
        a["tt"] += tt
        a["ct"] += ct

    by_file: dict[str, float] = {}
    for a in by_func.values():
        by_file[a["file"]] = by_file.get(a["file"], 0.0) + a["tt"]

    def _row(a, base):
        return {
            "func": a["func"],
            "where": f"{_short_path(a['file'])}:{a['lineno']}",
            "calls_per_step": a["nc"] / steps,
            "self_ms_per_step": a["tt"] / steps * 1e3,
            "cum_ms_per_step": a["ct"] / steps * 1e3,
            "pct_of_profiled": a["tt"] / base * 100.0,
        }

    base = sum(a["tt"] for a in by_func.values()) or 1.0
    rows = sorted(by_func.values(), key=lambda a: -a["tt"])

    # Callers of the hot frames: cProfile keys per LINE, so a function's sites
    # must be merged before its callers can be ranked. This is what decides
    # whether a taichi-internal cost (e.g. the @ti.data_oriented
    # __getattribute__ hook) is driven by LBM host code or by the launch
    # machinery — i.e. whether fewer launches or fewer self.X reads pay.
    def _callers_of(a, top_n=3):
        agg: dict[tuple[str, str], dict] = {}
        for (fn, _ln, func), v in st.stats.items():
            if fn != a["file"] or func != a["func"]:
                continue
            for (cfn, _cln, cf), (cc, nc, tt, ct) in (v[4] or {}).items():
                e = agg.setdefault((cfn, cf), {"calls": 0, "tt": 0.0})
                e["calls"] += nc
                e["tt"] += tt
        out = [{"caller": f"{k[1]} ({_short_path(k[0])})",
                "calls_per_step": e["calls"] / steps,
                "self_ms_per_step": e["tt"] / steps * 1e3}
               for k, e in sorted(agg.items(), key=lambda kv: -kv[1]["calls"])[:top_n]]
        return out

    top = []
    for a in rows[:30]:
        row = _row(a, base)
        if a["tt"] > 0.0:
            row["callers"] = _callers_of(a)
        top.append(row)

    fbase = sum(by_file.values()) or 1.0
    files = [{"file": _short_path(f), "self_ms_per_step": t / steps * 1e3,
              "pct_of_profiled": t / fbase * 100.0}
             for f, t in sorted(by_file.items(), key=lambda kv: -kv[1])[:20]]

    cells = grid_size(lb)
    return {
        **meta, **cells, "mode": "profile", "steps": steps,
        "total_s": total, "step_ms": total / steps * 1e3,
        "mlups": cells["cells"] * steps / total / 1e6,
        "profiled_self_total_ms_per_step": fbase / steps * 1e3,
        "top_self": top,
        "top_files": files,
    }


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--mode", required=True,
                    help="raw | staged | profile | kernels, or a comma list of "
                         "them (e.g. raw,staged) to run several phases in ONE "
                         "process — every process pays a cold Taichi JIT here, "
                         "because the offline cache lock is unavailable")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--dx", type=float, default=None,
                    help="override spaceControl.DX (perf scaling study)")
    ap.add_argument("--dt", type=float, default=None,
                    help="override timeControl.DT — scale it with --dx to keep "
                         "the diffusion number d_lu=D*dt/dx^2 fixed, so the "
                         "scaled legs stay the same physical problem and only "
                         "the memory traffic changes")
    ap.add_argument("--name", default=None, help="override basic.name")
    ap.add_argument("--kernel-profiler", default=None,
                    help="'1'/'0' -- default: 1 for --mode kernels, else 0")
    ap.add_argument("--no-scalars", action="store_true",
                    help="perf ablation: module.temperature/chemistry/radiation = false")
    ap.add_argument("--evo-backend", choices=("numpy", "kernel"), default=None,
                    help="initialCondition.solid.particle.refreshBackend -- "
                         "'kernel' moves the per-step conversion refresh off the host")
    ap.add_argument("--evo-interval", type=int, default=None,
                    help="initialCondition.solid.particle.refreshInterval")
    ap.add_argument("--out", type=Path, default=None, help="write JSON here")
    ap.add_argument("--skip-bwref", action="store_true")
    ap.add_argument("--threads", type=int, default=None,
                    help="taichi cpu_max_num_threads (thread-pool size)")
    ap.add_argument("--arch", choices=("cpu", "gpu", "cuda", "vulkan"), default=None,
                    help="force taichi arch, overriding basic.arch from the config. "
                         "2D/3D production configs carry arch: gpu; forcing cpu keeps "
                         "the reading comparable with the archived ax CPU baseline")
    args = ap.parse_args(argv)

    fns = {"raw": mode_raw, "staged": mode_staged, "kernels": mode_kernels,
           "profile": mode_profile}
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    if not modes:
        raise SystemExit("--mode must name at least one of raw/staged/kernels/profile")
    for _m in modes:
        if _m not in fns:
            raise SystemExit(
                f"unknown --mode {_m!r} (want raw/staged/kernels/profile)")

    kp = args.kernel_profiler
    if kp is None:
        kp = "1" if "kernels" in modes else "0"
    kp = kp not in ("0", "false", "False", "")
    if "kernels" in modes and len(modes) > 1 and kp:
        # taichi's kernel profiler is a ti.init-level global: it cannot be turned
        # on for just one phase, and it instruments every launch. Mixing it into
        # a raw/staged phase would inflate exactly the wall clock those phases
        # exist to measure, so require the operator to opt in explicitly.
        if args.kernel_profiler is None:
            raise SystemExit(
                "--mode kernels reprofiles every phase: run it alone, or pass "
                "--kernel-profiler 1 to accept the inflated raw/staged timings")

    # taichi 尚未初始化（loader 自己会 ti.reset()+ti.init）：在这里注入
    # kernel_profiler 开关与 env，供后续所有 ti.init 调用生效。
    _orig_init = ti.init

    def _init_with_flags(*a, **kw):
        kw.setdefault("kernel_profiler", kp)
        if args.threads is not None:
            kw.setdefault("cpu_max_num_threads", int(args.threads))
        if args.arch is not None:
            # the loader passes arch= as a keyword (config/_config_loader.py:247
            # ff); setdefault would lose to it, so this one is an override.
            kw["arch"] = getattr(ti, args.arch)
        return _orig_init(*a, **kw)

    ti.init = _init_with_flags
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    bwref = None if args.skip_bwref else measure_copy_bandwidth_gbs()
    if bwref:
        print(f"[perf] numpy f32 copy bandwidth (1 thread): {bwref:.1f} GB/s")
    if args.threads is not None:
        mt = measure_copy_bandwidth_gbs(threads=int(args.threads))
        print(f"[perf] numpy f32 copy bandwidth ({args.threads} threads): "
              f"{mt:.1f} GB/s")

    log = logging.getLogger("axperf")
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.WARNING)

    cfg = load_cfg(args.config, args.dx, args.name, args.steps, args.dt,
                   args.no_scalars, args.evo_backend, args.evo_interval)
    lb = build_solver(cfg, log)

    arch = str(ti.lang.impl.current_cfg().arch)
    try:
        substeps = dict(lb._scalar_substep_counts())
    except Exception:
        substeps = None
    meta = {
        "config": str(args.config),
        "case_name": cfg.get("basic", {}).get("name"),
        "dx": float(cfg["spaceControl"]["DX"]),
        "dt": float(cfg["timeControl"]["DT"]),
        "arch": arch,
        "copy_bwref_gbs": bwref,
        "threads": args.threads or os.cpu_count(),
        "temperature": bool(getattr(lb, "temperature", False)),
        "chemistry": bool(getattr(lb, "chemistry", False)),
        "porous": bool(getattr(lb, "poro", False)),
        "radiation": bool(getattr(lb, "radiation", False)),
        "streaming": str(getattr(lb, "streaming_model", "?")),
        "collision": str(getattr(lb, "collision_model", "?")),
        "strict_flow": bool(getattr(lb, "strict_flow", False)),
        "species": len(getattr(lb, "species_objs", []) or []),
        "n_nonfix_species": len(getattr(lb, "sp_S", []) or []),
        "n_fix_species": len(getattr(lb, "sp_FIX_S", []) or []),
        "poro_evo": bool(getattr(lb, "poro_evo", False)),
        "darcy_udf_on": bool(getattr(lb, "darcy_udf_on", False)),
        "evo_refresh_interval": getattr(lb, "evo_refresh_interval", None),
        # device-only since: the refresh backend is no longer a
        # per-solver attribute, so this is recorded as the literal "device".
        "evo_refresh_backend": "device",
        "radial_substeps": substeps,
    }
    print(f"[perf] {meta['case_name']} dx={meta['dx']} arch={arch} "
          f"grid={grid_size(lb)} T={meta['temperature']} C={meta['chemistry']} "
          f"threads={meta['threads']}")

    def _print_result(mode, result):
        pfx = "" if len(modes) == 1 else f"[{mode}] "
        if mode == "raw":
            print(f"[perf] {pfx}step {result['step_ms']['mean']:.3f} ms "
                  f"(median {result['step_ms']['median']:.3f}, "
                  f"min {result['step_ms']['min']:.3f})  MLUPS={result['mlups']:.3f}")
        elif mode == "staged":
            print(f"[perf] {pfx}step {result['step_ms']:.3f} ms  "
                  f"MLUPS={result['mlups']:.3f}  "
                  f"leaf {result['leaf_sum_ms_per_step']:.3f} ms  "
                  f"unattributed {result['unattributed_ms_per_step']:.3f} ms")
            print(f"[perf] {pfx}sync/step {result['sync_per_step']['n']:.1f} "
                  f"({result['sync_per_step']['ms']:.3f} ms)   transfer/step "
                  f"to_numpy n={result['transfer_per_step']['to_numpy']['n']:.1f} "
                  f"from_numpy n={result['transfer_per_step']['from_numpy']['n']:.1f}")
            m = result["memory"]
            print(f"[perf] {pfx}ti fields {m['ti_fields']} = "
                  f"{m['ti_field_bytes']/2**20:.2f} MiB   "
                  f"RSS {0 if not m['rss_bytes'] else m['rss_bytes']/2**20:.1f} MiB")
            for k, v in list(result["stages"].items())[:12]:
                print(f"    {pfx}{k:44s} {v['ms_per_step']:8.4f} ms/step  "
                      f"{v['calls_per_step']:5.2f} calls/step  {v['pct_of_step']:5.1f}%")
        elif mode == "profile":
            print(f"[perf] {pfx}profiled self time "
                  f"{result['profiled_self_total_ms_per_step']:.3f} ms/step "
                  f"(cProfile inflates — ranking only, not a step-time basis)")
            for v in result["top_files"][:8]:
                print(f"    {pfx}FILE {v['file'][:52]:52s} "
                      f"{v['self_ms_per_step']:8.4f} ms/step  {v['pct_of_profiled']:5.1f}%")
            for v in result["top_self"][:14]:
                print(f"    {pfx}SELF {v['func'][:30]:30s} {v['where'][:38]:38s} "
                      f"{v['calls_per_step']:7.2f} c/step {v['self_ms_per_step']:8.4f} ms  "
                      f"{v['pct_of_profiled']:5.1f}%")
                for c in v.get("callers", [])[:2]:
                    print(f"         <- {c['caller'][:58]:58s} "
                          f"{c['calls_per_step']:8.2f} c/step")
        else:
            rows = [(n, v) for n, v in result["kernel_stats"].items() if "counter" in v]
            for name, v in sorted(rows, key=lambda kv: -kv[1]["total_ms"]):
                print(f"    {pfx}{name[:58]:58s} n/step={v['counter']/result['steps']:5.2f} "
                      f"avg={v['avg_ms']*1e3:8.1f} us  "
                      f"tot={v['total_ms']/result['steps']:8.4f} ms/step")
            print(f"[perf] {pfx}kernel self time {result['kernel_total_ms_per_step']:.3f} "
                  f"ms/step  host+launch {result['kernel_overhead_ms_per_step']:.3f} "
                  f"ms/step  (step {result['step_ms']:.3f} ms)")

    results = {}
    # raw before staged: --staged installs a perf_counter wrapper around every
    # kernel call, so it must not be the phase that defines the wall clock.
    for _mode in ("raw", "staged", "profile", "kernels"):
        if _mode not in modes:
            continue
        _res = fns[_mode](lb, args.steps, args.warmup, meta)
        _res["cpu_count"] = os.cpu_count()
        _print_result(_mode, _res)
        results[_mode] = _res

    result = results[modes[0]] if len(modes) == 1 else {"meta": meta, "modes": results}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        print(f"[perf] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
