"""死调用面常驻门：没有脚本/示例/ax 测试调用已不存在的求解器方法。

为什么要有这道门
----------------
与 shadow-def 门同族，但针对另一半风险：**仪器与示例腐坏**。已实测抓到并修掉：

* `scripts/probe/ax_scalar_tracer_flush_probe.py` —— 调用早已删除的
  `set_scalar_stream_mode`，每次 `build()` 都抛 `ValueError`（该 setter 现已在
  LBM_ax 上**整体删除**，见文末「已删除格式选择器」一条）；
* `scripts/experiments/ax_darcy_range_oracle.py` —— 调用已删除的 `set_drho_cap`；
* `scripts/experiments/ax_pyro_axis_factor_probe.py` —— 调用已删除的
  `set_pyro_mass_source_form`，**被测的对比维度本身已不存在**（整脚本删除）；
* `examples/3D/pyrolysis_park_model.py` —— `export_VTK(path, iter)`；
* `examples/DPM/*.py` ×2 —— `set_MRT_parameters(nu=, s_high=)`、
  `enable_convective_outlet(face=, relaxation=)`。

它们全都**没有任何 pytest 覆盖**，所以坏了没人发现——与 AGENTS 记的「三个 IBM 测试
全是 `__main__` 脚本、零 pytest 覆盖，一次默认翻转让全部工况 NaN 而门全绿」同源。

**已删除格式选择器（新口径）**：LBM_ax 现在只有一种流动格式（strict transformed
Guo 2009 家族），所以 `set_strict_flow` / `set_guo2009_flow` /
`set_scalar_stream_mode` 已从类上删除——调它们得到 `AttributeError`（诚实失败），
而 `set_plain_flow` / `set_zhou2008_flow` 只保留为 raise-only 墓碑。本门因此把
三者一并算作「已不存在的求解器方法」：任何脚本仍调用它们都会在这里变红，而
`tests/axisym/` 下的调用点已在同一轮全部删除。

口径与运行方式
--------------
判决台是 `scripts/experiments/scan_dead_solver_calls.py`，它 import 三个求解器类
取**活** API 集合。所以这里**以子进程方式**调用它，而不是在本进程里 import ——
与仓内「逐模块子进程」纪律一致（Taichi 1.7.4 在同进程累积求解器会崩）。

**不要为了让扫描器变绿去放宽它的白名单**：白名单里的名字是 stdlib / 第三方方法，
误报应通过更精确的判定解决。
"""
import os
import subprocess
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCANNER = os.path.join(_ROOT, "scripts", "experiments",
                        "scan_dead_solver_calls.py")

# `tests/` as a whole is too large for one process on this machine (the
# instrument dies before reporting); the ax subtree is the part this campaign
# touched.  Extend per-subtree, never by raising a recursion/timeout knob.
SUBTREES = ("scripts", "examples", "tests/axisym")


@pytest.mark.skipif(not os.path.exists(_SCANNER), reason="scanner not present")
@pytest.mark.parametrize("subtree", SUBTREES)
def test_no_dead_solver_calls(subtree):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(_ROOT, "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, _SCANNER, subtree],
        cwd=_ROOT, env=env, capture_output=True, text=True, timeout=1800,
    )
    out = proc.stdout or ""
    assert "call surface: CLEAN" in out, (
        f"dead solver call sites under {subtree!r} (exit {proc.returncode}):\n"
        f"{out}\n{(proc.stderr or '')[-2000:]}"
    )


def test_scanner_has_teeth():
    """Liveness: the scanner must actually flag a call that no longer exists.

    Without this the gate above could be green because the scanner silently
    stopped finding anything — the same "vacuous ACTIVE" trap the bitwise A/B
    probe hit once already.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(_ROOT, "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    sample = os.path.join(_ROOT, "_dead_call_probe_tmp.py")
    with open(sample, "w", encoding="utf-8") as fh:
        fh.write("def f():\n"
                 "    s = LBM2DAxialSolver()  # noqa: F821\n"
                 "    s.set_this_method_never_existed()\n")
    try:
        proc = subprocess.run(
            [sys.executable, _SCANNER, "_dead_call_probe_tmp.py"],
            cwd=_ROOT, env=env, capture_output=True, text=True, timeout=1800,
        )
    finally:
        try:
            os.remove(sample)
        except OSError:
            pass
    out = proc.stdout or ""
    assert "DEAD CALL SITE" in out and "set_this_method_never_existed" in out, (
        "the scanner did not flag a deliberately dead call — the gate is "
        f"vacuous.\n{out}\n{(proc.stderr or '')[-2000:]}"
    )
