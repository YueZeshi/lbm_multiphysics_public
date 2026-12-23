"""pytest 配置与共享 fixture。

所有测试共享：
- Taichi 初始化（CPU 后端，headless，单线程）
- 路径重置（src → sys.path）
- 临时输出目录（tmp_path）

路径常量、`sys.path` 注入与 Taichi 的房规都在 `tests/harness.py`：这里是
**唯一**允许自己引导 sys.path 的地方（pytest 还没有把仓库根塞进来的时候），
测试模块一律 `from tests.harness import add_path`。
"""

import gc
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

# 必须最先 import：它在模块体里压线程数上限，而 Taichi 的 env 只在 init 时读，
# 所以它必须排在任何 `import taichi` 之前（本文件已不再顶层 import taichi）。
from tests import harness  # noqa: E402

# 被测代码在 src/：这是每个测试模块都假设的前提。
harness.add_path("src")

# workspace_tmp 以顶层名被 tests/misc/test_workspace_tmp_helper.py 直接导入，
# 所以这一步仍然需要 tests/ 在 sys.path 上（而不是只有仓库根）。
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from workspace_tmp import (  # noqa: E402
    _WorkspaceTmpPathFactory,
    scratch_dir,
    scratch_file,
    tmp_path,
    tmp_path_factory,
)

# Re-exported so a test can `from tests.conftest import scratch_dir`, and so the
# overridden fixtures are visible as attributes of this module (pytest collects
# fixtures from conftest by name).
__all__ = [
    "init_taichi", "reclaim_memory", "src_path",
    "lbm2d_solver", "lbm3d_solver", "tmp_output",
    "tmp_path", "tmp_path_factory",
    "_WorkspaceTmpPathFactory", "scratch_dir", "scratch_file",
]

_SRC = harness.SRC

# 记录初始化状态，避免 pytest 收集阶段就触发 JIT 编译
_ti_initialized = False


def _ensure_ti():
    global _ti_initialized
    if not _ti_initialized:
        harness.init_taichi()
        _ti_initialized = True


# ── Fixtures ────────────────────────────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def init_taichi():
    """Session 级别初始化 Taichi（所有测试共享，编译缓存复用）。"""
    _ensure_ti()
    yield


@pytest.fixture(autouse=True)
def reclaim_memory():
    """每个测试后回收 Python 侧对象，防止跨测试累积导致 OOM。

    背景（）：低内存设备（如 WSL VM 上限 4GB，约 3.8GB 可用）上
    pytest 全量运行时 Taichi 内核 JIT + 大量顺序求解器对象/NumPy 副本会累积到
    接近内存上限触发 `global_oom` 闪退。Taichi 的 C++ 内存池在进程内不归还 OS，
    因此网格本身再小也无法阻止高水位增长；但 `gc.collect()` 会释放已死亡的
    Python 求解器对象、Taichi field 引用和 numpy 数组，是抑制跨测试累积的标准手段。

    注意：这不能把 Taichi 编译内核的峰值内存归还 OS。若 `make test-all` 仍 OOM，
    需对重型 3D 测试模块做进程级隔离（见 docs 记录），而非继续缩小网格。
    """
    yield
    gc.collect()


@pytest.fixture
def src_path():
    """返回 src 目录路径。"""
    return _SRC


@pytest.fixture
def tmp_output(tmp_path):
    """返回临时输出目录（用于 VTK / PVD 等文件输出测试）。"""
    out = tmp_path / "output"
    out.mkdir()
    return out


@pytest.fixture
def lbm2d_solver():
    """标准网格（50×50×1）LBM2D 求解器，无物理模块，用于流场验证。"""
    _ensure_ti()
    from LBM.LBM2D import LBM2DSolver

    s = LBM2DSolver(
        X=0.5,
        Y=0.5,
        Z=0.001,
        dx=0.01,
        dt=0.001,
        name="lbm2d_flow",
    )
    s.init_simulation()
    s.init_kernel()
    return s


@pytest.fixture
def lbm3d_solver():
    """标准网格（20×20×20）LBM3D 求解器。"""
    _ensure_ti()
    from LBM.LBM3D import LBM3DSolver

    s = LBM3DSolver(
        X=0.2,
        Y=0.2,
        Z=0.2,
        dx=0.01,
        dt=0.001,
        name="lbm3d_flow",
    )
    s.init_simulation()
    s.init_kernel()
    return s
