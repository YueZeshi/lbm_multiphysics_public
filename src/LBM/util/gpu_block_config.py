"""GPU 线程块大小的可选启动旋钮（纯性能配置，非物理常量）。

Role:
    从环境变量 LBM_GPU_BLOCK_DIM 读取 CUDA 每块线程数；未设置时按 kernel 类别取
    实测默认（`auto_block_dim(kind)`），显式 `0` 仍表示交给 Taichi 自适应。
    热 kernel 在编译期用 ti.static 读取此值并发出 ti.loop_config(block_dim=...)。
    该值不影响算术；CPU 后端忽略它，因此 CPU 位级 A/B 必须逐位相同。
Callers:
    src/LBM/LBM2D/_flow.py 的 AB 热 kernel；脚本
    scripts/experiments/lbm2d_block_dim_bitwise_ab.py 的位级门。
"""

import os

_ENV_KEY = "LBM_GPU_BLOCK_DIM"
_BLOCK_DIM_MIN = 1
_BLOCK_DIM_MAX = 1024


def _read_block_dim() -> int:
    raw = os.environ.get(_ENV_KEY, "0").strip()
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(
            f"{_ENV_KEY} must be an integer in "
            f"[{_BLOCK_DIM_MIN}, {_BLOCK_DIM_MAX}] (0 = Taichi default); got {raw!r}"
        ) from None
    if value != 0 and not (_BLOCK_DIM_MIN <= value <= _BLOCK_DIM_MAX):
        raise ValueError(
            f"{_ENV_KEY} must be 0 or in [{_BLOCK_DIM_MIN}, {_BLOCK_DIM_MAX}]; got {value}"
        )
    return value


# 模块导入时求值：Taichi kernel 在首次 launch 才编译，环境变量须在 import 前设定。
GPU_BLOCK_DIM = _read_block_dim()
# 显式设了环境变量（含 "0"）就完全按它来；未设才用下面的分类默认。
_ENV_SET = _ENV_KEY in os.environ

# Per-kernel defaults used only when the env knob is unset.  Measured on RTX
# 4060 Laptop (CUDA, Taichi 1.7.4), pure-flow probes, whole-step MLUPS unless a
# kernel time is named.  Every entry is a guarded win; kinds NOT listed keep
# Taichi auto because 1024 measured WORSE there.
#   2d_ab_flow  1024x512 AB: 385 -> 447 MLUPS; collide+stream kernel 0.832 ->
#               0.635 ms.  The AB macro kernel prefers auto (0.363 -> 0.413 ms),
#               so it is deliberately not given this default.
#   2d_aa_main  1024x512 AA: 516 -> 588 MLUPS; aa_step kernel 2.346 -> 1.718 ms.
#   2d_et_main  1024x512 ET: 422 -> 483 MLUPS; et_step kernel 0.796 -> 0.638 ms.
#   3d_ab_flow  128x64x64 AB: 74.9 -> 90.2 MLUPS; BOTH top-level loops faster
#               (3.654 -> 2.796 and 3.081 -> 2.820 ms).
# Negative (stay auto): 2D SLBM 701 -> 590, 3D AA 356 -> 287, 3D SLBM 525 -> 265,
# ax AB 74.7 -> 74.4 MLUPS.  Only kinds listed here get a default.
_KIND_DEFAULTS = {
    "2d_ab_flow": 1024,
    "2d_aa_main": 1024,
    "2d_et_main": 1024,
    "3d_ab_flow": 1024,
}


def auto_block_dim(kind: str) -> int:
    """Per-kind default block size for when LBM_GPU_BLOCK_DIM is unset.

    Returns 0 (= Taichi auto) when the env knob is set, so an explicit user
    value is never overridden by the table.
    """
    if _ENV_SET:
        return 0
    return _KIND_DEFAULTS.get(kind, 0)
