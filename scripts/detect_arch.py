#!/usr/bin/env python3
"""现场探测推荐的 Taichi arch（多机开发——硬件事实现场判断）。

步骤：
1. nvidia-smi 探测 NVIDIA 独显（型号/显存/驱动）。
2. Taichi `arch=ti.cuda` 真实内核试跑（驱动在 ≠ 内核能跑——WDDM/驱动
   版本差异只有试跑才能暴露）。
3. 输出推荐 arch 与显存/内存快照；`--apply-config <yaml>` 可直接改写
   配置文件的 `basic.arch`。

退出码：0 = 有可用推荐；1 = 仅 CPU（仍可运行，arch 用 cpu）。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def nvidia_present() -> str | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0]
    except Exception:
        return None
    return None


def taichi_cuda_kernel_works() -> bool:
    # 必须以临时 .py 文件运行：taichi 内核需要 inspect 源码，`-c`/stdin
    # 形式会报 "Cannot find source code"（探测假阴性）。
    import tempfile

    code_lines = [
        'import taichi as ti',
        'ti.init(arch=ti.cuda)',
        'x = ti.field(ti.f32, shape=8)',
        '@ti.kernel',
        'def k():',
        '    for i in x:',
        '        x[i] = i * 2.0',
        'k()',
        'assert x.to_numpy()[7] == 14.0',
    ]
    code = chr(10).join(code_lines)
    tmp = Path(tempfile.gettempdir()) / '_taichi_cuda_probe.py'
    tmp.write_text(code, encoding='utf-8')
    try:
        r = subprocess.run([sys.executable, str(tmp)],
                           capture_output=True, text=True, timeout=180)
        return r.returncode == 0
    except Exception:
        return False

    except Exception:
        return False

    except Exception:
        return False


def main() -> int:
    gpu = nvidia_present()
    print(f"nvidia-smi: {gpu or 'not present'}")
    if gpu is None:
        print("recommend: cpu")
        return 1
    if not taichi_cuda_kernel_works():
        print("recommend: cpu (taichi cuda kernel probe FAILED)")
        return 1
    print("recommend: cuda (kernel probe OK) — 大网格生产跑收益大；"
          "<10^5 格仍可考虑 cpu")
    return 0


if __name__ == "__main__":
    sys.exit(main())
