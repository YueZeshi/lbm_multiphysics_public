"""test_cad.py — CAD 可视化集成测试（可选，需要 cadquery + pyvista）。

环境守卫（2026-11-01）：
    本机的 ``cadquery``（OCCT 7.x / Windows）**能 import，但解释器退出时崩**：
    ``.venv\\Scripts\\python.exe -c "import cadquery"`` → rc 0xC0000374
    （STATUS_HEAP_CORRUPTION）或 0xC0000005（ACCESS_VIOLATION），都在 DLL
    析构期（同一台机器两次探针各命中一次）。在 pytest 进程里 import 它会让
    整轮测试以「3 passed 后 native crash」收场——那不是测试判据，而且会连带
    遮挡同批其他模块的读数。

    因此本模块**不在 pytest 进程里 import cadquery**：先用子进程探针确认
    「import 活得下来、退出也干净」，只有探针 rc=0 才让三条腿跑。探针有牙：
    标准输出必须带 ``cadquery-probe-ok``（证明真的走到了 import 之后），
    否则 ``pytest.fail`` 而不是 skip；只有 rc≠0 才是环境问题（skip，理由
    里带 rc 与 0xC0000374 解释）。

    退役条件：cadquery/OCCT 在 Windows 上退出干净（探针 rc=0）后，这些腿
    自动恢复执行，不需要改本文件。
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("pyvista", reason="pyvista 未安装")

PROBE_OK = "cadquery-probe-ok"
_PROBE_SRC = (
    "import sys; import cadquery; sys.stdout.write(%r); sys.stdout.flush()" % PROBE_OK
)


def _probe():
    """Run the cadquery import probe in a throw-away interpreter."""
    return subprocess.run(
        [sys.executable, "-c", _PROBE_SRC],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )


@pytest.fixture(scope="module", autouse=True)
def _cadquery_environment():
    proc = _probe()
    if PROBE_OK not in (proc.stdout or ""):
        if "ModuleNotFoundError" in (proc.stderr or ""):
            pytest.skip("cadquery 未安装（probe: ModuleNotFoundError）")
        pytest.fail(
            "cadquery probe never reached the import (NO TEETH: this guard would "
            f"silently skip a broken environment); rc={proc.returncode}, "
            f"stderr tail:\n{(proc.stderr or '')[-600:]}"
        )
    if proc.returncode != 0:
        code = proc.returncode & 0xFFFFFFFF
        pytest.skip(
            "cadquery imports but the interpreter dies during teardown on this "
            f"machine (probe rc={code} = 0x{code:08X}, observed both 0xC0000374 "
            "STATUS_HEAP_CORRUPTION and 0xC0000005 ACCESS_VIOLATION); importing "
            "it inside the pytest process crashes the whole lane, so these legs "
            "are skipped here — SKIP is NOT the CAD stack passing"
        )


class TestCADVisualization:
    """cadquery + pyvista 集成。"""

    def test_cadquery_importable(self):
        import cadquery as cq

        assert cq is not None

    def test_pyvista_importable(self):
        import pyvista as pv

        assert pv is not None

    def test_stl_generator_importable(self):
        from LBM.GEO.STL import StlGenerator

        assert StlGenerator is not None
