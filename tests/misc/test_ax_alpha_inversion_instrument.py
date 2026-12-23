"""反演仪器自身的回归：已知 α 必须被恢复，采样表头行必须被丢弃。

`ax_ts_alpha_inversion.py` 是 §5(e) 的结案判据（把「剖面过平」归约成一个
免标定、免求解器的标量），所以它比被测对象更需要钉住：
1. 正演→反演的恢复偏差（曾用 26 点固定对数栅格，量化到 ±11 % ⇒ 把两个
   不同物理量的「栅格重合」误读成「逐位相同」；改粗扫+细化后此路已封，回归即钉这条）；
2. ax 采样 CSV 的 `# 注释 + 表头` 双首行解析（`skip_header` 先于 `comments` 生效的坑）。
纯 Python/numpy，无 Taichi、无 JIT。
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "ax_ts_alpha_inversion", ROOT / "scripts" / "experiments" / "ax_ts_alpha_inversion.py")
inv = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = inv
_spec.loader.exec_module(inv)

SCAN = np.logspace(np.log10(0.6e-7), np.log10(9.0e-7), 13)
T_END = 40.0                     # 短窗口 = 纯导热段（反应源 <1 %），单跑 ~1 s
T_GRID = np.arange(0.0, T_END + 1e-9, 1.0)


def _driving(t):
    """非单调 Dirichlet 边界历史（炉温爬升后小幅回落）——比常数边界更接近真实腿。"""
    return 305.0 + 380.0 * np.sin(np.pi * t / (2 * T_END)) ** 2


def test_inversion_recovers_known_alpha():
    """两靶一参的过约束拟合必须把注入的 α 拿回来（±3 %）。"""
    surf = _driving(T_GRID)
    for a_true in (1.2e-7, 4.5e-7):
        c, mid = inv.solve(a_true, T_GRID, surf, T_GRID)
        syn = {"t": T_GRID, "surf": surf, "center": c, "mid": mid}
        best = inv.fit_alpha(syn, T_END, SCAN)
        # 无噪声合成数据的残差只来自 α 的细化栅格半宽（±2.3 %），但它按 K 计、随 α 线性
        # 放大（4.5e-7 腿 0.47 K vs 1.2e-7 腿 0.06 K），所以门写成相对驱动幅度：
        # 真实腿 RMS 是 2-4 K，这条只钉「正演/反演管线自洽 + 无系统性偏差」，不当精度门。
        scale = float(surf.max() - 305.0)
        assert best["rms"] / scale < 3e-3, (a_true, best)
        assert abs(best["alpha"] / a_true - 1) < 0.03, (a_true, best)


def test_scan_grid_is_not_the_answer():
    """细化后 α_best 不应落在粗栅格点上（否则等于没细化 = 量化伪影回归）。"""
    surf = _driving(T_GRID)
    a_true = 2.6e-7                      # 刻意取粗栅格两邻点之间
    c, mid = inv.solve(a_true, T_GRID, surf, T_GRID)
    best = inv.fit_alpha({"t": T_GRID, "surf": surf, "center": c, "mid": mid}, T_END, SCAN)
    assert np.min(np.abs(best["alpha"] / SCAN - 1)) > 1e-3, (best["alpha"], SCAN)
    assert abs(best["alpha"] / a_true - 1) < 0.03, (a_true, best)


def test_read_pair_drops_comment_and_header_rows(tmp_path):
    tmp_path.joinpath("Ts_probe_point.csv").write_text(
        "# probe at r=12.2 mm\n"
        "t (s),Ts_r12_2mm (K)\n"
        "0.0,305.0\n"
        "1.0,312.5\n",
        encoding="utf-8", newline="\n")
    t, v = inv.read_pair(tmp_path / "Ts_probe_point.csv")
    assert np.array_equal(t, np.array([0.0, 1.0]))
    assert np.array_equal(v, np.array([305.0, 312.5]))
