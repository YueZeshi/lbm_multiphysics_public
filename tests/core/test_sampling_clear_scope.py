"""`sampling.clear` 只清采样自己的 CSV，不删目录树。

为什么要有这条门：本族配置把 `sampling.output_dir` 指到 vtk/ckpt/snap 的**公共父目录**。
2026-11-15 实测：`safe_rmtree(output_dir)` 把同父的 `vtk_879` 一起删掉，于是新树的第 0 步
VTK 导出抛 `FileNotFoundError`，同时把 `ckpt_` 一起清掉（丢重启能力）。改成只删 `*.csv`。

两条腿：
① 功能腿——目录里放一个 CSV 和一个「兄弟 sink」文件，清理后 CSV 消失、兄弟文件还在；
② 源码普查——`src/LBM/sampling.py` 不得再引用 `safe_rmtree`（否则整树删除会回潮）。
"""

from __future__ import annotations

from pathlib import Path

from LBM.sampling import _clear_sampling_csv

REPO = Path(__file__).resolve().parents[2]


def test_clear_only_touches_csv_and_keeps_sibling_sinks(tmp_path):
    tree = tmp_path / "T879"
    tree.mkdir()
    (tree / "TS_surface_point.csv").write_text("t (s),TS\n0,300\n", encoding="utf-8")
    (tree / "wood_S_global_integral.csv").write_text("t (s),wood\n0,1\n", encoding="utf-8")
    sibling = tree / "vtk_879"
    sibling.mkdir()
    (sibling / "frame_0.vts").write_text("not empty", encoding="utf-8")
    keep = tree / "ckpt_879"
    keep.mkdir()
    (keep / "step_0000000.npz").write_bytes(b"npz")

    cleared = _clear_sampling_csv(str(tree))

    assert cleared == 2, f"应只删两个 CSV，实际 {cleared}"
    assert not (tree / "TS_surface_point.csv").exists()
    assert not (tree / "wood_S_global_integral.csv").exists()
    assert (sibling / "frame_0.vts").exists(), "兄弟 sink 被删了：整树 rmtree 回潮了"
    assert (keep / "step_0000000.npz").exists(), "checkpoint 被删了：整树 rmtree 回潮了"
    assert tree.is_dir(), "采样目录本身必须保留"


def test_clear_is_inert_on_a_missing_directory(tmp_path):
    """目录不存在时返回 0，不抛异常（首次运行就是这样）。"""
    assert _clear_sampling_csv(str(tmp_path / "nope")) == 0


def test_sampling_module_no_longer_imports_the_tree_wiper():
    src = (REPO / "src/LBM/sampling.py").read_text(encoding="utf-8")
    assert "safe_rmtree" not in src.replace("safe_rmtree(output_dir)", ""), (
        "sampling.py 又引用了整树删除助手：`sampling.output_dir` 常与 vtk/ckpt 同父，"
        "会连带删掉兄弟 sink"
    )
