"""`plot_ax_pyro_fields.py --gif` 的活性门（纯 numpy + matplotlib，零 JIT，默认道）。

这个工具的全部价值在于「动画里看到的差别是物理差别」，所以门只钉三件事，
每件都对应一种会骗过眼睛的失败：

1. **帧数**：GIF 必须真的每个 checkpoint 一帧。渲染循环里少写一帧、或 PIL
   只收了第一张，文件照样能打开、照样"在动"。
2. **共用色标**：跨帧、跨臂必须一把尺子。逐帧自缩放会让"全场都在升温"
   看起来什么都不发生（也反过来：把同一帧在两种标度下渲染成不同颜色）。
   这条用**像素**判，不用内部变量判。
3. **臂必须可比**：两臂网格/场列表不同却并排画，是一张"看起来受控、其实
   没受控"的图——比不画更贵。
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "plot_ax_pyro_fields.py"

CFG = {
    "spaceControl": {"DX": 5e-4, "geometry": [0.016, 0.3]},
    "thermalPropertiesFluid": {"normalize": {"Trange": [300.0, 1300.0]}},
    "thermalPropertiesSolid": {"normalize": {"Trange": [300.0, 1300.0]}},
}


def _tool():
    spec = importlib.util.spec_from_file_location("plot_ax_pyro_fields", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_ckpt(path: pathlib.Path, nr: int, nz: int, t: float,
                gain: float) -> None:
    """A synthetic checkpoint with just the fields build_panels reads."""
    ramp = np.linspace(0.0, 1.0, nr * nz, dtype=np.float32).reshape(nr, nz)
    np.savez(path,
             t=np.array([t], dtype=np.float32),
             rho=np.ones((nr, nz), dtype=np.float32),
             solid=np.zeros((nr, nz), dtype=np.float32),
             drho=np.zeros((nr, nz), dtype=np.float32),
             v=np.zeros((nr, nz, 3), dtype=np.float32),
             TF_S=(ramp * gain).astype(np.float32),
             TS_S=(ramp * gain * 0.5).astype(np.float32))


def _arm(tmp: pathlib.Path, label: str, gains: list[float],
         shape: tuple[int, int] = (20, 40)):
    """20 x 40 cells at DX 5e-4 -> a 10 mm x 20 mm domain, i.e. a 2:1 panel.

    Deliberately close to the real --z-window geometry: a 6 x 40 fixture renders
    a 6.67:1 hairline strip, and the pixel assertions below would then be
    measuring the text margins instead of the field.
    """
    tool = _tool()
    d = tmp / label
    d.mkdir(parents=True, exist_ok=True)
    nr, nz = shape
    for i, g in enumerate(gains):
        _write_ckpt(d / f"step_{i * 7500:07d}.npz", nr, nz, float(i) * 7.5, g)
    paths = sorted(d.glob("step_*.npz"))
    return tool.arm_states(paths, CFG), paths


# ── 1. 帧数 ───────────────────────────────────────────────────────────────
def test_gif_holds_one_frame_per_checkpoint(tmp_path):
    tool = _tool()
    arm, paths = _arm(tmp_path, "ckpt_a", [0.2, 0.5, 1.0])
    out = tmp_path / "a.gif"
    n = tool.draw_gif([("arm a", arm)], out, dpi=90, duration_ms=200,
                      rows=tool.select_rows(arm["keys"], "T_gas"),
                      z_window=None, width_px=600)
    # The denominator has to be read, not assumed: if the loader silently
    # dropped a checkpoint, n == len(paths) would still be self-consistent.
    assert len(paths) == 3, "fixture lost its teeth: 3 checkpoints expected"
    assert n == len(paths)
    with Image.open(out) as im:
        assert im.n_frames == n, f"GIF has {im.n_frames} frames, wrote {n}"
        assert 560 <= im.size[0] <= 640, f"width {im.size[0]} px, asked 600"
        assert out.stat().st_size > 2048, "GIF too small to hold 3 frames"


# ── 2. 共用色标（像素判据）───────────────────────────────────────────────
def test_first_frame_pixels_do_not_rescale_when_a_bigger_arm_arrives(tmp_path):
    """The left panel must look the SAME whether the right arm is mild or 5x hotter.

    The inverse failure (per-frame / per-arm autoscaling) is exactly what an
    animation is supposed to avoid, and it is invisible to any assertion on the
    data: the arrays are unchanged, only the colour mapping moves. So compare
    rendered pixels, with the geometry held fixed by keeping two arms in both
    renders and changing only the second arm's magnitude.
    """
    tool = _tool()
    small, _ = _arm(tmp_path, "ckpt_small", [1.0])
    big, _ = _arm(tmp_path, "ckpt_big", [5.0])
    rows = tool.select_rows(small["keys"], "T_gas")

    def left_panel_lum(second, name):
        out = tmp_path / f"{name}.gif"
        tool.draw_gif([("a", small), ("b", second)], out, dpi=90,
                      duration_ms=200, rows=rows, z_window=None, width_px=600)
        with Image.open(out) as im:
            im.seek(0)
            a = np.asarray(im.convert("L"), dtype=float)
        left = a[:, :a.shape[1] // 2]                 # the left arm only
        data = left[left < 250]                       # drop the white margin
        # A band crop would have to know where the axes are; the mask does not.
        # But the mask must be shown to hold the panel, or the comparison below
        # is a comparison of two empty images.
        assert data.size > 0.15 * left.size, (
            f"only {data.size} of {left.size} left-panel pixels carry data -- "
            f"the render is empty, so any luminance verdict would be vacuous")
        return float(data.mean())

    mild = left_panel_lum(small, "mild")
    hot = left_panel_lum(big, "hot")
    assert mild - hot > 25.0, (
        f"the left panel did not darken when a 5x hotter arm joined the scale "
        f"({mild:.1f} -> {hot:.1f}): the colour scale is being taken per "
        f"frame/per arm, not over every frame of every arm")


# ── 3. 臂必须可比 ─────────────────────────────────────────────────────────
def test_arms_with_different_grids_are_refused(tmp_path):
    tool = _tool()
    a, _ = _arm(tmp_path, "ckpt_a", [1.0, 2.0])
    b, _ = _arm(tmp_path, "ckpt_b", [1.0, 2.0], shape=(8, 40))
    with pytest.raises(SystemExit) as exc:
        tool.compare_arms(a, b, "a", "b")
    assert "shape" in str(exc.value)


def test_arms_with_different_frame_counts_are_refused(tmp_path):
    tool = _tool()
    a, _ = _arm(tmp_path, "ckpt_a", [1.0, 2.0])
    b, _ = _arm(tmp_path, "ckpt_b", [1.0, 2.0, 3.0])
    with pytest.raises(SystemExit) as exc:
        tool.compare_arms(a, b, "a", "b")
    assert "frame count" in str(exc.value)


def test_comparable_arms_pass_silently(tmp_path):
    tool = _tool()
    a, _ = _arm(tmp_path, "ckpt_a", [1.0, 2.0])
    b, _ = _arm(tmp_path, "ckpt_b", [1.0, 2.0])
    tool.compare_arms(a, b, "a", "b")          # no raise


# ── 4. 行选择的默认与拒绝 ─────────────────────────────────────────────────
def test_default_rows_are_the_moving_three_and_unknown_names_raise(tmp_path):
    tool = _tool()
    arm, _ = _arm(tmp_path, "ckpt_a", [1.0, 2.0])
    keys = arm["keys"]
    picked = [keys[i] for i in tool.select_rows(keys, None)]
    assert picked == [k for k in tool.GIF_DEFAULT_ROWS if k in keys]
    assert picked, "the default row set must not be empty on a real arm"
    with pytest.raises(SystemExit) as exc:
        tool.select_rows(keys, "T_nonsense")
    assert "available" in str(exc.value), "a refusal must name what IS available"
