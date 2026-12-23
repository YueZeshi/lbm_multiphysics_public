"""Role:
    Render masked temperature fields (gas and solid) through time and as a GIF, plus a case snapshot.
Callers:
    manual only -- `.venv/bin/python scripts/experiments/park6_temperature_gif.py --run ... --out ...`.

Standard used here: only cells that physically carry the field are coloured (solid cells for
the solid temperature, all cells for the gas temperature), invalid regions are grey, and the
colour band is fixed over all frames so the evolution is comparable frame to frame.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

BAD = (0.55, 0.55, 0.55, 1.0)
T_REF, T_SCALE = 200.0, 1000.0


def _checkpoints(run: Path) -> list[Path]:
    pat = re.compile(r"^step_(\d+)\.npz$")
    files = [p for p in (run / "checkpoints").iterdir() if pat.match(p.name)]
    return sorted(files, key=lambda p: int(pat.match(p.name).group(1)))


def _fields(path: Path):
    z = np.load(path)
    solid = z["solid"][:, :, 0]
    gas = T_REF + z["TF_S"][:, :, 0] * T_SCALE
    so = T_REF + z["TS_S"][:, :, 0] * T_SCALE
    return solid, np.where(solid < 1.0, gas, np.nan), np.where(solid > 0.0, so, np.nan)


def _cmap(name):
    cm = plt.get_cmap(name).copy(); cm.set_bad(BAD); return cm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--dx", type=float, default=5e-5)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--skip-gif", action="store_true")
    a = ap.parse_args()
    run = a.run.resolve(); out = a.out.resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    files = _checkpoints(run)
    if not files: raise ValueError(f"no checkpoints under {run}")
    stride = max(1, len(files) // a.frames)
    chosen = files[::stride][: a.frames]
    loaded = []
    vmin_g = vmin_s = np.inf; vmax_g = vmax_s = -np.inf
    for path in chosen:
        solid, gas, so = _fields(path)
        step = int(re.findall(r"(\d+)", path.stem)[0])
        loaded.append((step, solid, gas, so))
        vmin_g = min(vmin_g, np.nanmin(gas)); vmax_g = max(vmax_g, np.nanmax(gas))
        if np.isfinite(so).any():
            vmin_s = min(vmin_s, np.nanmin(so)); vmax_s = max(vmax_s, np.nanmax(so))
    nx, ny = loaded[0][1].shape
    ext = [0, nx * a.dx * 1e3, 0, ny * a.dx * 1e3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), constrained_layout=True)
    ims = []
    for idx, (step, solid, gas, so) in enumerate(loaded):
        axes[0].clear(); axes[1].clear()
        axes[0].imshow(gas.T, origin="lower", extent=ext, cmap=_cmap("inferno"), vmin=vmin_g, vmax=vmax_g)
        axes[1].imshow(so.T, origin="lower", extent=ext, cmap=_cmap("inferno"), vmin=vmin_s, vmax=vmax_s)
        axes[0].set(title=f"gas T [K] · band {vmin_g:.1f}-{vmax_g:.1f}", xlabel="x [mm]", ylabel="y [mm]")
        axes[1].set(title=f"solid T [K] · solid cells only", xlabel="x [mm]", ylabel="y [mm]")
        fig.suptitle(f"{run.name} · step {step} · t={step * a.dx * 1e3 / 1e3:.1f} s", fontsize=10)
        if not a.skip_gif:
            buf = out.with_name("_frame.png")
            fig.savefig(buf, dpi=80)
            if idx == 0:
                frames = []
            from PIL import Image
            frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    if not a.skip_gif:
        from PIL import Image
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0)
        out.with_name("_frame.png").unlink(missing_ok=True)
    plt.close(fig)
    print(json.dumps({"gif": None if a.skip_gif else str(out), "frames": len(loaded),
                      "t_range_s": [loaded[0][0] * 5e-5, loaded[-1][0] * 5e-5],
                      "gas_band_K": [float(vmin_g), float(vmax_g)], "solid_band_K": [float(vmin_s), float(vmax_s)]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
