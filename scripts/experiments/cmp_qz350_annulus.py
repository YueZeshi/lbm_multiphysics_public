"""Compare the archived 1 mm-wall leg with the new 24 mm (annulus-filled) leg.

Both legs are the same physics and the same BCs (wall ramp 300 -> 1000 K at
280 K/s, inlet velocity ramp 0 -> 1 mm/s), 5000 steps = 2.5 s, DX=0.5 mm:

  base_1mm    configs/ax_qz350_full_physics.yaml   cone = 1 mm quartz shell,
              no solidInterfaceBC  ->  gas fills the annulus, TF diffuses
              straight through the shell (the "phantom gas" defect)
  ifc_24mm    configs/ax_qz350_ifc.yaml            cone box thickened to 24 mm
              so everything outside the wall line is solid quartz,
              solidInterfaceBC = wall + flux:auto + solidTemperature:wallBC

What it prints:
  * solid census (how many cells are solid now vs before),
  * cone temperature (TS inside solid>=1) -> should now sit ON the wall ramp,
  * bed radial TS profile at z=190 mm -> the check that filling the annulus
    did not perturb the bed,
  * throat / outlet gas temperature,
  * species inventory.
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DX = 5e-4
V_REF, V_SCALE = 300.0, 1000.0     # both TF and TS: Trange [300, 1300]
LEGS = [
    ("1 mm 壁 + off（归档行为）", "runs/qz350_base_1mm/full_snap_0005000.npz",
     "C0"),
    ("24 mm 环隙固相 + wall+flux+盖章", "runs/qz350_ifc_annulus/full_snap_0005000.npz",
     "C3"),
]
OUT = "scripts/experiments/qz350_annulus_cmp.png"


def phys(a):
    return V_REF + np.asarray(a, dtype=np.float64) * V_SCALE


def load(path):
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {
        "t": float(d["t_phys"]),
        "solid": np.asarray(d["solid"], dtype=np.float64),
        "TF": phys(d["TF"]),
        "TS": phys(d["TS"]),
        "sp": {k[3:]: np.asarray(d[k], dtype=np.float64)
               for k in d.files if k.startswith("sp_")},
    }


def main():
    data = [(name, load(path), col) for name, path, col in LEGS]
    data = [(n, d, c) for n, d, c in data if d is not None]
    if not data:
        raise SystemExit("no snapshots found -- run the two legs first")

    print("=" * 78)
    print(f"{'':32s}" + "".join(f"{n:>26s}" for n, _, _ in data))
    print("=" * 78)

    def row(label, fn, fmt="{:>26.4g}"):
        cells = []
        for _, d, _ in data:
            try:
                cells.append(fmt.format(fn(d)))
            except Exception as exc:            # noqa: BLE001 - diagnostic table
                cells.append(f"{type(exc).__name__:>26s}")
        print(f"{label:32s}" + "".join(cells))

    row("t [s]", lambda d: d["t"], "{:>26.2f}")
    row("solid>=1 cells", lambda d: int((d["solid"] >= 1.0).sum()), "{:>26d}")
    row("solid 0<x<1 cells",
        lambda d: int(((d["solid"] > 0) & (d["solid"] < 1)).sum()), "{:>26d}")

    # ---- cone temperature (solid>=1) ----
    row("TS 锥/环隙 mean [K]", lambda d: d["TS"][d["solid"] >= 1.0].mean(), "{:>26.1f}")
    row("TS 锥/环隙 max [K]", lambda d: d["TS"][d["solid"] >= 1.0].max(), "{:>26.1f}")
    row("TF 锥/环隙（幽灵气相）mean [K]",
        lambda d: d["TF"][d["solid"] >= 1.0].mean(), "{:>26.1f}")

    # ---- bed: solid 0<x<1 at z=190 mm ----
    def bed(d):
        j = int(190e-3 / DX)
        m = (d["solid"][:, j] > 0) & (d["solid"][:, j] < 1)
        return d["TS"][m, j]
    row("床 TS mean [K]  (z=190mm)", lambda d: bed(d).mean(), "{:>26.1f}")
    row("床 TS max  [K]  (z=190mm)", lambda d: bed(d).max(), "{:>26.1f}")
    row("床 TF mean [K]  (z=190mm)",
        lambda d: (lambda j: d["TF"][
            (d["solid"][:, j] > 0) & (d["solid"][:, j] < 1), j].mean())(
                int(190e-3 / DX)), "{:>26.1f}")

    # ---- throat / outlet gas ----
    def throat(d):
        j = int(300e-3 / DX)
        m = d["solid"][:, j] < 0.01
        return d["TF"][m, j]
    row("喉部气相 TF mean [K] (z=300)", lambda d: throat(d).mean(), "{:>26.1f}")
    row("喉部气相 TF max  [K] (z=300)", lambda d: throat(d).max(), "{:>26.1f}")

    def outlet(d):
        sl = slice(int(340e-3 / DX), int(349e-3 / DX))
        m = d["solid"][:, sl] < 0.01
        return d["TF"][:, sl][m]
    row("出口气相 TF mean [K]", lambda d: outlet(d).mean(), "{:>26.1f}")

    row("wood 总量", lambda d: d["sp"].get("wood", np.zeros(1)).sum(), "{:>26.4e}")
    row("tar 总量", lambda d: d["sp"].get("tar", np.zeros(1)).sum(), "{:>26.4e}")
    row("char 总量", lambda d: d["sp"].get("char", np.zeros(1)).sum(), "{:>26.4e}")

    # ---- figure ----
    # TF 只画气相格：solid>=1 内部的 TF_S 是 TS_S 的镜像（`wall` 臂的副产品，
    # 只为诊断/取界面温差），画出来会让"锥外环隙已经全是固体"这件事又变成
    # 一片彩色 —— 用户的原话就是"不想看到区域外面的气相"。
    nrow, ncol = len(data), 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.5, 3.5 * nrow), squeeze=False)
    for r, (name, d, _) in enumerate(data):
        nr, nz = d["solid"].shape
        ext = [0, nz * DX * 1e3, 0, nr * DX * 1e3]
        zz = (np.arange(nz) + 0.5) * DX * 1e3
        rr = (np.arange(nr) + 0.5) * DX * 1e3
        tf_gas = np.where(d["solid"] < 1.0, d["TF"], np.nan)
        for c, (arr, ttl, cmap, vmin, vmax) in enumerate([
            (tf_gas, "TF 气相 [K]（固相不画）", "inferno", 300, 1000),
            (d["TS"], "TS 固相 [K]", "inferno", 300, 1000),
            (d["solid"], "solid 掩膜", "Greys", 0, 1),
        ]):
            ax = axes[r][c]
            im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap,
                           aspect="auto", vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            ax.contour(zz, rr, d["solid"], levels=[0.5], colors="c", linewidths=0.4)
            ax.set_title(f"{ttl}   |   {name}", fontsize=9)
            ax.set_xlabel("z (mm)")
            ax.set_ylabel("r (mm)")
            ax.set_xlim(0, ext[1])
            ax.set_ylim(0, ext[3])
            ax.set_facecolor("#d9d9d9")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("350mm 算例：1mm 薄壁（气可穿壁） vs 24mm 环隙固相（壁+面通量+固相盖章）"
                 "   t=2.5s  wall=1000K   |   灰色 = 无气相（固体）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT, dpi=130)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
