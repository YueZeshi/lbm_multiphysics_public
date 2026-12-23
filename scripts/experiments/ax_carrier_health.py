"""Carrier health of an ax leg, read from its checkpoints.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_carrier_health.py <ckpt_dir> [ckpt_dir ...]
        [--config <cfg.yaml>]

Why: the weakly-compressible lattice density is the ONLY pressure carrier on this
path (`basic.pressureEvolution` publishes p_abs and rho_g, but the ledger slope is
~6e-3 Pa per unit lattice density, so the published pressure cannot see the
excursion -- see docs/devlog//.md e--6).  Carrier
health therefore has to be read from `rho` (lattice density) in the checkpoints,
not from the pressure readout.

The physical temperature is the affine Trange map of the config:
    T = Trange[0] + (Trange[1]-Trange[0]) * S
which is the same map the kernel uses (src/LBM/LBM_ax/_core.py).

Every row prints the raw numbers it read, so each row can be refuted.
"""
import argparse
import pathlib
import sys

import numpy as np
import yaml

# R08: the Windows console is GBK; never raise on an unencodable character.
sys.stdout.reconfigure(errors="replace")


def trange_map(cfg_path: pathlib.Path):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    band = None
    for path in (("thermalPropertiesFluid", "normalize", "Trange"),
                 ("thermalPropertiesSolid", "normalize", "Trange"),
                 ("normalize", "Trange")):
        node = cfg
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
            if node is None:
                break
        if node:
            band = node
            break
    if not band:
        return 0.0, 1.0, "(no normalize.Trange in the config -> raw S, not physical T)"
    lo, hi = float(band[0]), float(band[1])
    return lo, hi - lo, f"T = {lo} + {hi - lo} * S   (normalize.Trange = {band})"


def report(ckpt_dir: pathlib.Path, v_ref: float, v_scale: float, note: str):
    """Print the per-checkpoint carrier table; return the (t, rho_max) series."""
    files = sorted(ckpt_dir.glob("*.npz"))
    print("=" * 104)
    print(f"CARRIER HEALTH  {ckpt_dir.as_posix()}   ({len(files)} checkpoints)")
    print(f"  {note}")
    print(f"{'ckpt':<22}{'t [s]':>10}{'rho min':>12}{'rho max':>12}{'rho mean':>12}"
          f"{'max|v|':>12}{'max T_f [K]':>14}{'max T_s [K]':>14}")
    print("-" * 104)
    peak_rho = (-float("inf"), float("nan"))   # (value, t)
    peak_v = -float("inf")
    last = None
    series = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        rho = np.asarray(z["rho"], dtype=float)
        v = np.asarray(z["v"], dtype=float)
        tf = np.asarray(z["TF_S"], dtype=float)
        ts = np.asarray(z["TS_S"], dtype=float)
        t = float(np.asarray(z["t"]).ravel()[0]) if "t" in z.files else float("nan")
        vmax = float(np.sqrt((v ** 2).sum(axis=-1)).max())
        tmax_f = float((v_ref + v_scale * tf).max())
        tmax_s = float((v_ref + v_scale * ts).max())
        print(f"{f.name:<22}{t:>10.1f}{rho.min():>12.6f}{rho.max():>12.6f}{rho.mean():>12.6f}"
              f"{vmax:>12.6f}{tmax_f:>14.4f}{tmax_s:>14.4f}")
        if rho.max() > peak_rho[0]:
            peak_rho = (float(rho.max()), t)
        peak_v = max(peak_v, vmax)
        last = (t, float(rho.max()), vmax, tmax_s)
        series.append((t, float(rho.max()), vmax, tmax_s))
    print("-" * 104)
    print(f"SUMMARY  peak_rho_lat = {peak_rho[0]:.6f} @ t = {peak_rho[1]:.1f} s "
          f"(= {100.0 * (peak_rho[0] - 1.0):+.1f} % vs the reference 1.0)   "
          f"max|v| = {peak_v:.6f}   rho_end = {last[1]:.6f} @ t = {last[0]:.1f} s   "
          f"max T_s end = {last[3]:.1f} K")
    print()
    return series


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", help="checkpoint directories")
    ap.add_argument("--config", default=None,
                    help="config that defines normalize.Trange (for the physical temperature)")
    ap.add_argument("--label", action="append", default=None,
                    help="legend label per directory (repeatable)")
    ap.add_argument("--plot", default=None,
                    help="write a carrier-saturation figure (peak rho_lat vs t) to this PNG")
    args = ap.parse_args()
    v_ref, v_scale, note = (0.0, 1.0, "（未给 --config ⇒ 温度不换算）")
    if args.config:
        v_ref, v_scale, note = trange_map(pathlib.Path(args.config))
    labels = args.label or []
    series = []
    for i, d in enumerate(args.dirs):
        p = pathlib.Path(d)
        if not p.is_dir():
            print(f"MISSING {p}")
            continue
        label = labels[i] if i < len(labels) else p.as_posix()
        rows = report(p, v_ref, v_scale, note)
        series.append((label, rows))
    if args.plot:
        plot_carrier(series, pathlib.Path(args.plot))
    return 0


def plot_carrier(series, out: pathlib.Path) -> None:
    """Draw the carrier excursion (peak lattice density) against time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for label, rows in series:
        ts = [r[0] for r in rows]
        rs = [r[1] for r in rows]
        ax.plot(ts, rs, marker="o", ms=3, label=label)
    ax.axhline(1.0, color="k", lw=0.8, ls="--", label="rho_lat = 1 (reference)")
    ax.axhline(1.01, color="tab:green", lw=0.8, ls=":", label="+1 % (weakly-compressible band)")
    ax.axhline(1.10, color="tab:orange", lw=0.8, ls=":", label="+10 %")
    ax.set_xlabel("t [s]", fontsize=9)
    ax.set_ylabel("peak rho_lat (lattice)", fontsize=9)
    ax.set_title("Carrier saturation: the weakly-compressible density is the only pressure carrier",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"[carrier] wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    raise SystemExit(main())
