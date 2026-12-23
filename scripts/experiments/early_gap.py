"""§8.53 discriminator: the outer-shell gap as a function of time over the first seconds.

Role:
    Reads the 1 s checkpoints of the 10 s early twins (`runs/park6_early/T879_{ax,3d}`) and prints
    the outer-shell mean temperature on both sides plus the difference at every checkpoint, so the
    pre-registered question ("is the gap already there at t = 1 s, or does it appear later?") can be
    answered without a new probe per checkpoint. Reuses the caliper code from
    `probe_shell_temperature.py` (one implementation).

Callers:
    operator after the early twins have run; the §8.53 criterion is evaluated from its table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_shell_temperature import (  # noqa: E402
    _load,
    _radius_3d,
    _radius_ax,
    _shell_mean,
)

ROOT = Path(__file__).resolve().parents[2]
DT = 2.5e-3  # s, both twins declare DT: 0.0025
TRANGE = (250.0, 2300.0)  # normalize.Trange, both twins


def _step(tree: Path, index: int) -> Path:
    """Resolve ``step_<index>.npz`` whether it sits in the tree root or in ``ckpt/``."""
    name = f"step_{index:07d}.npz"
    for candidate in (tree / name, tree / "ckpt" / name):
        if candidate.exists():
            return candidate
    found = sorted(tree.rglob(name))
    if found:
        return found[0]
    raise SystemExit(f"NO TEETH: {name} not found under {tree}")


def _geometry(tree: Path, axisym: bool, r_shell: float):
    solid0 = _load(_step(tree, 0), "solid")
    radius, weight, _ = (_radius_ax if axisym else _radius_3d)(solid0, 1.0e-3)
    return solid0, radius, weight


def _band_mean(tree: Path, name: str, axisym: bool, geom, r_shell: float) -> float | None:
    for candidate in (tree / name, tree / "ckpt" / name):
        if candidate.exists():
            path = candidate
            break
    else:
        return None
    try:
        ts = np.asarray(_load(path, "TS_S"), dtype=np.float64)
    except KeyError:
        return None
    solid0, radius, weight = geom
    try:
        band_t, _, _ = _shell_mean(ts, solid0, radius, weight, *TRANGE, r_shell)
    except SystemExit:
        return None
    return band_t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/park6_early")
    ap.add_argument("--tag", default="T879", help="leg tag, the trees are <root>/<tag>_{ax,3d}")
    ap.add_argument("--ax-dir", default=None, help="override the ax tree (takes precedence over --tag)")
    ap.add_argument("--3d-dir", dest="three_d_dir", default=None, help="override the 3D tree")
    ap.add_argument("--band-mm", type=float, default=11.2)
    args = ap.parse_args(argv)

    root = Path(args.root) if Path(args.root).is_absolute() else (ROOT / args.root)
    ax_tree = Path(args.ax_dir) if args.ax_dir else root / f"{args.tag}_ax"
    td_tree = Path(args.three_d_dir) if args.three_d_dir else root / f"{args.tag}_3d"
    for tree in (ax_tree, td_tree):
        if not tree.is_dir():
            print(f"NO TEETH: {tree} is not a directory", file=sys.stderr)
            return 2

    r_shell = args.band_mm * 1.0e-3
    ax_geom = _geometry(ax_tree, True, r_shell)
    td_geom = _geometry(td_tree, False, r_shell)

    names = sorted(ax_tree.rglob("step_*.npz"))
    names = [p for p in names if ".tmp." not in p.name]
    if len(names) < 2:
        print(f"NO TEETH: {ax_tree} holds {len(names)} checkpoint(s)", file=sys.stderr)
        return 2

    print(f"## outer-shell mean T, band r >= {args.band_mm:.2f} mm (t=0 mask)")
    print("| t [s] | ax [K] | 3D [K] | d (3D-ax) [K] |")
    print("|---|---|---|---|")
    compared = 0
    for step in names:
        index = int(step.stem.split("_")[-1])
        t_phys = index * DT
        ax_t = _band_mean(ax_tree, f"step_{index:07d}.npz", True, ax_geom, r_shell)
        td_t = _band_mean(td_tree, f"step_{index:07d}.npz", False, td_geom, r_shell)
        ax_s = "--" if ax_t is None else f"{ax_t:.2f}"
        td_s = "--" if td_t is None else f"{td_t:.2f}"
        if ax_t is None or td_t is None:
            print(f"| {t_phys:.2f} | {ax_s} | {td_s} | n/a (missing) |")
            continue
        print(f"| {t_phys:.2f} | {ax_s} | {td_s} | {td_t - ax_t:+.2f} |")
        compared += 1
    if compared == 0:
        print("NO TEETH: no checkpoint had both sides", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
