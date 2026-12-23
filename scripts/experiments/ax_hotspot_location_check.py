"""Where is the hot spot, and does the centre probe miss it?

The campaign reads "the centre hot spot" from a point probe at location [0.0, 0.15].
On ax the first CELL sits at r = dx/2 (the axis is a face), so that probe samples row 0,
not r = 0 -- and a maximum that sits off-axis, or in a shell, would be understated.

This instrument answers the question from the fields instead of from probes.  For each
level it loads the checkpoint frame nearest that leg's centre-probe peak time, converts
TS_S to kelvin with the config's Trange, and reports

  * the campaign's reading (row 0 on the equator),
  * the true maximum over FULL cells (solid >= 0.54, the config's own "full cell" bar --
    its probe note deliberately avoids "heavily cut cells (false hot spot risk)"),
  * the maximum over ALL solid cells together with the solid fraction there, so a sliver
    cell with almost no heat capacity can be told apart from a physical hot spot.

`solid` is the checkpoint's solid volume fraction: 0.6 = fully covered cell at the
config's 0.4 porosity, and it is 0 exactly where the cell holds no particle.

Usage
    .venv/Scripts/python.exe scripts/experiments/ax_hotspot_location_check.py
    .venv/Scripts/python.exe scripts/experiments/ax_hotspot_location_check.py --levels 633,688

ASCII output for the GBK console.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Leg directories follow tscan_data's SAMPLING_ROOT so an archived family can be read in
# place (set LBM_SAMPLING_ROOT) rather than copied back into the repository root.
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from tscan_data import SAMPLING_ROOT  # noqa: E402

LEVELS = (633, 688, 736, 783, 831, 879)
STEMS = {"m3": "_paperprop", "park5": "_park5", "park6": "_park6",
         "park6comsol": "_park6comsol"}
DEFAULT_ORDER = ("park5", "m3", "park6")
FULL_SOLID = 0.54  # 0.9 * 0.6, the bar used by the config's own probe note
AXIAL_EXTENT = 0.3  # m, the axial domain of this family
DEFAULT_TRANGE = (250.0, 2300.0)


def leg_dir(level: int, stem: str) -> Path | None:
    for name in (f"sampling_ofcp_T{level}{stem}", f"sampling_ofcp_T{level}{stem}_radfix"):
        d = SAMPLING_ROOT / name
        if (d / "TS_center_point.csv").is_file():
            return d
    return None


def ckpt_dir(level: int, stem: str) -> Path | None:
    for name in (f"ckpt_ofcp_T{level}{stem}", f"ckpt_ofcp_T{level}{stem}_radfix"):
        d = SAMPLING_ROOT / name
        if d.is_dir() and any(d.glob("step_*.npz")):
            return d
    return None


def cfg_trange(level: int, stem: str) -> tuple[float, float]:
    """Read thermalPropertiesSolid.normalize.Trange from the leg's config (text scan).

    Always from the repository's `configs/`, never from SAMPLING_ROOT: an archived leg
    carries its own outputs but not its config, and Trange is a property of the case
    rather than of the run.
    """
    for name in (f"ax_ofcp_T{level}{stem}.yaml", f"ax_ofcp_T{level}{stem}_radfix.yaml"):
        p = ROOT / "configs" / name
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(
            r"thermalPropertiesSolid:.*?Trange:\s*\n\s*-\s*([0-9.eE+-]+)\s*\n\s*-\s*([0-9.eE+-]+)",
            txt,
            re.S,
        )
        if m:
            return float(m.group(1)), float(m.group(2))
    return DEFAULT_TRANGE


def peak_time(path: Path) -> float:
    t: list[float] = []
    temp: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        try:
            t.append(float(parts[0]))
            temp.append(float(parts[1]))
        except (ValueError, IndexError):
            continue
    if not temp:
        return 0.0
    return t[max(range(len(temp)), key=lambda i: temp[i])]


def nearest_frame(d: Path, t_want: float) -> Path:
    """Frame nearest `t_want` seconds.  dt is DERIVED from a frame's own `t` field so a
    different timestep cannot silently select the wrong frame (step numbers are steps,
    not frames: 10000 steps at dt = 5e-3 s is 50 s, not 50 steps)."""
    frames = sorted(d.glob("step_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    ref = frames[-1]
    step = int(ref.stem.split("_")[1])
    t_ref = float(np.load(ref)["t"])
    dt = t_ref / step if step else 5e-3
    target = int(round(t_want / dt))
    return min(frames, key=lambda p: abs(int(p.stem.split("_")[1]) - target))


def report(level: int, scheme: str, stem: str) -> None:
    ld, cd = leg_dir(level, stem), ckpt_dir(level, stem)
    if ld is None or cd is None:
        print(f"{scheme:<6} {level:>5}   (leg or checkpoint absent)")
        return
    probe_t = peak_time(ld / "TS_center_point.csv")
    frame = nearest_frame(cd, probe_t)
    data = np.load(frame)
    ts = np.asarray(data["TS_S"])
    solid = np.asarray(data["solid"])
    if ts.ndim == 1:
        ts = ts.reshape(solid.shape)
    t_lo, t_hi = cfg_trange(level, stem)
    kelvin = t_lo + ts * (t_hi - t_lo)
    nz = ts.shape[1]
    dx = AXIAL_EXTENT / nz
    j_eq = int(0.15 / dx)

    centre = kelvin[0, j_eq]
    full = np.where(solid >= FULL_SOLID, kelvin, -np.inf)
    i_f, j_f = np.unravel_index(int(np.argmax(full)), full.shape)
    v_full = full[i_f, j_f]
    any_mask = np.where(solid > 0.0, kelvin, -np.inf)
    i_a, j_a = np.unravel_index(int(np.argmax(any_mask)), any_mask.shape)
    v_any = any_mask[i_a, j_a]
    r_f, z_f = (i_f + 0.5) * dx * 1e3, (j_f + 0.5) * dx * 1e3
    r_a, z_a = (i_a + 0.5) * dx * 1e3, (j_a + 0.5) * dx * 1e3
    on_axis = "yes" if r_f <= 1.5 * dx * 1e3 else "no"
    print(
        f"{scheme:<6} {level:>5}  {float(data['t']):6.0f}s  probe {centre - level:+7.3f}  "
        f"full {v_full - level:+7.3f} @({r_f:4.1f},{z_f:5.1f})  axis={on_axis:<3}  "
        f"any {v_any - level:+7.3f} @({r_a:4.1f},{z_a:5.1f}) solid={solid[i_a, j_a]:.3f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--levels", default="", help="comma-separated, e.g. 633,688")
    ap.add_argument(
        "--scheme",
        default="",
        help="comma-separated families in print order, e.g. m3,park5,park6 "
        f"(available: {','.join(STEMS)}; default: {','.join(DEFAULT_ORDER)})",
    )
    args = ap.parse_args()
    want = [int(x) for x in args.levels.split(",") if x.strip()] or list(LEVELS)
    order = tuple(x.strip() for x in args.scheme.split(",") if x.strip()) or DEFAULT_ORDER
    for s in order:
        if s not in STEMS:
            ap.error(f"unknown scheme {s!r}; have {sorted(STEMS)}")

    print("scheme  T[K]  frame  TS-bath [K]:  probe=row0   full=max(solid>=0.54)   "
          "any=max(any solid cell)")
    print("-" * 108)
    for scheme in order:
        stem = STEMS[scheme]
        for level in want:
            report(level, scheme, stem)
        print()
    print("probe  = the campaign's centre reading (row 0 on the equator, r = dx/2).")
    print("full   = true maximum restricted to fully-solid cells -- the like-for-like")
    print("         comparison with the probe.")
    print("any    = maximum over every cell holding particle, with its solid fraction;")
    print("         a small fraction means a sliver cell whose tiny heat capacity can")
    print("         fabricate a hot spot (the config's own probe note warns about this).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
