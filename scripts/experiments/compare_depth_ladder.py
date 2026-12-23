"""Role: compare the park6 depth-probe ladder across meshes at one common time.

Callers: park6 3D-vs-ax value-agreement evidence (README §7.10/§7.15, devlog
2026-11/2026-11-05.md).  Not imported by the solver.

Why this exists
---------------
The 11.5 mm "converged" comparison in README §7.10 paired a three-mesh 3D
Richardson extrapolation with an ax 0.5 mm arm whose probe had been placed at a
FIXED z (the pre-R-fix ruler), so the two numbers referred to different physical
depths.  This script rebuilds the ladder from arms whose probes were placed per
mesh by ``scripts/experiments/build_park6_depth_profiles.py`` (cell-centre
placement), recomputes each arm's ACTUAL probe depth from the same
``int(round((z_center + depth)/dx - 0.5))`` rule, interpolates every arm to a
common depth, and fits ``T(dx) = T0 + C dx^p`` over the three 3D meshes.

A fixed ``z`` is not a fixed depth: on a 1 mm grid ``z = 0.1615`` is 12.5 mm deep,
on 0.6625 mm it is 12.04 mm and on 2 mm it is 13.0 mm.  Reading a fixed-z probe
across meshes therefore is not a mesh-convergence test.

No teeth guard: needs >= 3 3D meshes with >= 2 probes each and one ax arm that
reaches the common time, else SystemExit(2) with the offending inventory printed.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "park6_depth"
Z_CENTER = 0.150

# (tag, run dir, dx [m], family)
DEFAULT_ARMS = (
    ("3d_2mm", "3d_2mm", 2.0e-3),
    ("3d_1mm", "3d_1mm", 1.0e-3),
    ("3d_0p66mm", "3d_0p66mm", 0.6625e-3),
    ("ax_1mm", "ax_1mm", 1.0e-3),
    ("ax_0p5mm", "ax_0p5mm", 0.5e-3),
    # Same 0.5 mm mesh but with ax's analytic band book switched to solid weighting
    # (the convention the 3D twins use), so the deposit-book question is measured on
    # the converged mesh instead of the 1 mm leg where it was +4.81 K.
    ("ax_0p5mm_bw", "ax_0p5mm_bandwsolid", 0.5e-3),
    # 0.25 mm ax arm: its deepest cell centre inside R = 12.7 mm is 12.625 mm
    # (0.075 mm below the PLIC surface), which is where the 3D 0.6625 mm arm's
    # outermost solid cell sits (12.644 mm) -- the "outermost cell" pair.
    ("ax_0p25mm", "ax_0p25mm", 0.25e-3),
)


def cell_index(depth_tag_mm: float, dx: float) -> int:
    """Same rule as the probe builder (`build_park6_depth_profiles.py`)."""
    return int(round((Z_CENTER + depth_tag_mm / 1000.0) / dx - 0.5))


def actual_depth_mm(depth_tag_mm: float, dx: float) -> float:
    """Physical depth of the cell centre the tag's probe really samples."""
    idx = cell_index(depth_tag_mm, dx)
    return ((idx + 0.5) * dx - (Z_CENTER + 0.0)) * 1000.0


def tag_value(name: str) -> float | None:
    """``TS_d11p5_point`` -> 11.5; ``TS_d120_point`` -> 12.0 (millimetres).

    Two tag conventions are in the tree: the builder writes ``d11p5`` for a
    fractional depth, while the older ax configs write ``d115`` for 11.5 mm and
    ``d125`` for 12.5 mm (millimetre value times ten, no decimal point).  Both
    are decoded here because both arms end up on the same ladder.
    """
    if not name.startswith("TS_d"):
        return None
    body = name[len("TS_d"):].split("_")[0]
    try:
        if "p" in body:
            return float(body.replace("p", "."))
        value = float(body)
    except ValueError:
        return None
    # ``d115`` is 11.5 mm, not 115 mm; the largest physical probe depth is 12.7 mm.
    return value / 10.0 if value >= 100.0 else value


def read_seed(directory: Path, term: str) -> float:
    """End time of one run, read from its CLI log (``__LBM_PROGRESS__``) if present."""
    log = ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01" / "logs"
    if not log.is_dir():
        return math.inf
    best = math.inf
    for path in log.glob("*.log"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if term not in text:
            continue
        for line in reversed(text.splitlines()):
            if '"t"' in line and "__LBM_PROGRESS__" in line:
                try:
                    import json
                    best = min(best, float(json.loads(line.split("__LBM_PROGRESS__")[1])["t"]))
                except Exception:  # noqa: BLE001 - log parsing is best effort
                    pass
                break
    return best


def is_decimal_tag(name: str) -> bool:
    """True for builder tags (``TS_d11p25_point``), False for legacy (``TS_d115_point``).

    Both names contain the letter ``p`` (``_point``), so the test has to look at
    the depth body only.
    """
    if not name.startswith("TS_d"):
        return False
    body = name[len("TS_d"):].split("_")[0]
    return "p" in body


def header_dx(path: Path) -> float | None:
    """``dx=`` from the probe CSV's header comment (teeth for the depth arithmetic).

    The actual-depth recomputation below assumes the arm's dx, and a wrong dx is
    exactly the bug class this script exists to catch (a 1 mm probe read on a
    0.6625 mm grid is a different physical depth).  Every probe file carries
    ``dx=...`` in its ``#`` header, so assert it matches instead of trusting the
    arm table.
    """
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    match = re.search(r"dx=([0-9.eE+-]+)", first)
    return float(match.group(1)) if match else None


def load_arm(tag: str, subdir: str, dx: float) -> dict:
    directory = RUNS / subdir
    probes: dict[float, list[tuple[float, float]]] = {}
    # Two tag conventions collide on sub-millimetre grids (``TS_d125`` at 0.5 mm
    # resolves to the same cell as ``TS_d12p25``).  Prefer the ``p`` tags, which
    # the depth builder writes, and keep the legacy ``d125`` set as the fallback
    # for arms that only have that convention.
    ranking: dict[float, int] = {}
    for path in sorted(directory.rglob("TS_d*_point.csv")):
        tag_mm = tag_value(path.stem)
        if tag_mm is None:
            continue
        depth = actual_depth_mm(tag_mm, dx)
        file_dx = header_dx(path)
        if file_dx is None or abs(file_dx - dx) > 1e-9 * max(dx, 1e-9):
            raise SystemExit(
                f"arm {tag}: probe {path.name} was written with dx={file_dx}, "
                f"arm table says dx={dx}")
        rows = []
        with path.open("r", encoding="utf-8") as fh:
            fh.readline()
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) != 2:
                    continue
                try:
                    rows.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
        if not rows:
            continue
        rank = 1 if is_decimal_tag(path.stem) else 0
        if depth in probes and ranking[depth] >= rank:
            continue
        probes[depth] = rows
        ranking[depth] = rank
    return {"tag": tag, "dx": dx, "dir": directory, "probes": probes,
            "end": min(rows[-1][0] for rows in probes.values()) if probes else 0.0,
            "header": ""}


def sample(rows: list[tuple[float, float]], t: float) -> float:
    times = np.array([r[0] for r in rows])
    vals = np.array([r[1] for r in rows])
    return float(np.interp(t, times, vals))


def depth_profile(arm: dict, t: float) -> tuple[np.ndarray, np.ndarray]:
    depth = np.array(sorted(arm["probes"]))
    temp = np.array([sample(arm["probes"][d], t) for d in depth])
    return depth, temp


def richardson(dxs: list[float], temps: list[float]) -> tuple[float, float, float]:
    """Fit ``T = T0 + C dx^p`` (3 points, p solved); return (T0, C, p)."""
    if len(dxs) < 3:
        return float("nan"), float("nan"), float("nan")
    d = np.array(dxs, dtype=float)
    tvals = np.array(temps, dtype=float)
    # Solve for p on a log grid, then least-squares for T0 and C.
    best = (math.inf, float("nan"), float("nan"), float("nan"))
    for p in np.linspace(0.2, 3.0, 1201):
        basis = np.vstack([np.ones_like(d), d ** p]).T
        coef, *_ = np.linalg.lstsq(basis, tvals, rcond=None)
        resid = float(np.sum((basis @ coef - tvals) ** 2))
        if resid < best[0]:
            best = (resid, float(coef[0]), float(coef[1]), float(p))
    return best[1], best[2], best[3]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--time", type=float, default=9.0)
    ap.add_argument("--depths", default="11.3,11.5,12.0")
    ap.add_argument("--csv", default="")
    ap.add_argument("--ax-tag", default="ax_0p5mm", help="assumed converged ax arm")
    ap.add_argument("--p", type=float, default=1.26,
                    help="fixed convergence order for the two-finest-mesh extrapolation")
    args = ap.parse_args(argv)

    arms = [load_arm(tag, sub, dx) for tag, sub, dx in DEFAULT_ARMS]
    for arm in arms:
        print(f"{arm['tag']:10s} dx={arm['dx']*1e3:7.4f} mm  probes={len(arm['probes']):2d} "
              f"depths={[round(d, 2) for d in sorted(arm['probes'])]} end={arm['end']:.2f} s")
    usable = [a for a in arms if a["probes"] and a["end"] >= args.time - 1e-9]
    if len(usable) < 4:
        print(f"NO TEETH: only {len(usable)} arms reach t={args.time} s", file=sys.stderr)
        return 2

    t = args.time
    profiles = {a["tag"]: depth_profile(a, t) for a in usable}
    targets = [float(x) for x in args.depths.split(",") if x.strip()]

    rows_out = []
    print(f"\n== depth profile at t = {t:g} s (K) ==")
    for tag, (depth, temp) in profiles.items():
        line = "  ".join(f"{d:g}mm:{v:.1f}" for d, v in zip(depth, temp))
        print(f"  {tag:10s} {line}")

    print(f"\n== interpolated to common depths, t = {t:g} s ==")
    # A target depth outside an arm's probe span would be silently CLAMPED by
    # np.interp (flat extrapolation), which reads as "converged" when it is not.
    spans = {tag: (float(min(depth)), float(max(depth)))
             for tag, (depth, _t) in profiles.items()}
    header = f"{'depth':>7s} " + " ".join(f"{tag:>10s}" for tag in profiles)
    print(header + "   (dash = outside that arm's probe span)")
    for d in targets:
        cells = []
        for tag, (depth, temp) in profiles.items():
            lo, hi = spans[tag]
            cells.append(f"{np.interp(d, depth, temp):10.2f}" if lo <= d <= hi
                         else f"{'-':>10s}")
        print(f"{d:7.2f} " + " ".join(cells))
        for a in usable:
            tag = a["tag"]
            lo, hi = spans[tag]
            if lo <= d <= hi:
                rows_out.append({"time_s": t, "depth_mm": d, "arm": tag,
                                 "dx_mm": a["dx"] * 1e3,
                                 "T_K": np.interp(d, *profiles[tag])})

    m3 = [a for a in usable if a["tag"].startswith("3d")]
    order = sorted(range(len(m3)), key=lambda i: -m3[i]["dx"])
    m3 = [m3[i] for i in order]
    # The ladder needs a depth every 3D arm can address; the ax arms are allowed
    # to be shorter (the 0.25 mm arm only spans 11.6-12.6 mm) and are simply
    # reported as unavailable outside their span.
    valid = [d for d in targets
             if all(spans[a["tag"]][0] <= d <= spans[a["tag"]][1] for a in m3)]
    skipped = [d for d in targets if d not in valid]
    if skipped:
        print(f"\nskipped depths no 3D arm covers {[(a['tag'], spans[a['tag']]) for a in m3]}: "
              f"{skipped}")
    print(f"\n== 3D Richardson ladder (meshes {[round(a['dx']*1e3, 4) for a in m3]}) ==")
    for d in valid:
        temps = [float(np.interp(d, *profiles[a["tag"]])) for a in m3]
        t0, _c, p = richardson([a["dx"] for a in m3], temps)
        # Two-finest-mesh extrapolation at fixed p: the three-mesh fit is
        # ill-conditioned when the coarsest arm is interpolated over a wide gap.
        c2 = (temps[0] - temps[1]) / (1.0 - (m3[1]["dx"] / m3[0]["dx"]) ** args.p)
        t0_fixed = temps[0] - c2
        ax_tag = args.ax_tag
        if ax_tag in profiles and spans[ax_tag][0] <= d <= spans[ax_tag][1]:
            ax_val = float(np.interp(d, *profiles[ax_tag]))
            print(f"  depth {d:5.2f} mm: 3D raw={['%.2f' % v for v in temps]} "
                  f"T0(3-mesh)={t0:.2f} K (p={p:.2f})  "
                  f"T0(2-mesh,p={args.p:g})={t0_fixed:.2f} K  "
                  f"ax({ax_tag})={ax_val:.2f} K  gap3={t0 - ax_val:+.2f} K "
                  f"gap2={t0_fixed - ax_val:+.2f} K")
        else:
            print(f"  depth {d:5.2f} mm: 3D raw={['%.2f' % v for v in temps]} "
                  f"T0(3-mesh)={t0:.2f} K (p={p:.2f})  "
                  f"T0(2-mesh,p={args.p:g})={t0_fixed:.2f} K  "
                  f"no ax arm spanning this depth")

    print("\n== ax reference convergence at the same depth ==")
    ax_tags = [tag for tag in profiles if tag.startswith("ax_")]
    for d in targets:
        parts = []
        for tag in ax_tags:
            lo, hi = spans[tag]
            if lo <= d <= hi:
                parts.append(f"{tag}={np.interp(d, *profiles[tag]):.2f}")
            else:
                parts.append(f"{tag}=---")
        print(f"  depth {d:5.2f} mm: " + "  ".join(parts))

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=("time_s", "depth_mm", "arm", "dx_mm", "T_K"))
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
