"""Time stability of the C1-C4 mesh bracket (reporting tool, not a verdict).

Role: read the same four sampler directories the acceptance battery reads, but at a list of
times instead of one, and print how the cross-mesh offsets `3D - ax` move with t.  The
registered verdict stays at t = 150 s (audit 5); this tool answers a different question: a
bracket that closes at 0.8 mm only at the final instant would be a single-time coincidence,
and the mechanism claim ('the 1 mm offset is 3D discretisation, so it flips sign with mesh
refinement') predicts the flip at every time once the particle is warm.

Callers: humans deciding whether C3/C4 mean anything; no production code imports this.

Usage:
    .venv\\Scripts\\python.exe scripts/experiments/acceptance_time_sweep.py \\
        --times 25 50 75 100 125 150

Exit codes: 0 table produced, 2 NO TEETH (no ax row at any time, or fewer than two 3D meshes
with a reading, or the sampler banners disagree with the labels).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import lbm3d_acceptance as acc  # noqa: E402


def _rows_at(legs, t_target):
    """Read every leg at one instant; return (rows, missing)."""
    rows = []
    missing = []
    for label, run_dir, dx in legs:
        row = acc._leg_row(label, run_dir, t_target, dx)
        if row is None:
            missing.append(label)
        else:
            rows.append(row)
    return rows, missing


def _split(rows):
    ax = None
    meshes = []
    for row in rows:
        row["dx_m"] = float(row["dx_m"])
        if row["label"].startswith("ax"):
            ax = row
        else:
            meshes.append(row)
    meshes.sort(key=lambda r: -r["dx_m"])
    return ax, meshes


def _offsets(ax, meshes):
    """d(TS_center) in K and d(X) in percentage points, per 3D leg."""
    out = []
    for row in meshes:
        out.append({
            "label": row["label"],
            "dx_label": row["label"].split(":")[-1],
            "dx_m": float(row["dx_m"]),
            "d_ts": float(row["TS_center"]) - float(ax["TS_center"]),
            "d_x": float(row["X_pct"]) - float(ax["X_pct"]),
            "d_ts_surf": float(row["TS_surface"]) - float(ax["TS_surface"]),
        })
    return out


# A sign flip among 0.001 pp offsets is rounding noise, not the C1 mechanism: both ends must
# clear these floors (0.05 K is 1/40 of the C3 tolerance, 0.01 pp is 1/150 of C4).
FLIP_FLOOR_TS = 0.05
FLIP_FLOOR_X = 0.01


def _flips(offsets, floor_ts=FLIP_FLOOR_TS, floor_x=FLIP_FLOOR_X):
    """Sign flip between the coarsest and finest legs, on each quantity.

    A flip is only reported when *both* ends clear the noise floor: at t = 50 s the two X
    offsets are -0.004 and +0.001 pp, and calling that a sign flip would manufacture the very
    property C1 is about out of rounding noise.  Returns None when the floor is not cleared.
    """
    if len(offsets) < 2:
        return None, None
    lo, hi = offsets[0], offsets[-1]
    flip_ts = None
    if abs(lo["d_ts"]) >= floor_ts and abs(hi["d_ts"]) >= floor_ts:
        flip_ts = lo["d_ts"] * hi["d_ts"] < 0.0
    flip_x = None
    if abs(lo["d_x"]) >= floor_x and abs(hi["d_x"]) >= floor_x:
        flip_x = lo["d_x"] * hi["d_x"] < 0.0
    return flip_ts, flip_x


def _fmt(value, width=8, digits=2):
    return ("%*.*f" % (width, digits, value))


def _tri(flag):
    if flag is None:
        return "floor"
    return "yes" if flag else "no"


def _lbl(offset):
    return offset.get("dx_label") or offset["label"].split(":")[-1]


def _table(records, target_mm=0.8, tol_ts=acc.TOL_TS_CENTER, tol_x=acc.TOL_X_PP):
    """Markdown table plus a per-time verdict on the two bracket properties."""
    lines = []
    lines.append("| t [s] | " + " | ".join("dTS_c(%s) [K]" % _lbl(r) for r in records[0]["offsets"])
                 + " | " + " | ".join("dX(%s) [pp]" % _lbl(r) for r in records[0]["offsets"])
                 + " | 符号翻转 (TS_c / X) | |d| @ 0.8 mm |")
    lines.append("|---" * (2 + 2 * len(records[0]["offsets"]) + 1) + "|")
    for rec in records:
        cells = ["%6.1f" % rec["t"]]
        cells += [_fmt(o["d_ts"]) for o in rec["offsets"]]
        cells += [_fmt(o["d_x"]) for o in rec["offsets"]]
        flip_ts, flip_x = rec["flip_ts"], rec["flip_x"]
        cells.append("%s / %s" % (_tri(flip_ts), _tri(flip_x)))
        near = [o for o in rec["offsets"] if abs(o["dx_m"] - target_mm * 1e-3) <= acc.TARGET_BAND * target_mm * 1e-3]
        if near:
            o = near[0]
            mark = "PASS" if (abs(o["d_ts"]) <= tol_ts and abs(o["d_x"]) <= tol_x) else "FAIL"
            cells.append("%s (dTS %s K, dX %s pp)" % (mark, _fmt(o["d_ts"], 1), _fmt(o["d_x"], 1)))
        else:
            cells.append("no leg near 0.8 mm")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _self_test():
    """Prove the flip and target logic can say both yes and no."""
    good = [
        {"label": "3d:1.0mm", "dx_m": 1.0e-3, "d_ts": 9.5, "d_x": 4.1, "d_ts_surf": 17.0},
        {"label": "3d:0.8mm", "dx_m": 8.0e-4, "d_ts": 0.1, "d_x": 1.1, "d_ts_surf": -2.0},
        {"label": "3d:0.66mm", "dx_m": 6.6e-4, "d_ts": -6.5, "d_x": -0.9, "d_ts_surf": -11.0},
    ]
    flat = [
        {"label": "3d:1.0mm", "dx_m": 1.0e-3, "d_ts": 9.5, "d_x": 4.1, "d_ts_surf": 17.0},
        {"label": "3d:0.8mm", "dx_m": 8.0e-4, "d_ts": 7.0, "d_x": 3.0, "d_ts_surf": 12.0},
        {"label": "3d:0.66mm", "dx_m": 6.6e-4, "d_ts": 3.0, "d_x": 2.0, "d_ts_surf": 5.0},
    ]
    ok = True
    flip_ts, flip_x = _flips(good)
    if not (flip_ts and flip_x):
        print("self-test FAIL: a clear sign flip was not detected")
        ok = False
    flip_ts, flip_x = _flips(flat)
    if flip_ts or flip_x:
        print("self-test FAIL: a monotone ladder without a flip was reported as flipped")
        ok = False
    noise = [
        {"label": "3d:1.0mm", "dx_m": 1.0e-3, "d_ts": 0.02, "d_x": -0.002, "d_ts_surf": 0.0},
        {"label": "3d:0.8mm", "dx_m": 8.0e-4, "d_ts": 0.01, "d_x": -0.001, "d_ts_surf": 0.0},
        {"label": "3d:0.66mm", "dx_m": 6.6e-4, "d_ts": -0.01, "d_x": 0.003, "d_ts_surf": 0.0},
    ]
    flip_ts, flip_x = _flips(noise)
    if flip_ts is not None or flip_x is not None:
        print("self-test FAIL: sub-floor offsets were judged as a flip instead of 'floor'")
        ok = False
    table = _table([{"t": 150.0, "offsets": flat, "flip_ts": False, "flip_x": False}])
    if not any("FAIL" in line for line in table):
        print("self-test FAIL: offsets above tolerance were not marked FAIL")
        ok = False
    table = _table([{"t": 150.0, "offsets": good, "flip_ts": True, "flip_x": True}])
    if not any("PASS" in line for line in table):
        print("self-test FAIL: offsets inside tolerance were not marked PASS")
        ok = False
    print("self-test: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--times", nargs="+", type=float, default=[25.0, 50.0, 75.0, 100.0, 125.0, 150.0])
    ap.add_argument("--leg", action="append", default=None, help="LABEL=DIR, defaults to the t783 battery")
    ap.add_argument("--out-md", default=None, help="write the table here (markdown)")
    ap.add_argument("--title", default="t783 电池的 C3/C4 时间稳定性")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()

    specs = args.leg if args.leg else ["%s=%s" % (label, run_dir) for label, run_dir, _ in acc.DEFAULT_LEGS]
    legs = []
    for spec in specs:
        if "=" not in spec:
            print("NO TEETH: --leg expects LABEL=DIR, got %r" % spec)
            return 2
        label, _, run_dir = spec.partition("=")
        legs.append((label, run_dir, acc._label_dx(label)))
    if acc._mesh_labels(legs) != 0:
        return 2

    records = []
    for t_target in args.times:
        rows, missing = _rows_at(legs, t_target)
        ax, meshes = _split(rows)
        if ax is None or len(meshes) < 2:
            print("SKIP t=%.1f s: %d legs have a reading (ax %s, 3D meshes %d); missing %s"
                  % (t_target, len(rows), "yes" if ax else "no", len(meshes), missing))
            continue
        offsets = _offsets(ax, meshes)
        flip_ts, flip_x = _flips(offsets)
        records.append({"t": t_target, "offsets": offsets, "flip_ts": flip_ts, "flip_x": flip_x,
                        "missing": missing})
    if not records:
        print("NO TEETH: not one time produced an ax plus two 3D meshes")
        return 2

    table = _table(records)
    print("\n".join(table))
    for rec in records:
        if rec["missing"]:
            print("note: t=%.1f s is missing %s" % (rec["t"], " , ".join(rec["missing"])))
    if args.out_md:
        out = REPO / args.out_md
        out.parent.mkdir(parents=True, exist_ok=True)
        body = ["# " + args.title, ""]
        body.append("由 `scripts/experiments/acceptance_time_sweep.py` 生成（只读采样 CSV）。判据本身仍钉在 "
                    "t = 150 s；本表只回答「括号是不是只在终点成立」。")
        body.append("")
        body.extend(table)
        body.append("")
        body.append("读法：d 是 `3D - ax`；`符号翻转` 列要求最粗与最细两条腿在两个量上都异号。")
        out.write_text("\n".join(body) + "\n", encoding="utf-8", newline="")
        print("wrote " + str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
