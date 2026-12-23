"""Compare the lbm3D park6 six-temperature twins against the ax park6 campaign.

Role: post-processing / evidence generator for the 3D-vs-ax pyrolysis comparison.
Callers: manual (scripts/experiments/run_park6_3d_campaign.py writes the runs).

Reads the archived ax sampling CSV tree (``runs/park6_ofaligned_2026-10-29``)
and the 3D twin tree (``runs/park6_3d_2026-11-01``), both produced by the
``sampling`` block of the corresponding yaml, and writes:

* ``out_dir/park6_3d_vs_ax_summary.csv``  — one row per temperature,
* ``out_dir/park6_3d_vs_ax_curves_T{T}.csv`` — aligned X(t)/T(t) samples,
* ``out_dir/park6_3d_vs_ax_report.md`` — human-readable comparison.

Mass accounting: both campaigns store ``<species>_S_global_integral`` as total
species mass [kg] (ax already carries the 2*pi*r weighting, 3D the dx^3 volume
weighting), so the two are directly comparable.  Conversions are defined as

    X(t) = 1 - (m_wood + m_intermediate + m_char)(t) / m_wood(0)

i.e. the TGA mass loss the ax campaign reports.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TEMPS = (633, 688, 736, 783, 831, 879)
SPECIES_TOTALS = {
    "wood": "wood_S_global_integral.csv",
    "intermediate": "intermediate_S_global_integral.csv",
    "char": "char_S_global_integral.csv",
    "tar": "tar_S_global_integral.csv",
    "syngas": "syngas_S_global_integral.csv",
}
POINTS = {
    "TS_center": "TS_center_point.csv",
    "TF_center": "TF_center_point.csv",
    "TS_surface": "TS_surface_point.csv",
    "TF_surface": "TF_surface_point.csv",
}
COMPARE_TIMES = (50.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0)


def read_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a sampling CSV (``#`` header line, then ``t,value``).

    Some archived campaign legs were interrupted mid-write and carry NUL holes;
    strip them and keep the parseable rows so a corrupt leg is reported rather
    than aborting the whole comparison.
    """
    text = path.read_bytes().decode("utf-8", errors="replace").replace("\x00", "")
    t: list[float] = []
    v: list[float] = []
    for row in csv.reader(text.splitlines()):
        if not row or row[0].startswith("#") or row[0].startswith("t "):
            continue
        try:
            t.append(float(row[0]))
            v.append(float(row[1]))
        except (ValueError, IndexError):
            continue
    return np.asarray(t), np.asarray(v)


def find_dir(root: Path, temp: int, tag: str) -> Path:
    candidates = [root / f"park6_T{temp}_{tag}", root / f"park6_T{temp}"]
    for cand in candidates:
        if (cand / f"T{temp}").is_dir():
            return cand / f"T{temp}"
        if cand.is_dir():
            return cand
    return candidates[0] / f"T{temp}"


def pick_ax_leg(roots: list[Path], temp: int) -> tuple[Path, dict[str, np.ndarray]]:
    """Pick the ax leg with the most usable samples across the candidate roots.

    ``park6_ofaligned_2026-10-29`` T736 was interrupted mid-write (NUL holes), so
    the same leg exists again under the rerun roots; prefer the longer history.
    """
    best: tuple[Path, dict[str, np.ndarray]] | None = None
    best_n = -1
    for root in roots:
        directory = find_dir(root, temp, "park6")
        if not (directory / "wood_S_global_integral.csv").is_file():
            continue
        leg = load_leg(directory)
        n = int(np.isfinite(leg["wood"]).sum()) if "wood" in leg else 0
        if n > best_n:
            best = (directory, leg)
            best_n = n
    if best is None:
        return find_dir(roots[0], temp, "park6"), {}
    return best


def load_leg(directory: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, fname in {**SPECIES_TOTALS, **POINTS}.items():
        path = directory / fname
        if not path.is_file():
            continue
        t, v = read_csv(path)
        out[name] = v
        out.setdefault("t", t)
        if np.any(~np.isfinite(v)):
            print(f"  ! non-finite values in {path}")
    return out


def interp(leg: dict[str, np.ndarray], key: str, times: np.ndarray) -> np.ndarray:
    if key not in leg:
        return np.full(times.shape, np.nan)
    return np.interp(times, leg["t"], leg[key], left=np.nan, right=np.nan)


def conversion(leg: dict[str, np.ndarray]) -> np.ndarray:
    m0 = leg["wood"][0]
    solid = leg["wood"] + leg.get("intermediate", 0.0) + leg.get("char", 0.0)
    return 1.0 - solid / m0


def time_to(leg: dict[str, np.ndarray], level: float) -> float:
    x = conversion(leg)
    idx = np.nonzero(x >= level)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(leg["t"][0])
    x0, x1 = x[i - 1], x[i]
    t0, t1 = leg["t"][i - 1], leg["t"][i]
    if x1 == x0:
        return float(t1)
    return float(t0 + (level - x0) * (t1 - t0) / (x1 - x0))


def truncate(leg: dict[str, np.ndarray], end: float) -> dict[str, np.ndarray]:
    """Keep only samples with t <= end (the common comparison window)."""
    if "t" not in leg or leg["t"].size == 0:
        return leg
    keep = leg["t"] <= end + 1e-9
    if not keep.any():
        return {}
    n = leg["t"].size
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in leg.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ax-root",
        action="append",
        dest="ax_roots",
        help="archived ax campaign root; repeat for fallbacks (default: ofaligned, "
        "then rerun/lead trees)",
    )
    ap.add_argument("--d3-root", default="runs/park6_3d_2026-11-01")
    ap.add_argument("--ax-tag", default="park6")
    ap.add_argument("--d3-tag", default="3d")
    ap.add_argument("--out-dir", default="tests/docs/experiments/park6_3d_2026-11-01")
    ap.add_argument(
        "--end",
        type=float,
        default=None,
        help="compare only t <= END (the 3D campaign window); default: per-leg end",
    )
    args = ap.parse_args()

    ax_roots = [
        REPO / r
        for r in (
            args.ax_roots
            or [
                "runs/park6_ofaligned_2026-10-29",
                "runs/park6_rerun_2026-10-31",
                "runs/park6_lead_2026-10-30",
            ]
        )
    ]
    d3_root = REPO / args.d3_root
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for temp in TEMPS:
        ax_dir, ax = pick_ax_leg(ax_roots, temp)
        d3_dir = find_dir(d3_root, temp, args.d3_tag)
        d3 = load_leg(d3_dir)
        if "t" not in ax or "t" not in d3:
            print(f"T{temp}: missing data (ax={ax_dir.is_dir()}, 3d={d3_dir.is_dir()})")
            continue
        if args.end is not None:
            ax = truncate(ax, args.end)
            d3 = truncate(d3, args.end)
        if "t" not in ax or "t" not in d3:
            print(f"T{temp}: no samples inside the requested window")
            continue
        common_end = min(float(ax["t"][-1]), float(d3["t"][-1]))
        row: dict[str, object] = {
            "T_K": temp,
            "ax_dir": str(ax_dir.relative_to(REPO)),
            "ax_t_end": float(ax["t"][-1]),
            "d3_t_end": float(d3["t"][-1]),
            "common_end": common_end,
        }
        for name, leg in (("ax", ax), ("d3", d3)):
            row[f"{name}_X_end"] = float(np.interp(common_end, leg["t"], conversion(leg)))
            row[f"{name}_t50"] = time_to(leg, 0.5)
            row[f"{name}_m0"] = float(leg["wood"][0])
            row[f"{name}_TS_center_end"] = float(interp(leg, "TS_center", np.array([common_end]))[0])
            row[f"{name}_TF_center_end"] = float(interp(leg, "TF_center", np.array([common_end]))[0])
            row[f"{name}_TS_surface_end"] = float(interp(leg, "TS_surface", np.array([common_end]))[0])
            if "TS_center" in leg:
                row[f"{name}_TS_center_max"] = float(np.nanmax(leg["TS_center"]))
        for t_cmp in COMPARE_TIMES:
            if t_cmp > common_end:
                continue
            for name, leg in (("ax", ax), ("d3", d3)):
                row[f"{name}_X@{int(t_cmp)}s"] = float(
                    np.interp(t_cmp, leg["t"], conversion(leg))
                )
                row[f"{name}_TSc@{int(t_cmp)}s"] = float(interp(leg, "TS_center", np.array([t_cmp]))[0])
        rows.append(row)

        # aligned curves
        times = np.unique(np.concatenate([ax["t"], d3["t"]]))
        times = times[times <= common_end]
        curve = out_dir / f"park6_3d_vs_ax_curves_T{temp}.csv"
        header = ["t_s"]
        for name, leg in (("ax", ax), ("d3", d3)):
            header += [f"{name}_X", f"{name}_TS_center", f"{name}_TF_center", f"{name}_TS_surface"]
        cols = [times]
        for _name, leg in (("ax", ax), ("d3", d3)):
            cols.append(np.interp(times, leg["t"], conversion(leg)))
            cols.append(interp(leg, "TS_center", times))
            cols.append(interp(leg, "TF_center", times))
            cols.append(interp(leg, "TS_surface", times))
        mat = np.column_stack(cols)
        np.savetxt(
            curve,
            mat,
            delimiter=",",
            header=",".join(header),
            comments="",
            fmt="%.6e",
        )
        print(f"T{temp}: wrote {curve.relative_to(REPO)}")

    if not rows:
        raise SystemExit("no legs found — refusing to write an empty report")

    # Rows only carry the @t columns up to the common window of that leg, so a
    # partial run set gives heterogeneous keys; the union keeps the file valid.
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    summary = out_dir / "park6_3d_vs_ax_summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"wrote {summary.relative_to(REPO)}")

    lines = [
        "# lbm3D park6 twins vs ax park6 campaign",
        "",
        "Generated by `scripts/experiments/compare_3d_vs_ax_park6.py`.",
        "ax roots (priority order): "
        + ", ".join(f"`{r.relative_to(REPO)}`" for r in ax_roots)
        + f" · 3D root: `{args.d3_root}`",
        "",
        "X(t) = 1 - (m_wood + m_intermediate + m_char)(t) / m_wood(0).",
        "",
        f"比较窗口：两腿都截断到 min(各自末端, --end={args.end})；表内 X/TS 都是窗口末端的值。",
        "",
        "| T [K] | 窗口 [s] | X_ax [%] | X_3d [%] | ΔX [pp] | TS_c ax [K] | TS_c 3d [K] | ΔTS_c [K] | TS_s ax [K] | TS_s 3d [K] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        def f(key: str) -> str:
            val = row.get(key)
            if isinstance(val, float) and np.isfinite(val):
                return f"{val:.4g}"
            return "n/a"

        def pct(key: str) -> str:
            val = row.get(key)
            if isinstance(val, float) and np.isfinite(val):
                return f"{100.0 * val:.4g}"
            return "n/a"

        ax_x, d3_x = row.get("ax_X_end", np.nan), row.get("d3_X_end", np.nan)
        d_x = 100.0 * (d3_x - ax_x)
        d_ts = row.get("d3_TS_center_end", np.nan) - row.get("ax_TS_center_end", np.nan)
        lines.append(
            f"| {row['T_K']} | {f('common_end')} | {pct('ax_X_end')} | {pct('d3_X_end')} | {d_x:+.4g} | "
            f"{f('ax_TS_center_end')} | {f('d3_TS_center_end')} | {d_ts:+.4g} | "
            f"{f('ax_TS_surface_end')} | {f('d3_TS_surface_end')} |"
        )
    report = out_dir / "park6_3d_vs_ax_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
