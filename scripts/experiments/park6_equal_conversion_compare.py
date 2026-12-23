"""Role: compare the ax and 3D park6 legs at EQUAL conversion instead of equal time.

Callers: manual only -- `.venv/Scripts/python.exe scripts/experiments/park6_equal_conversion_compare.py`.
Reads the sampled CSVs under `runs/park6_six` and `runs/park6_long`, writes
`tests/docs/experiments/park6_3d_2026-11-01/equal_conversion_<window>s.md`.  Nothing here
is imported by tests.

Why: the two legs ignite at different clocks (3D 9-14 s earlier), so a fixed-time table
samples the ignition pulse at different phases and cannot separate "wrong kinetics" from
"different clock".  Here each leg is interpolated onto a common conversion grid and the
surface/centre temperatures are compared at matched `X`, which removes the clock.  The
same pair read at the ax clock (`dTs@same-t`) is kept side by side as the control.
"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"

TEMPS150 = [633, 688, 736, 783, 831, 879]
TEMPS300 = [783, 879]


def _read(run_dir, name):
    hits = sorted(Path(run_dir).rglob(name + ".csv"))
    if not hits:
        return None
    # two header lines: "#,LBM simulation: ..." then "t (s),<column>"
    data = np.genfromtxt(hits[0], delimiter=",", skip_header=2)
    return data[:, 0], data[:, 1]


def _leg(dirs, window):
    wood = None
    for d in dirs:
        if d.is_dir():
            wood = _read(d, "wood_S_global_integral")
            if wood is not None:
                break
    if wood is None:
        return None
    m0 = wood[1][0]
    if not np.isfinite(m0) or m0 <= 0.0:
        return None
    x = np.maximum.accumulate(1.0 - wood[1] / m0)
    keep = wood[0] <= window + 1e-9
    out = {"t": wood[0][keep], "X": x[keep]}
    for key in ("TS_surface", "TS_center"):
        arr = _read(d, key + "_point")
        if arr is not None:
            out[key] = arr[1][keep]
    out["dir"] = d
    return out


def _t_at(leg, x):
    if x > leg["X"][-1]:
        return None
    return float(np.interp(x, leg["X"], leg["t"]))


def _at(leg, key, t):
    if key not in leg:
        return float("nan")
    return float(np.interp(t, leg["t"], leg[key]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=150.0)
    ap.add_argument("--grid", default=None)
    args = ap.parse_args()
    window = args.window
    temps = TEMPS150 if window <= 150 else TEMPS300
    if args.grid:
        grid = [float(v) for v in args.grid.split(",")]
    elif window <= 150:
        grid = [0.01, 0.02, 0.05, 0.10]
    else:
        grid = [0.05, 0.10, 0.20, 0.40, 0.60]

    rows = []
    for temp in temps:
        short = RUNS / ("park6_six" if window <= 150 else "park6_long")
        tag = "150" if window <= 150 else "300"
        ax = _leg([short / ("T%d_ax%s" % (temp, tag))], window)
        d3 = _leg(
            [short / ("T%d_3d%s" % (temp, tag)),
             RUNS / "park6_long" / ("T%d_3d300" % temp)],
            window,
        )
        if ax is None or d3 is None:
            print("T%d: missing leg (ax=%s 3d=%s)" % (temp, ax is not None, d3 is not None))
            continue
        for x in grid:
            t_ax = _t_at(ax, x)
            t_3d = _t_at(d3, x)
            if t_ax is None or t_3d is None:
                continue
            row = {
                "T": temp, "X": x, "t_ax": t_ax, "t_3d": t_3d, "dt": t_3d - t_ax,
                "TSs_ax": _at(ax, "TS_surface", t_ax),
                "TSs_3d": _at(d3, "TS_surface", t_3d),
                "TSs_3d_same": _at(d3, "TS_surface", t_ax),
                "TSc_ax": _at(ax, "TS_center", t_ax),
                "TSc_3d": _at(d3, "TS_center", t_3d),
            }
            row["dTs"] = row["TSs_3d"] - row["TSs_ax"]
            row["dTc"] = row["TSc_3d"] - row["TSc_ax"]
            row["dTs_same"] = row["TSs_3d_same"] - row["TSs_ax"]
            rows.append(row)

    hdr = ("| T_wall [K] | X | t_ax [s] | t_3d [s] | dt [s] | TS_surf ax | TS_surf 3D | dTs [K] | "
           "TS_surf 3D@t_ax | dTs@same-t [K] | TS_ctr ax | TS_ctr 3D | dTc [K] |")
    body = [hdr, "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        body.append(
            "| %d | %.2f | %.2f | %.2f | %+.2f | %.2f | %.2f | **%+.2f** | %.2f | %+.2f | %.2f | %.2f | %+.2f |"
            % (r["T"], r["X"], r["t_ax"], r["t_3d"], r["dt"], r["TSs_ax"], r["TSs_3d"],
               r["dTs"], r["TSs_3d_same"], r["dTs_same"], r["TSc_ax"], r["TSc_3d"], r["dTc"]))
    text = "\n".join(body)
    print(text)
    if rows:
        dts = np.array([r["dTs"] for r in rows])
        same = np.array([r["dTs_same"] for r in rows])
        print("")
        print("max |dTs| at equal X = %.2f K ; same-t control = %.2f K" % (np.abs(dts).max(), np.abs(same).max()))
        print("mean dTs at equal X = %+.2f K (n=%d)" % (dts.mean(), len(dts)))
        print("mean dt = %+.2f s" % np.mean([r["dt"] for r in rows]))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("equal_conversion_%ds.md" % int(window))
    head = ["# park6 %d s legs: comparison at equal conversion" % int(window), "",
            "Generated by `scripts/experiments/park6_equal_conversion_compare.py` "
            "(window %.0f s, grid %s)." % (window, grid),
            "",
            "Each leg is interpolated onto the time at which it reaches its own `X`; "
            "`dTs@same-t` is the same pair read at the ax clock, i.e. what a fixed-time "
            "table reports.", ""]
    path.write_text("\n".join(head) + text + "\n", encoding="utf-8")
    print("")
    print("wrote %s" % path)


if __name__ == "__main__":
    main()
