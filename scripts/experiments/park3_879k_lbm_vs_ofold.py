"""879 K park3: LBM vs the CORRECT OpenFOAM ax (old snapshot) vs experiment.

The WSL-live OFAX was found inaccurate; the authoritative benchmark is the old
snapshot in `.wt_integ_20261023/data/reference/park_macro_tga/879K/ofax`.
This script compares one LBM leg against that correct OF run and the experiment.

Reads
  LBM : runs/sampling_ax_T879_<leg>/{wood,intermediate,char}_S_global_integral.csv
        + runs/ckpt_ax_T879_<leg>/step_*.npz  (mass-weighted + equator probes)
  OF  : .wt_integ_20261023/.../879K/ofax/{mass_yields,temperature_probes_1s}.csv
  exp : //wsl$/.../879K/experiment/{massdrop_879K_column,temperature_park}.csv

Usage
-----
    ./.venv/Scripts/python.exe scripts/experiments/park3_879k_lbm_vs_ofold.py \
        --leg ofp_sc_b2 \
        --sampling runs/sampling_ax_T879_ofp_sc_b2 \
        --ckpt runs/ckpt_ax_T879_ofp_sc_b2 \
        --out _tmp/figs_879/lbm_vs_ofold_879k.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OFOLD = Path(".wt_integ_20261023/data/reference/park_macro_tga/879K/ofax")
WSL_EXP = Path("//wsl$/Ubuntu2204/home/yzs/dev/benchmarks/park_macroTGA_benchmark/879K/experiment")
DX = 1.0e-3


def _read_csv(path: Path) -> list[list[float]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append([float(v) for v in line.split(",")])
            except ValueError:
                continue
    return rows


def read_of_old() -> dict[str, np.ndarray]:
    a = np.array(_read_csv(OFOLD / "mass_yields.csv"), dtype=float)
    b = np.array(_read_csv(OFOLD / "temperature_probes_1s.csv"), dtype=float)
    return {
        "t": a[:, 0],
        "X": 100.0 * (1.0 - a[:, 5]),
        "Ts_avg": a[:, 10],
        "probe_t": b[:, 0],
        "Ts_center": b[:, 4],
        "Ts_mid": b[:, 5],
        "Ts_surface": b[:, 6],
    }


def read_exp() -> dict[str, np.ndarray]:
    a = np.array(_read_csv(WSL_EXP / "massdrop_879K_column.csv"), dtype=float)
    b = np.array(_read_csv(WSL_EXP / "temperature_park.csv"), dtype=float)
    return {
        "t_X": a[:, 0],
        "X": 100.0 * (1.0 - a[:, 1]),
        "t_T": b[:, 0],
        "Ts_surface": b[:, 1],
        "Ts_center": b[:, 2],
    }


def read_lbm_sampling(d: Path) -> dict[str, np.ndarray]:
    def series(name: str) -> tuple[np.ndarray, np.ndarray]:
        rows = _read_csv(d / f"{name}.csv")
        a = np.array(rows, dtype=float)
        return a[:, 0], a[:, 1]

    t, wood = series("wood_S_global_integral")
    _, inter = series("intermediate_S_global_integral")
    _, char = series("char_S_global_integral")
    m0 = wood[0] + inter[0] + char[0]
    out = {"t": t, "X": 100.0 * (1.0 - (wood + inter + char) / m0)}
    for key, fname in (("TS_center", "TS_center_point"), ("TS_surface", "TS_surface_point")):
        if (d / f"{fname}.csv").exists():
            tt, vv = series(fname)
            out[key] = (tt, vv)
    return out


def read_lbm_ckpt(d: Path, ts_range: tuple[float, float]) -> dict[str, np.ndarray]:
    files = sorted(d.glob("step_*.npz"))
    if not files:
        raise SystemExit(f"no checkpoint frames under {d}")
    dt_step = 2.5e-3
    lo, hi = ts_range
    ts, tmw, tmax, eq_mid, eq_surf = [], [], [], [], []
    for f in files:
        z = np.load(f)
        rhos = np.asarray(z["rhos"], dtype=np.float64)
        TS = lo + np.asarray(z["TS_S"], dtype=np.float64) * (hi - lo)
        nr, nz = rhos.shape
        radius = (np.arange(nr, dtype=np.float64) + 0.5) * DX
        vol = (2.0 * np.pi * radius[:, None] * DX * DX) * np.ones((nr, nz))
        m = rhos * vol
        sel = rhos > 1.0
        ts.append(int(f.stem.split("_")[1]) * dt_step)
        tmw.append(float((m[sel] * TS[sel]).sum() / m[sel].sum()))
        tmax.append(float(TS[sel].max()))
        eq_mid.append(float(TS[6, 150]))
        eq_surf.append(float(TS[12, 150]))
    return {
        "t": np.array(ts),
        "Ts_mw": np.array(tmw),
        "Ts_max": np.array(tmax),
        "Ts_eq_mid": np.array(eq_mid),
        "Ts_eq_surf": np.array(eq_surf),
    }


def at(t: np.ndarray, y: np.ndarray, tq: float) -> float:
    if t.size == 0:
        return float("nan")
    return float(np.interp(tq, t, y))


def te(t: np.ndarray, X: np.ndarray, level: float) -> float:
    idx = np.nonzero(X >= level)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    if i == 0:
        return float(t[0])
    t0, t1, y0, y1 = t[i - 1], t[i], X[i - 1], X[i]
    return float(t0 + (level - y0) / (y1 - y0) * (t1 - t0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default="ofp_sc_b2")
    ap.add_argument("--sampling", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("_tmp/figs_879/lbm_vs_ofold_879k.png"))
    ap.add_argument("--ts-range", default="250,2300")
    args = ap.parse_args()
    lo_hi = tuple(float(v) for v in args.ts_range.split(","))

    lbm = read_lbm_sampling(args.sampling)
    ck = read_lbm_ckpt(args.ckpt, lo_hi)
    of = read_of_old()
    exp = read_exp()

    e_lbm = (te(lbm["t"], lbm["X"], 10), te(lbm["t"], lbm["X"], 50), te(lbm["t"], lbm["X"], 75))
    e_of = (te(of["t"], of["X"], 10), te(of["t"], of["X"], 50), te(of["t"], of["X"], 75))
    e_exp = (te(exp["t_X"], exp["X"], 10), te(exp["t_X"], exp["X"], 50), te(exp["t_X"], exp["X"], 75))

    print(f"{'':16s} {'te10':>7} {'te50':>7} {'te75':>7} {'X@200':>7} {'X_end':>7}  t_end")
    for nm, t, X in (("LBM " + args.leg, lbm["t"], lbm["X"]),
                     ("OF old (correct)", of["t"], of["X"]),
                     ("experiment", exp["t_X"], exp["X"])):
        print(f"{nm:16s} {te(t,X,10):7.1f} {te(t,X,50):7.1f} {te(t,X,75):7.1f} "
              f"{at(t,X,200):7.1f} {X[-1]:7.1f}  {t[-1]:.0f}")

    C_LBM, C_OF, C_EXP = "tab:blue", "tab:green", "k"

    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # (1) conversion
    a = ax[0][0]
    a.plot(exp["t_X"], exp["X"], "-", color=C_EXP, lw=2.6, label="experiment")
    a.plot(of["t"], of["X"], "-", color=C_OF, lw=2.4, label="OF ax (old snapshot, correct)")
    a.plot(lbm["t"], lbm["X"], "-", color=C_LBM, lw=2.4, label=f"LBM ({args.leg})")
    a.set_xlabel("t [s]"); a.set_ylabel("conversion X [%]")
    a.set_title("Conversion X(t)")
    a.legend(fontsize=9, loc="lower right"); a.grid(alpha=0.3)

    # (2) surface temperature  (LBM equator-surface r=12.5mm == OF near-surface r=12.2mm)
    a = ax[0][1]
    a.plot(exp["t_T"], exp["Ts_surface"], "-", color=C_EXP, lw=2.6, label="exp surface")
    a.plot(of["probe_t"], of["Ts_surface"], "-", color=C_OF, lw=2.4, label="OF surface (r=12.2mm)")
    a.plot(ck["t"], ck["Ts_eq_surf"], "-", color=C_LBM, lw=2.4, label="LBM equator-surf (r=12.5mm)")
    a.axhline(879, color="grey", lw=1, ls=":", alpha=0.8)
    a.set_xlabel("t [s]"); a.set_ylabel("T_solid [K]")
    a.set_title("Near-surface solid temperature")
    a.legend(fontsize=8.5); a.grid(alpha=0.3)

    # (3) center/mid temperature  (LBM equator-mid r=6.5mm ~ OF mid r=6.25mm)
    a = ax[1][0]
    a.plot(exp["t_T"], exp["Ts_center"], "-", color=C_EXP, lw=2.6, label="exp center (ref)")
    a.plot(of["probe_t"], of["Ts_mid"], "-", color=C_OF, lw=2.4, label="OF mid (r=6.25mm)")
    a.plot(of["probe_t"], of["Ts_center"], ":", color=C_OF, lw=1.4, label="OF center (r~0)")
    a.plot(ck["t"], ck["Ts_eq_mid"], "-", color=C_LBM, lw=2.4, label="LBM equator-mid (r=6.5mm)")
    a.set_xlabel("t [s]"); a.set_ylabel("T_solid [K]")
    a.set_title("Mid-radius (equator) solid temperature")
    a.legend(fontsize=8.5); a.grid(alpha=0.3)

    # (4) mass-weighted solid T
    a = ax[1][1]
    a.plot(of["t"], of["Ts_avg"], "-", color=C_OF, lw=2.4, label="OF Ts_avg (mass-weighted)")
    a.plot(ck["t"], ck["Ts_mw"], "-", color=C_LBM, lw=2.4, label="LBM Ts mass-weighted")
    a.plot(exp["t_T"], exp["Ts_center"], "k--", lw=1.4, alpha=0.6, label="exp center (ref)")
    a.plot(exp["t_T"], exp["Ts_surface"], "k:", lw=1.4, alpha=0.6, label="exp surface (ref)")
    a.set_xlabel("t [s]"); a.set_ylabel("T_solid [K]")
    a.set_title("Mass-weighted solid temperature")
    a.legend(fontsize=8.5); a.grid(alpha=0.3)

    fig.suptitle(f"park3 879 K — LBM [{args.leg}] vs correct OpenFOAM ax (old snapshot) vs experiment",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)

    cap = (f"te10/50/75 [s]: LBM {e_lbm[0]:.0f}/{e_lbm[1]:.0f}/{e_lbm[2]:.0f}   "
           f"OF-old {e_of[0]:.0f}/{e_of[1]:.0f}/{e_of[2]:.0f}   exp {e_exp[0]:.0f}/{e_exp[1]:.0f}/{e_exp[2]:.0f}")
    print("\n" + cap)
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
