"""879 K park3: LBM vs OpenFOAM ax vs experiment, on one time axis.

Reads
  * LBM   : a sampling directory (conversion, point probes) + optionally a
            checkpoint directory (mass-weighted solid temperature),
  * OF ax : ``park_macroTGA_benchmark/879K/ofax/{mass_yields,temperature_probes}.csv``,
  * exp   : ``park_macroTGA_benchmark/879K/experiment/{massdrop_879K_column,temperature_park}.csv``.

and writes a three-panel figure (conversion / centre T / near-surface T) plus a
metrics JSON.  The mass-weighted solid temperature is the one quantity that can
be compared against OF's ``Ts_avg_K`` column without any probe-position
caveat, so it gets its own panel whenever a checkpoint directory is supplied.

Usage
-----
    ./.venv/Scripts/python.exe scripts/experiments/park3_879k_ofax_compare.py \\
        --sampling runs/sampling_ax_T879_kin --ckpt runs/ckpt_ax_T879_kin \\
        --tag kin --out-dir _tmp/figs_879
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WSL = Path("//wsl$/Ubuntu2204/home/yzs/dev/benchmarks/park_macroTGA_benchmark/879K")
DX = 1.0e-3  # the park3 ax family grid


# --------------------------------------------------------------------------- IO
def _read_csv(path: Path) -> tuple[list[str], list[list[float]]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rows.append([float(v) for v in line.split(",")])
            except ValueError:  # 't (s),TS_center (K)' style second header line
                continue
    return rows


def read_lbm_sampling(d: Path) -> dict[str, np.ndarray]:
    """Conversion X(t) = 1 - (wood+intermediate+char)/m0, plus point probes."""

    def series(name: str) -> tuple[np.ndarray, np.ndarray]:
        f = d / f"{name}.csv"
        rows = _read_csv(f)
        a = np.array(rows, dtype=float)
        return a[:, 0], a[:, 1]

    t, wood = series("wood_S_global_integral")
    _, inter = series("intermediate_S_global_integral")
    _, char = series("char_S_global_integral")
    m0 = wood[0] + inter[0] + char[0]
    out = {"t": t, "X": 100.0 * (1.0 - (wood + inter + char) / m0), "m0": float(m0)}
    for key, fname in (
        ("TS_center", "TS_center_point"),
        ("TS_surface", "TS_surface_point"),
        ("TF_center", "TF_center_point"),
        ("TF_surface", "TF_surface_point"),
    ):
        f = d / f"{fname}.csv"
        if f.exists():
            tt, vv = series(fname)
            out[key] = (tt, vv)
    return out


def read_lbm_ckpt(d: Path, ts_range: tuple[float, float]) -> dict[str, np.ndarray]:
    """Mass-weighted solid temperature and solid mass from checkpoint frames.

    ``TS_S`` is the *normalised* solid scalar (R24: an affine map, never a
    clamp), so it is converted back with the configured Trange:
    ``T = Trange[0] + TS_S * (Trange[1] - Trange[0])``.
    """
    files = sorted(d.glob("step_*.npz"))
    if not files:
        raise SystemExit(f"no checkpoint frames under {d}")
    dt_step = 2.5e-3  # the park3 ax family time step
    lo, hi = ts_range
    ts, tmw, tmax, mass = [], [], [], []
    eq_surf, eq_mid = [], []
    for f in files:
        z = np.load(f)
        rhos = np.asarray(z["rhos"], dtype=np.float64)
        solid = np.asarray(z["solid"], dtype=np.float64)
        TS = lo + np.asarray(z["TS_S"], dtype=np.float64) * (hi - lo)
        nr, nz = rhos.shape
        radius = (np.arange(nr, dtype=np.float64) + 0.5) * DX
        vol = (2.0 * np.pi * radius[:, None] * DX * DX) * np.ones((nr, nz))
        m = rhos * vol
        # MASS MASK: the checkpoint `rhos` is already the cell-averaged apparent
        # density (630 * PLIC cell fraction), so `rhos > 1` is the "this cell
        # carries solid" test.  The older `solid > 0.5` mask silently dropped
        # the whole partial rim (8.8 % of the mass and by far the hottest cells),
        # which biased the mass-weighted mean low by ~25 K at t >= 100 s.
        sel = rhos > 1.0
        ts.append(int(f.stem.split("_")[1]) * dt_step)
        tmw.append(float((m[sel] * TS[sel]).sum() / m[sel].sum()))
        tmax.append(float(TS[sel].max()))
        mass.append(float(m.sum()))
        # OF's probes live on the EQUATOR plane (z=0 in OF coords = sphere mid-plane),
        # not on the axis: r=6.25mm and r=12.2mm.  Our point probes (*_surface) sit at
        # the POLE (r=0, z=0.162), so the only way to compare like-for-like without
        # re-running is to sample the checkpoint field at the matching (r, z).
        # DX=1mm -> i=6 is r=6.5mm, i=12 is r=12.5mm; j=150 is the sphere mid-plane.
        eq_mid.append(float(TS[6, 150]))
        eq_surf.append(float(TS[12, 150]))
    return {
        "t": np.array(ts),
        "Ts_mw": np.array(tmw),
        "Ts_max": np.array(tmax),
        "m_solid": np.array(mass),
        "Ts_eq_mid": np.array(eq_mid),
        "Ts_eq_surf": np.array(eq_surf),
    }


def read_of() -> dict[str, np.ndarray]:
    rows = _read_csv(WSL / "ofax" / "mass_yields.csv")
    a = np.array(rows, dtype=float)
    out = {
        "t": a[:, 0],
        "X": 100.0 * (1.0 - a[:, 5]),  # m_total_m0
        "Ts_avg": a[:, 10],
    }
    b = np.array(_read_csv(WSL / "ofax" / "temperature_probes.csv"), dtype=float)
    out["probe_t"] = b[:, 0]
    out["Ts_center"] = b[:, 4]
    out["Ts_mid"] = b[:, 5]
    out["Ts_surface"] = b[:, 6]
    out["Tg_center"] = b[:, 1]
    out["Tg_surface"] = b[:, 3]
    return out


def read_exp() -> dict[str, np.ndarray]:
    a = np.array(_read_csv(WSL / "experiment" / "massdrop_879K_column.csv"), dtype=float)
    b = np.array(_read_csv(WSL / "experiment" / "temperature_park.csv"), dtype=float)
    return {
        "t_X": a[:, 0],
        "X": 100.0 * (1.0 - a[:, 1]),
        "t_T": b[:, 0],
        "Ts_surface": b[:, 1],
        "Ts_center": b[:, 2],
    }


# ------------------------------------------------------------------ evaluation
def at(t: np.ndarray, y: np.ndarray, tq: float) -> float:
    if t.size == 0:
        return math.nan
    return float(np.interp(tq, t, y))


TABLE_T = (5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500)


def build_table(lbm: dict, ck: dict | None, of: dict, exp: dict) -> list[dict]:
    rows = []
    # never print a time the LBM leg has not reached -- np.interp clamps to the
    # last sample and a full-length table on a short leg reads as a plateau.
    t_end = float(lbm["t"][-1])
    for tq in TABLE_T:
        if tq > t_end + 1e-9:
            break
        row: dict[str, object] = {"t": tq}
        row["X_lbm"] = at(lbm["t"], lbm["X"], tq)
        row["X_of"] = at(of["t"], of["X"], tq)
        row["X_exp"] = at(exp["t_X"], exp["X"], tq)
        row["Tc_lbm"] = at(*lbm.get("TS_center", (np.array([]), np.array([]))), tq)
        row["Tc_of"] = at(of["probe_t"], of["Ts_center"], tq)
        row["Tc_exp"] = at(exp["t_T"], exp["Ts_center"], tq)
        row["Tmw_of"] = at(of["t"], of["Ts_avg"], tq)
        row["Tmw_lbm"] = at(ck["t"], ck["Ts_mw"], tq) if ck else math.nan
        row["Ts_of"] = at(of["probe_t"], of["Ts_surface"], tq)
        row["Ts_exp"] = at(exp["t_T"], exp["Ts_surface"], tq)
        row["Ts_eq_lbm"] = at(ck["t"], ck["Ts_eq_surf"], tq) if ck else math.nan
        row["Tmid_eq_lbm"] = at(ck["t"], ck["Ts_eq_mid"], tq) if ck else math.nan
        row["Tmid_of"] = at(of["probe_t"], of["Ts_mid"], tq)
        rows.append(row)
    return rows


def te(X_t: tuple[np.ndarray, np.ndarray], level: float) -> float:
    t, y = X_t
    idx = np.nonzero(y >= level)[0]
    if idx.size == 0:
        return math.nan
    i = idx[0]
    if i == 0:
        return float(t[0])
    t0, t1, y0, y1 = t[i - 1], t[i], y[i - 1], y[i]
    return float(t0 + (level - y0) / (y1 - y0) * (t1 - t0))


def plot(out: Path, tag: str, lbm, ck, of, exp) -> Path:
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.0))
    # conversion
    a = ax[0][0]
    a.plot(exp["t_X"], exp["X"], "k-", lw=2, label="experiment (mass drop)")
    a.plot(of["t"], of["X"], "--", color="tab:orange", lw=2, label="OpenFOAM ax")
    a.plot(lbm["t"], lbm["X"], "-", color="tab:blue", lw=2, label=f"LBM ({tag})")
    a.set_xlabel("t [s]")
    a.set_ylabel("conversion [%]")
    a.set_title("Conversion X(t) — 879 K")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    # centre temperature
    a = ax[0][1]
    a.plot(exp["t_T"], exp["Ts_center"], "k-", lw=2, label="exp centre")
    a.plot(of["probe_t"], of["Ts_center"], "--", color="tab:orange", lw=2, label="OF centre (r=0.4mm)")
    if "TS_center" in lbm:
        a.plot(*lbm["TS_center"], "-", color="tab:blue", lw=2, label="LBM centre")
    a.plot(of["probe_t"], of["Ts_mid"], "--", color="tab:green", lw=1.6, label="OF mid (r=6.25mm)")
    if ck:
        a.plot(ck["t"], ck["Ts_eq_mid"], "-", color="tab:green", lw=1.6, label="LBM mid (r=6.5mm)")
    a.set_xlabel("t [s]")
    a.set_ylabel("T [K]")
    a.set_title("Solid temperature: centre + mid-radius")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    # near-surface temperature
    a = ax[1][0]
    a.plot(exp["t_T"], exp["Ts_surface"], "k-", lw=2, label="exp surface")
    a.plot(of["probe_t"], of["Ts_surface"], "--", color="tab:orange", lw=2, label="OF surface (r=12.2mm)")
    if "TS_surface" in lbm:
        a.plot(*lbm["TS_surface"], ":", color="tab:blue", lw=1.5, label="LBM pole (r=0, z=0.162)")
    if ck:
        a.plot(ck["t"], ck["Ts_eq_surf"], "-", color="tab:blue", lw=2, label="LBM equator (r=12.5mm)")
    a.set_xlabel("t [s]")
    a.set_ylabel("T [K]")
    a.set_title("Near-surface temperature (equator vs equator; our point probe is the pole)")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    # mass-weighted solid temperature (the probe-position-free comparison)
    a = ax[1][1]
    a.plot(of["t"], of["Ts_avg"], "--", color="tab:orange", lw=2, label="OF Ts_avg (mass weighted)")
    if ck:
        a.plot(ck["t"], ck["Ts_mw"], "-", color="tab:blue", lw=2, label="LBM Ts mass-weighted")
        a.plot(ck["t"], ck["Ts_max"], ":", color="tab:blue", lw=1.5, label="LBM Ts max")
    a.set_xlabel("t [s]")
    a.set_ylabel("T [K]")
    a.set_title("Mass-weighted solid temperature")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.suptitle(f"park3 ax 879 K — LBM [{tag}] vs OpenFOAM ax vs experiment", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"park3_879k_{tag}.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampling", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--tag", default="leg")
    ap.add_argument("--out-dir", type=Path, default=Path("_tmp/figs_879"))
    ap.add_argument("--ts-range", default="250,2300",
                    help="thermalPropertiesSolid.normalize.Trange (K), for denormalising TS_S")
    args = ap.parse_args()

    lbm = read_lbm_sampling(args.sampling)
    lo_hi = tuple(float(v) for v in args.ts_range.split(","))
    ck = read_lbm_ckpt(args.ckpt, lo_hi) if args.ckpt and args.ckpt.exists() else None
    of = read_of()
    exp = read_exp()
    rows = build_table(lbm, ck, of, exp)

    hdr = (f"{'t':>5} {'X_lbm':>7} {'X_of':>7} {'X_exp':>7} | {'Tc_lbm':>7} {'Tc_of':>7} {'Tc_exp':>7} | "
           f"{'Tmw_lbm':>8} {'Tmw_of':>7} | {'Teq_lbm':>7} {'Ts_of':>7} {'Ts_exp':>7}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['t']:>5} {r['X_lbm']:>7.1f} {r['X_of']:>7.1f} {r['X_exp']:>7.1f} | "
            f"{r['Tc_lbm']:>7.1f} {r['Tc_of']:>7.1f} {r['Tc_exp']:>7.1f} | "
            f"{r['Tmw_lbm']:>8.1f} {r['Tmw_of']:>7.1f} | "
            f"{r['Ts_eq_lbm']:>7.1f} {r['Ts_of']:>7.1f} {r['Ts_exp']:>7.1f}"
        )

    metrics = {
        "tag": args.tag,
        "sampling": str(args.sampling),
        "m0_lbm_kg": lbm["m0"],
        "X_end_lbm": float(lbm["X"][-1]),
        "X_end_of": float(of["X"][-1]),
        "X_end_exp": float(exp["X"][-1]),
        "te10_lbm": te((lbm["t"], lbm["X"]), 10.0),
        "te10_of": te((of["t"], of["X"]), 10.0),
        "te10_exp": te((exp["t_X"], exp["X"]), 10.0),
        "te50_lbm": te((lbm["t"], lbm["X"]), 50.0),
        "te50_of": te((of["t"], of["X"]), 50.0),
        "te50_exp": te((exp["t_X"], exp["X"]), 50.0),
        "te75_lbm": te((lbm["t"], lbm["X"]), 75.0),
        "te75_of": te((of["t"], of["X"]), 75.0),
        "te75_exp": te((exp["t_X"], exp["X"]), 75.0),
        "table": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"metrics_879k_{args.tag}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    png = plot(args.out_dir, args.tag, lbm, ck, of, exp)
    print(f"\nte10 (X=10%)  LBM {metrics['te10_lbm']:.1f} / OF {metrics['te10_of']:.1f} / exp {metrics['te10_exp']:.1f} s")
    print(f"te50 (X=50%)  LBM {metrics['te50_lbm']:.1f} / OF {metrics['te50_of']:.1f} / exp {metrics['te50_exp']:.1f} s")
    print(f"te75 (X=75%)  LBM {metrics['te75_lbm']:.1f} / OF {metrics['te75_of']:.1f} / exp {metrics['te75_exp']:.1f} s")
    print(f"figure: {png}")


if __name__ == "__main__":
    main()
