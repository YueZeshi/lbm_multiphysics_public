"""Channel-by-channel ax vs OpenFOAM v2606 comparison for one furnace temperature.

The question this answers: during the inert heat-up we agree with OpenFOAM, and
after gas production starts we drift.  Which channel carries the drift?  This
script lines up, at the same physical times, the quantities both codes publish:

  channel        ours (checkpoint)                 OF (of_ax_level{K}.csv)
  -------        ------------------                ------------------------
  temperature    pellet-mean Tf, Ts, centre Tf/Ts   T_gas_mean_K, T_gas_max_K, ...
  velocity       pellet-mean |u|, max |u|           U_pellet_mean_m_s, U_pellet_max_m_s
  pressure       p2p proxy = (max-min) rho_lat      p2p_Pa
  conversion     wood / char1 / char(m3) means      m_wood_m0, m_char1_m0, m_char_m0
  production     d(solid)/dt -> gas rate            gas_rate_kg_s, gas_produced_kg

Usage:
    python scripts/experiments/ax_vs_of_channels.py --level 879 [--every 10000]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data" / "reference" / "park_macro_tga_of_v2606"
RUNS = ROOT / "runs"

DX = 1.0e-3          # production grid pitch
DT = 2.5e-3          # production time step of the corr_u01 family (LU -> m/s: DX/DT = 0.4)
R_PELLET = 12.7e-3   # Park sphere radius (ax geometry: sphere centred at r=0)
P_LEDGER_K = 5.176e-3  # Pa per unit rho_lat at 879 K (P0/R/T * u_ref^2/3); see _pressure_ledger


def of_series(level: int, name: str) -> dict[float, float]:
    path = REF / f"of_ax_level{level}.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", errors="replace") as fh:
        rows = [ln for ln in fh if not ln.startswith("#")]
    rd = csv.reader(rows)
    hdr = [h.strip() for h in next(rd)]
    if name not in hdr:
        return {}
    i_t, i_v = hdr.index("time_s"), hdr.index(name)
    out: dict[float, float] = {}
    for r in rd:
        if len(r) <= max(i_t, i_v):
            continue
        try:
            out[round(float(r[i_t]))] = float(r[i_v])
        except ValueError:
            continue
    return out


def at(series: dict[float, float], t: float) -> float:
    return series.get(round(t), float("nan"))


def ckpt_state(path: Path) -> dict[str, float]:
    d = np.load(path)
    rho = d["rho"]
    v = d["v"]
    solid = d["solid"]
    tf = 250.0 + 2050.0 * d["TF_S"]
    ts = 250.0 + 2050.0 * d["TS_S"]
    nr, nz = rho.shape
    r = (np.arange(nr) + 0.5) * DX
    pellet = (solid > 0.05) & (r[:, None] <= R_PELLET + DX)
    vol = (2.0 * np.pi * r * DX * DX)[:, None] * np.ones((1, nz))
    w = np.where(pellet, vol, 0.0)
    wsum = max(w.sum(), 1e-30)
    speed = np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2) * (DX / DT)  # LU -> m/s
    gas = solid < 0.05
    gas_r = (r[:, None] <= R_PELLET + DX) & gas
    wg = np.where(gas_r, vol, 0.0)
    wgsum = max(wg.sum(), 1e-30)
    out = {
        "t": float(d["t"]) if "t" in d else float("nan"),
        "u_pellet_mean": float((speed * w).sum() / wsum * 1e3),      # mm/s
        "u_pellet_max": float(speed[pellet].max() * 1e3 if pellet.any() else np.nan),
        "u_gas_max": float(speed.max() * 1e3),
        "Tf_pellet_mean": float((tf * wg).sum() / wgsum),
        "Ts_pellet_mean": float((ts * w).sum() / wsum),
        "Tf_centre": float(tf[:, nz // 2].min()),
        "Ts_centre": float(ts[0, nz // 2]),
        "Ts_surface": float(ts[pellet & (r[:, None] >= R_PELLET - 2.0 * DX)].mean()),
        "Tf_surface": float(tf[pellet & (r[:, None] >= R_PELLET - 2.0 * DX)].mean()),
        "p2p_rho": float(rho.max() - rho.min()),
        "rho_max": float(rho.max()),
    }
    # The weak-compressibility ledger maps the carrier to pressure as
    # p_abs = P0 + k*(rho_lat - 1) with k = rho_ref*u_ref^2/3 .
    out["p2p_Pa"] = out["p2p_rho"] * P_LEDGER_K
    for key, field in (("wood", "specie_wood_S"), ("char1", "specie_intermediate_S"),
                       ("char", "specie_char_S")):
        if field in d:
            out[f"{key}_mean"] = float(d[field][pellet].mean() if pellet.any() else np.nan)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=879)
    ap.add_argument("--every", type=int, default=10000)
    ap.add_argument("--run", default=None, help="sampling dir suffix, default corr_u01")
    args = ap.parse_args()
    tag = args.run or "corr_u01"
    cdir = RUNS / f"ckpt_ax_T{args.level}_{tag}"
    files = sorted(glob.glob(str(cdir / "step_*.npz")))
    if not files:
        print(f"no checkpoints in {cdir}")
        return 1
    series = {n: of_series(args.level, n) for n in (
        "T_gas_mean_K", "T_gas_max_K", "T_solid_center_K", "T_gas_center_K",
        "U_pellet_mean_m_s", "U_pellet_max_m_s", "p2p_Pa", "gas_rate_kg_s",
        "m_wood_m0", "m_char1_m0", "m_char_m0")}
    print(f"T{args.level} K  run={tag}  (u in mm/s; p2p ours = ledger k * d(rho_lat))")
    hdr = (f"{'t[s]':>6} | {'Ts_c':>6} {'Ts_c_OF':>7} | {'Tf_c':>6} {'Tf_c_OF':>7} "
           f"| {'u_pel':>7} {'u_pel_OF':>8} | {'p2p':>8} {'p2p_OF':>8} "
           f"| {'wood':>6} {'wood_OF':>7} | {'char1':>6} {'char1_OF':>8}")
    print(hdr)
    print("-" * len(hdr))
    for f in files:
        step = int(Path(f).stem.split("_")[1])
        if step % args.every:
            continue
        st = ckpt_state(Path(f))
        t = st["t"]
        print(f"{t:6.0f} | {st['Ts_centre']:6.1f} {at(series['T_solid_center_K'], t):7.1f} "
              f"| {st['Tf_centre']:6.1f} {at(series['T_gas_center_K'], t):7.1f} "
              f"| {st['u_pellet_mean']:7.3f} {at(series['U_pellet_mean_m_s'], t) * 1e3:8.3f} "
              f"| {st['p2p_Pa']:8.3f} {at(series['p2p_Pa'], t):8.2f} "
              f"| {st.get('wood_mean', float('nan')):6.1f} "
              f"{at(series['m_wood_m0'], t) * 567.0:7.1f} "
              f"| {st.get('char1_mean', float('nan')):6.1f} "
              f"{at(series['m_char1_m0'], t) * 567.0:8.1f}")
    print("\n(of_wood column = m_wood_m0 * 567 kg/m3 pellet-mean reference; ours is the "
          "actual cell-mean of specie_wood_S)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
