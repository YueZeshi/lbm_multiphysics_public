"""ax_thin_layer_diag.py -- field readouts for the asbestos/biomass/asbestos case.

Answers the two questions that a probe time series cannot:

  A. **Is the porous flow field doing something wrong, and is it the reaction
     gas expanding outward?**  Reads the ``v`` / ``rho`` / ``drho`` FIELDS from
     the last checkpoint: the axial profile through the layer, the radial
     profile across it, where the ``drho`` source actually lives, and how big
     it is compared with the Darcy drag it has to push through.

  B. **Are the temperature and radiation settings doing what they claim?**
     Per zone: the realised solid diffusivity against the one the physics asks
     for (k/(rho*cp)), the radiative power against the conductive one, and
     whether the `thermalSolid: fixedValue 873` right face actually reaches
     the wall cells.

Usage
-----
    python scripts/experiments/ax_thin_layer_diag.py \
        --ckpt-dir _tmp/ckpt_L1_default --config _tmp/L1_default.yaml
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

SIGMA = 5.67e-8
D2Q5_FLOOR = (1.0 / 1.95 - 0.5) / 3.0     # = 4.2735e-3, from LBM_ax/_io.py warning


def last_ckpt(d: Path) -> Path:
    ps = sorted(d.glob("step_*.npz"),
                key=lambda p: int(re.search(r"step_(\d+)", p.name).group(1)))
    if not ps:
        raise SystemExit(f"no step_*.npz under {d}")
    return ps[-1]


def zone_masks(cfg, nr, nz, dx):
    """Boolean masks per geometry box, built the same way the loader does:
    cell centre r_i=(i+0.5)dx, z_j=(j+0.5)dx, inside the axis-aligned box."""
    out = {}
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    for name, spec in (cfg.get("geometry") or {}).items():
        c = spec["center"]
        s = spec["size"]
        out[name] = ((np.abs(r - c[0]) <= s[0] / 2)[:, None]
                     & (np.abs(z - c[1]) <= s[1] / 2)[None, :])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = YAML(typ="safe").load(args.config.read_text(encoding="utf-8"))
    ck = last_ckpt(args.ckpt_dir)
    with np.load(ck, allow_pickle=True) as d:
        f = {k: d[k] for k in d.files}
    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    rho = f["rho"]
    nr, nz = rho.shape
    v = f["v"]
    ur, uz = v[:, :, 0], v[:, :, 1]        # ax layout (u_r, u_z, u_theta)
    drho = f["drho"]
    lo_s, hi_s = cfg["thermalPropertiesSolid"]["normalize"]["Trange"]
    lo_f, hi_f = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    TS = lo_s + (hi_s - lo_s) * f["TS_S"]
    TF = lo_f + (hi_f - lo_f) * f["TF_S"]
    solid = f["solid"] > 0
    T_amb = float(cfg["radiationProperties"]["Tambient"])
    sv = float(cfg["radiationProperties"]["surfaceSV"])
    alpha_cfg = float(cfg["thermalPropertiesSolid"]["thermalDiff"]["value"])
    k_s = float(cfg["thermalPropertiesSolid"]["conductivity"]["value"])
    cp_s = float(cfg["thermalPropertiesSolid"]["capacity"]["value"])
    emis = f["TS_emissivity"]
    hsv = f["TS_exchangeCoef"] * f["TS_exchangeSurface"]
    masks = zone_masks(cfg, nr, nz, dx)
    r_mm = (np.arange(nr) + 0.5) * dx * 1e3
    z_mm = (np.arange(nz) + 0.5) * dx * 1e3

    L = []
    L.append("=" * 78)
    L.append(f"thin-layer diagnosis   leg = {cfg['basic']['name']}")
    L.append(f"checkpoint            = {ck.name}   t = {float(f['t'].reshape(-1)[0]):.1f} s")
    L.append(f"grid nr={nr} nz={nz}  dx={dx:.2e} m  dt={dt:.2e} s   "
             f"dr = dz = {dx*1e3:g} mm")
    L.append("=" * 78)

    # ── A. flow field / gas expansion ────────────────────────────────────
    L.append("")
    L.append("A. POROUS FLOW FIELD")
    L.append(f"   u_z  : min {uz.min():+.5f}  max {uz.max():+.5f} LU")
    L.append(f"   u_r  : min {ur.min():+.5f}  max {ur.max():+.5f} LU")
    L.append(f"   |u|  : max {np.hypot(ur, uz).max():.5f} LU")
    L.append(f"   rho  : min {rho.min():.5f}  max {rho.max():.5f}  "
             f"(deviation from 1: {100*(rho.max()-1):+.3f} % / {100*(1-rho.min()):+.3f} %)")
    j_layer = int(round(0.0145 / dx)) - 1
    j_layer = min(max(j_layer, 0), nz - 1)
    L.append(f"   u_r across the layer (z = {z_mm[j_layer]:.2f} mm), "
             f"positive = outward from the axis:")
    L.append("      r(mm): " + " ".join(f"{r_mm[i]:5.2f}" for i in range(0, nr, 4)))
    L.append("      u_r  : " + " ".join(f"{ur[i, j_layer]:+5.4f}" for i in range(0, nr, 4)))
    L.append("   u_z on the axis, through the stack "
             "(plug_in 10-13 / layer 13-16 / plug_out 16-19 mm):")
    sel = [j for j in range(nz) if 8 <= z_mm[j] <= 21]
    L.append("      z(mm): " + " ".join(f"{z_mm[j]:5.2f}" for j in sel[::2]))
    L.append("      u_z  : " + " ".join(f"{uz[0, j]:+5.4f}" for j in sel[::2]))

    # drho: where the reaction gas is born and how hard it pushes
    L.append("")
    L.append("A2. REACTION GAS MASS SOURCE  (drho, kg/m3 per step)")
    pos = drho > 0
    L.append(f"   drho: min {drho.min():+.3e}  max {drho.max():+.3e}  "
             f"sum {drho.sum():+.4e}")
    if pos.any():
        ii, jj = np.nonzero(pos)          # np.nonzero returns (r_index, z_index)
        L.append(f"   positive on {pos.sum()} cells:  r in "
                 f"[{r_mm[ii].min():.2f}, {r_mm[ii].max():.2f}] mm,  "
                 f"z in [{z_mm[jj].min():.2f}, {z_mm[jj].max():.2f}] mm")
        in_layer = masks["zone_layer"][ii, jj]
        L.append(f"   of those, {100*in_layer.mean():.1f} % lie inside zone_layer "
                 f"(the only zone that carries wood)")
    else:
        L.append("   (no positive drho yet -- the bed has not reached ignition)")
    # what velocity would that source alone produce?
    mdot = float(drho[masks["zone_layer"]].sum()) * dx * dx if pos.any() else 0.0
    L.append(f"   integrated source over the layer = {mdot:+.4e} kg per step")

    # ── B. temperature / radiation ───────────────────────────────────────
    L.append("")
    L.append("B. TEMPERATURE")
    L.append(f"   T_solid : min {TS[solid].min():.1f}  max {TS[solid].max():.1f} K"
             f"   (mean over solid {TS[solid].mean():.1f} K)")
    L.append(f"   T_fluid : min {TF.min():.1f}  max {TF.max():.1f} K")
    allmax = float(TS.max())
    allarg = np.unravel_index(int(np.argmax(TS)), TS.shape)
    L.append(f"   T_solid max over ALL cells (solid and not) = {allmax:.1f} K at "
             f"(r={r_mm[allarg[0]]:.2f}, z={z_mm[allarg[1]]:.2f}) mm; "
             f"that cell solid={solid[allarg]} rhos={f['rhos'][allarg]:.0f}")
    wall_col = int(round(0.013 / dx))
    wall_col = min(max(wall_col, 0), nr - 1)
    L.append(f"   right face (i={nr-1}, r={r_mm[-1]:.2f} mm) carries the "
             f"`thermalSolid: fixedValue 873` BC.  That column: "
             f"solid={solid[-1, nz//2]:.1f}  rhos={f['rhos'][-1, nz//2]:.0f}  "
             f"T_solid={TS[-1, nz//2]:.1f} K")
    L.append(f"   nearest SOLID column i={nr-2} (r={r_mm[-2]:.2f} mm): "
             f"T_solid max over z = {TS[nr-2].max():.1f} K")
    L.append(f"   radiation surface field (S/V*dx) unique values in solid: "
             f"{np.unique(np.round(f['TS_radiation_surface'][solid], 8))[:4]} "
             f"-> S/V = {sv:.1f} m^-1")

    a_lu = alpha_cfg * dt / dx ** 2
    a_eff = max(a_lu, D2Q5_FLOOR) * dx ** 2 / dt

    L.append("")
    L.append("C. RADIATION vs CONDUCTION, per zone")
    L.append(f"   {'zone':<12s} {'rho_s':>7s} {'a_phys':>10s} {'a_used':>10s} "
             f"{'used/phys':>10s} {'q_rad W/m3':>12s} {'h*S/V W/m3K':>12s} {'T_mean K':>9s}")
    a_eff_pre = a_eff
    for zname, m in masks.items():
        if not m.any():
            continue
        rho_zone = float(cfg["initialCondition"]["solid"].get(
            {"zone_wall": "wall", "zone_plate": "plate", "zone_plug_in": "plug_in",
             "zone_layer": "biomass", "zone_plug_out": "plug_out"}[zname],
            {}).get("rho", 0.0))
        a_phys = k_s / max(rho_zone * cp_s, 1e-12)
        eps = float(np.mean(emis[m]))
        Tz = float(np.mean(TS[m]))
        q_rad = eps * SIGMA * sv * (T_amb ** 4 - Tz ** 4)
        L.append(f"   {zname:<12s} {rho_zone:7.0f} {a_phys:10.3e} {a_eff_pre:10.3e} "
                 f"{a_eff_pre/a_phys:10.2f} {q_rad:12.4g} {float(np.mean(hsv[m])):12.4g} "
                 f"{Tz:9.1f}")
    a_lu = alpha_cfg * dt / dx ** 2
    a_eff = max(a_lu, D2Q5_FLOOR) * dx ** 2 / dt
    L.append("")
    L.append(f"   solid diffusivity realised in the lattice: requested D_lu="
             f"{a_lu:.4e}, floor {D2Q5_FLOOR:.4e}")
    L.append(f"   -> effective alpha = {a_eff:.4e} m2/s = "
             f"{a_eff/max(alpha_cfg,1e-30):.2f}x the CONFIGURED "
             f"{alpha_cfg:.4e} m2/s")
    L.append("   (the floor is omega<1.95 in the D2Q5 collision; below it the "
             "thermal field cannot represent the requested diffusivity)")

    text = "\n".join(L)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
