"""Six-furnace / h300 park ax campaign: what each leg ACTUALLY runs.

The family's own header comments claim the faithful values (P3 emissivity Eq.15,
P5 measured inlet 0.01 m/s); this reads the parsed YAML and prints the values, so
a claim in a comment can be checked against the key it describes. Nothing here is
inferred from filenames and nothing is read from comments.

Two instrument bugs of my own are pinned by the shape of this file:

* the ax inlet velocity vector is `(r, z)` -- 2 elements -- while 2D/3D use 3.
  A first version read `vel[2]` unconditionally, got None for every ax leg
  without raising, and printed a tidy table with the inlet column empty. A census
  column that is always '-' is not a green reading, it is a blind one -- hence the
  explicit blindness counter and the non-zero exit at the bottom.
* Darcy lives at `initialCondition.solid.particle.darcy`; these campaign configs
  have no `porousMedia` section at all, so guessing that path reads "-".

Usage:
    python scripts/experiments/ax_campaign_actual_caliber.py
"""
from __future__ import annotations

import fnmatch
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FAITHFUL_INLET_MS = 0.01       # Zuk 2022 Table 10 measured carrier-gas inlet
OMEGA_ACCURACY_EDGE = 1.99703  # measured accuracy edge, not the stability bound
PREFIX = "park_macro_ax_m3_"
PATTERNS = ("park_macro_ax_m3_T*_asphere_dry_ofgeom_h300_kt*.yaml",
            "park_macro_ax_m3_688_asphere_dry_ofgeom_h300*_kt.yaml",
            "park_macro_ax_m3_T*_asphere_dry_ofgeom_h300.yaml",
            "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign*.yaml")


def tracked_matching() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "configs"], capture_output=True,
                         cwd=str(ROOT), check=True, text=True).stdout.split()
    paths = []
    for rel in out:
        name = Path(rel).name
        if any(fnmatch.fnmatch(name, pat) for pat in PATTERNS):
            p = ROOT / rel
            if p.is_file():
                paths.append(p)
    return sorted(paths)


def get(node, path, default=None):
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def inlet(cfg) -> tuple[float | None, float | None, float | None, str]:
    """(axial velocity as declared, dt, dx, units) for the z=0 inlet."""
    vel = get(cfg, ("boundaryCondition", "down", "flow", "velocity"))
    if not isinstance(vel, (list, tuple)) or not vel:
        return None, None, None, "lattice"
    axial = float(vel[-1])
    sc = cfg.get("spaceControl") or {}
    tc = cfg.get("timeControl") or {}
    dt, dx = tc.get("DT"), sc.get("DX")
    units = str(get(cfg, ("basic", "units"), "lattice"))
    return axial, (float(dt) if dt else None), (float(dx) if dx else None), units


def scalar_state(cfg: dict, section: str, dt, dx) -> tuple[float | None, float | None]:
    """(D_lu, omega) when `thermalDiff` is CONSTANT; (None, None) when derived.

    `constant` means the k / cp / rhos declared in the same block are
    documentation only -- the kernel eats this number directly.
    """
    blk = get(cfg, (section, "thermalDiff")) or {}
    if not isinstance(blk, dict) or str(blk.get("type")) != "constant":
        return None, None
    val = blk.get("value")
    if val is None or not dt or not dx:
        return None, None
    d_lu = float(val) * float(dt) / float(dx) ** 2
    return d_lu, 1.0 / (3.0 * d_lu + 0.5)


def fmt(x, spec: str = "%g") -> str:
    return (spec % x) if isinstance(x, (int, float)) else "-"


def main() -> int:
    paths = tracked_matching()
    if not paths:
        print("NO TEETH: no campaign config matched")
        return 1
    print(f"campaign legs scanned: {len(paths)}")
    print(f"{'leg (prefix stripped)':30s} {'u_in':>7s} {'u_lu':>7s} {'units':>7s} "
          f"{'emis':>11s} {'darcy':>7s} {'d_luS':>8s} {'omS':>8s} {'d_luF':>8s} "
          f"{'seed':>6s} {'pyro':>6s}")
    bad_inlet = bad_emis = const_alpha_s = empty_inlet = edge_om = 0
    for p in paths:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        u, dt, dx, units = inlet(cfg)
        if u is None:
            empty_inlet += 1
        lu = (u * dt / dx) if (u is not None and dt and dx and units == "si") else None
        emis_val = get(cfg, ("initialCondition", "solid", "particle", "emissivity"))
        emis_udf = get(cfg, ("initialCondition", "solid", "particle", "emissivityUdf"))
        emis = "udf15" if emis_udf else (f"const:{fmt(emis_val)}"
                                         if emis_val is not None else "-")
        dS, omS = scalar_state(cfg, "thermalPropertiesSolid", dt, dx)
        dF, _omF = scalar_state(cfg, "thermalPropertiesFluid", dt, dx)
        darcy = get(cfg, ("initialCondition", "solid", "particle", "darcy"))
        seed = get(cfg, ("basic", "dragSeedCompensation"))
        psrc = get(cfg, ("basic", "pyroMassSource"))
        tag = p.name[len(PREFIX):].replace(".yaml", "")[:30]
        print(f"{tag:30s} {fmt(u):>7s} {fmt(lu, '%.4f'):>7s} {units:>7s} {emis:>11s} "
              f"{fmt(darcy, '%.3g'):>7s} {fmt(dS, '%.2e'):>8s} {fmt(omS, '%.5f'):>8s} "
              f"{fmt(dF, '%.2e'):>8s} {str(seed)[:6]:>6s} {str(psrc)[:6]:>6s}")
        if u is not None and abs(u - FAITHFUL_INLET_MS) > 1e-12:
            bad_inlet += 1
        if emis != "udf15":
            bad_emis += 1
        if dS is not None:
            const_alpha_s += 1
        if omS is not None and omS >= OMEGA_ACCURACY_EDGE - 1e-4:
            edge_om += 1
    print(f"\nlegs NOT at the measured 0.01 m/s inlet: {bad_inlet}/{len(paths)}")
    print(f"legs NOT running the Park Eq.15 emissivity UDF: {bad_emis}/{len(paths)}")
    print(f"legs with solid thermalDiff CONSTANT (k/cp tables = documentation only): "
          f"{const_alpha_s}/{len(paths)}")
    print(f"legs whose solid omega sits at/above the measured accuracy edge "
          f"({OMEGA_ACCURACY_EDGE}): {edge_om}/{len(paths)}")
    print(f"legs with no readable inlet velocity (instrument blindness check): "
          f"{empty_inlet}/{len(paths)}")
    print("note: an omS at the accuracy edge means the solid temperature PROFILE is "
          "marginally resolved; te/char are integrals.")
    if empty_inlet == len(paths):
        print("WARNING: every inlet column is empty -- the reader is blind, not the fleet")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
