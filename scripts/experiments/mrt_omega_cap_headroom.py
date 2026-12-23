"""mrt_omega_cap_headroom.py — how close does every config come to the omega bound?: THE MRT-SPECIFIC CAP IS GONE.  This instrument used to measure
headroom to `OMEGA_MRT_MAX = 1.95`, an admitted literal magic number used at
exactly two sites (`LBM2D/_evolution.py`) with no derivation and no gate.  Under
the user ruling "no magic numbers, no physical clamping" it was retired via its
own condition (b): this very measurement showed no shipped config reaches it
(max omega 1.83486 against a threshold of 1.95), and the role it guarded is
already expressed by the DERIVED bound `tau > 0.5 <=> omega < 2`.

So the instrument now measures headroom to that single derived bound, imported
from the library rather than restated here, and keeps doing what it was built
for: answer "does the omega bound ever bind in production?" per config and per
format, and refuse to guess for viscosity models it cannot evaluate (an
unevaluated model is reported as UNKNOWN, never as 0).

The bound binds only when ``1/tau > OMEGA_CAP`` with ``tau = 3*nu_lu + 0.5``,
i.e.

    nu_lu < (1/OMEGA_CAP - 0.5)/3
    nu    < that * dx^2 / dt             [m^2/s]

Usage
-----
    python scripts/experiments/mrt_omega_cap_headroom.py
    python scripts/experiments/mrt_omega_cap_headroom.py --json out.json
    python scripts/experiments/mrt_omega_cap_headroom.py --margin 2.0   # flagged set
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ruamel.yaml import YAML

# The cap comes FROM THE LIBRARY, never from a literal here: an instrument that
# carries its own copy of the number keeps reporting a cap the solver no longer
# has (that failure mode is pinned by tests/axisym/test_ax_bgk_omega_clamp.py).
#: the MRT-specific 1.95 was RETIRED and this now measures headroom to
# the single DERIVED bound every BGK/MRT path shares, tau > 0.5 <=> omega < 2.
from LBM.util.constant import OMEGA_BGK_MAX as OMEGA_CAP

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

NU_LU_THRESHOLD = (1.0 / OMEGA_CAP - 0.5) / 3.0


def viscosity(cfg) -> tuple[float | None, str]:
    """(physical nu in m^2/s, provenance).  None = not evaluable here."""
    fp = cfg.get("flowProperties") or {}
    vis = fp.get("viscosity") or {}
    model = str(vis.get("type", "constant")).lower()
    if model in ("constant", "kinematic"):
        v = vis.get("value")
        return (float(v), "constant") if v is not None else (None, "no value")
    if model in ("sutherland", "power_law"):
        v, t0, tref = vis.get("value"), vis.get("T0"), vis.get("Tref")
        mu0 = vis.get("T0")
        if v is None:
            return None, f"{model}: no value"
        # only the reference-point form is evaluable without an inlet temperature
        return float(v), f"{model}@reference ({t0 or mu0} K)"
    if "ideal_gas" in model:
        return None, f"{model}: needs rho, not a constant"
    return None, f"unrecognised model {model!r}"


def scan(path: Path) -> dict:
    cfg = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    basic = cfg.get("basic") or {}
    sp = cfg.get("spaceControl") or {}
    tc = cfg.get("timeControl") or {}
    row = {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
           "name": basic.get("name"), "format": _fmt(cfg, basic), "status": ""}
    try:
        dx, dt = float(sp["DX"]), float(tc["DT"])
    except (KeyError, TypeError, ValueError):
        row["status"] = "no DX/DT"
        return row
    nu, prov = viscosity(cfg)
    if nu is None:
        row["status"] = f"nu UNKNOWN ({prov})"
        return row
    if nu <= 0.0:
        row["status"] = f"nu = {nu} (non-positive)"
        return row
    nu_lu = nu * dt / dx ** 2
    omega = 1.0 / (3.0 * nu_lu + 0.5)
    row.update(dx=dx, dt=dt, nu=nu, nu_lu=nu_lu, omega=omega, prov=prov,
               margin=omega / OMEGA_CAP,
               status="OK" if omega <= OMEGA_CAP else "**CAP BITES**")
    return row


def _fmt(cfg, basic) -> str:
    if basic.get("axisym"):
        return "ax"
    dim = basic.get("dimension", 2)
    return {2: "2D", 3: "3D"}.get(int(dim) if dim is not None else 2, "?")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--margin", type=float, default=2.0,
                    help="flag configs whose omega is within this factor of the cap")
    args = ap.parse_args()

    print(f"cap = omega <= {OMEGA_CAP};  binds when nu_lu < {NU_LU_THRESHOLD:.6f}")
    print(f"      equivalently  nu < {NU_LU_THRESHOLD:.7f} * dx^2 / dt\n")

    rows = [scan(p) for p in sorted(CONFIGS.rglob("*.yaml"))]
    ok = [r for r in rows if r["status"] == "OK"]
    bite = [r for r in rows if r["status"].startswith("**")]
    unknown = [r for r in rows if "UNKNOWN" in r["status"] or r["status"].startswith("nu ")]

    print(f"configs scanned              : {len(rows)}")
    print(f"  evaluated                   : {len(ok)}")
    print(f"  cap BINES                   : {len(bite)}")
    print(f"  nu not evaluable here       : {len(unknown)}")
    if ok:
        w = sorted(ok, key=lambda r: r["omega"])
        print(f"\n  smallest omega (= tightest) : {w[0]['omega']:.5f}  "
              f"({w[0]['path']})")
        print(f"  largest  omega              : {w[-1]['omega']:.5f}  "
              f"({w[-1]['path']})")
        print(f"  headroom  min omega / cap   : {w[0]['margin']:.2f}x "
              f"(cap would need nu_lu < {NU_LU_THRESHOLD:.6f}, i.e. "
              f"{w[0]['nu_lu']/NU_LU_THRESHOLD:.1f}x below the tightest config)")
        print(f"\n  within {args.margin:.2f}x of the cap:")
        flagged = [r for r in ok if r["margin"] < args.margin]
        if not flagged:
            print("    (none)")
        for r in sorted(flagged, key=lambda r: r["margin"]):
            print(f"    {r['path']:<58} nu_lu={r['nu_lu']:.5f} "
                  f"omega={r['omega']:.5f} ({r['margin']:.2f}x)")
    if bite:
        print("\n  CAP BITES:")
        for r in bite:
            print(f"    {r['path']}")
    if unknown:
        print("\n  not evaluated here (needs a temperature-dependent viscosity):")
        for r in unknown:
            print(f"    {r['path']:<58} {r['status']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"cap": OMEGA_CAP, "nu_lu_threshold": NU_LU_THRESHOLD,
             "n": len(rows), "evaluated": len(ok), "bites": len(bite),
             "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
