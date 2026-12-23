#!/usr/bin/env python
"""Thermochemistry clamp census for LBM_ax — pure Python, no JIT.

Answers one question per clamp: **can it bind in this leg, and by what margin?**
Every threshold is READ FROM THE SOURCE (regex over `util/constant.py` and
`LBM_ax/_chemical.py`) rather than retyped here, so the instrument cannot
quietly disagree with the code it audits.

Two verdicts it produces that arithmetic alone cannot:

1. Binding margins.  tau/omega floors, the ``_geq`` 1e6 scale cap, the Darcy
   Brinkman layer thickness delta, the Arrhenius LUT domain vs the declared
   Trange band.
2. ``lut-is-redundant`` — the ax Arrhenius LUT stores the EXPONENT -Ea/(R*T),
   which is exactly linear in 1/T, and interpolates with 1/T weights.  The
   interpolated value is therefore identically -Ea/(R*T) for any T inside the
   domain, so the table contributes nothing except its [T_MIN, T_MAX]
   truncation.  Outside the domain the clamp PLATEAUS the rate: with b=0
   (every Park reaction here) a cell below T_MIN reacts at the T_MIN rate.
   That plateau factor is reported here because it is the difference between
   "guard" and "non-physical rectification".

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_thermochem_clamp_census.py \
        [config.yaml ...]
    --json PATH    also write machine-readable results
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONST_PY = ROOT / "src" / "LBM" / "util" / "constant.py"
# The ax rate law is now direct (no table).  The bounded LUT still lives in
# the shared 2D/3D chemistry base, and the corpus-wide "declared band must be
# representable by the chemistry" check is only meaningful where a domain
# exists — so read the shared one, and separately assert ax has no rails.
CHEM_PY = ROOT / "src" / "LBM" / "common" / "_reaction_base.py"
AX_CHEM_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_chemical.py"
R_GAS = 8.314462618  # J/mol/K


def _numeric_constants(path: Path, names: list[str]) -> dict[str, float]:
    """Parse `NAME = value` assignments straight out of a source file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, float] = {}
    for name in names:
        m = re.search(rf"^{name}\s*=\s*([-+0-9.eE]+)", text, re.MULTILINE)
        if not m:
            raise RuntimeError(f"{name} not found in {path}")
        out[name] = float(m.group(1))
    return out


def _lut_replica(T: float, Ea: float, A: float, b: float,
                 t_min: float, t_max: float, n_bins: int) -> float:
    """Reproduce `_chemical.batch_arrhenius` (LUT exponent + 1/T weights)."""
    dt_bin = (t_max - t_min) / n_bins
    t_c = min(max(T, t_min), t_max)
    bin_f = (t_c - t_min) / dt_bin
    bin_f = min(bin_f, n_bins - 1)
    lo = int(bin_f)
    inv_lo = 1.0 / (t_min + lo * dt_bin)
    inv_hi = 1.0 / (t_min + (lo + 1) * dt_bin)
    w = (1.0 / t_c - inv_lo) / (inv_hi - inv_lo)
    ln_val = (1.0 - w) * (-Ea / (t_min + lo * dt_bin) / R_GAS) + w * (
        -Ea / (t_min + (lo + 1) * dt_bin) / R_GAS
    )
    return A * (T ** b) * math.exp(ln_val)


def _direct(T: float, Ea: float, A: float, b: float) -> float:
    return A * (T ** b) * math.exp(-Ea / (R_GAS * T))


def _walk(node, key):
    """Yield every value stored under `key` anywhere in a nested config."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and not isinstance(v, (dict, list)):
                yield v
            yield from _walk(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v, key)


def _num(v):
    """PyYAML reads `1e-4` as a STRING (YAML 1.1 wants a dot), so coerce."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def census(cfg_path: Path) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    consts = _numeric_constants(
        CONST_PY, ["EPS", "TAU_MIN", "OMEGA_BGK_MAX",
                   "OMEGA_SCALAR_MAX", "VELOCITY_LIMIT"])
    lut = _numeric_constants(CHEM_PY, ["ARRHENIUS_T_MIN", "ARRHENIUS_T_MAX",
                                       "ARRHENIUS_BINS"])

    space = cfg["spaceControl"]
    dx = float(space["DX"])
    dz_extent = [float(v) for v in space["geometry"]]
    dt = float(cfg["timeControl"]["DT"])
    nr, nz = int(round(dz_extent[0] / dx)), int(round(dz_extent[1] / dx))

    flow = cfg.get("flowProperties", {})
    basic = cfg.get("basic", {})
    tpf = cfg.get("thermalPropertiesFluid", {})
    tps = cfg.get("thermalPropertiesSolid", {})
    chem = cfg.get("chemicalProperties", {})

    def _val(block, key, default=None):
        node = block.get(key) if block else None
        if node is None:
            return default
        if isinstance(node, dict):
            return node.get("value", node.get("type"))
        return node

    nu = _num(_val(flow, "viscosity"))
    t_range_f = tpf.get("normalize", {}).get("Trange", [None, None])
    t_range_s = tps.get("normalize", {}).get("Trange", [None, None])

    def latt(D_phys: float) -> float:
        return D_phys * dt / dx ** 2

    rows: list[dict] = []

    # --- flow: Brinkman boundary layer / Darcy regime -----------------------
    # porosity / darcy / radius live in different sections (initialCondition.solid
    # vs geometry), so search the whole tree rather than guessing the layout.
    poro_vals = [v for v in (_num(x) for x in _walk(cfg, "porosity")) if v]
    eps = max(poro_vals) if poro_vals else 1.0
    darcy_vals = [v for v in (_num(x) for x in _walk(cfg, "darcy")) if v]
    darcy = max(darcy_vals) if darcy_vals else 0.0
    rad_vals = [v for v in (_num(x) for x in _walk(cfg, "radius")) if v]
    r_part = max(rad_vals) if rad_vals else None
    nu_lu = nu * dt / dx ** 2
    darcy_lu = darcy * dx ** 2
    beta = eps * nu_lu * darcy_lu
    delta = (nu_lu / beta) ** 0.5 if beta > 0 else float("inf")
    rw = r_part / dx if r_part else None
    rows.append({
        "quantity": "Darcy/Brinkman regime",
        "value": (f"nu_lu={nu_lu:.4g}  D_lu={darcy_lu:.4g}  beta={beta:.4g}  "
                  f"delta={delta:.4g} cells"
                  + (f"  lambda*R={rw / delta:.3g}" if rw and delta else "")),
        "gate": "V&V gate: delta>=4 for <5% amplitude; delta=1 -> 0.73..0.76 "
                "and not yet steady (tests/axisym/strict/"
                "test_guo2009_porous_brinkman_bounds.py)",
        "binds": ("STRUCTURAL deviation — the particle-interior velocity field "
                  "carries ~25% discretisation error at this delta"
                  if delta < 4 else "within the validated window"),
    })

    # --- _geq porous scale cap ----------------------------------------------
    geq_scale = 1.0 / eps if eps > 0 else float("inf")
    rows.append({
        "quantity": "_geq porous scale cap (1e6)",
        "value": f"scale=1/eps={geq_scale:.4g}",
        "gate": "cap binds only for eps < 1e-6 (near-solid cells)",
        "binds": "no" if geq_scale < 1e6 else "YES",
    })

    # --- velocity limiter ----------------------------------------------------
    rows.append({
        "quantity": "flow velocity limiter",
        "value": f"VELOCITY_LIMIT={consts['VELOCITY_LIMIT']:g} LU",
        "gate": "measured leg |v|max required (task: funds/velocity ledger); "
                "reported peaks 0.070 (ofalign) / 0.216 (S27.6 burst) LU",
        "binds": "needs measurement — margin vs 0.216 is 1.39x, so a hotter "
                "leg can silently enter the clamp",
    })

    # --- scalar tau / omega ---------------------------------------------------
    def scalar_row(name, D_phys, capped):
        d_lu = latt(D_phys)
        tau = 3.0 * d_lu + 0.5
        omega = 1.0 / tau
        tau_floor = (consts["TAU_MIN"] - 0.5) / 3.0
        omega_floor = ((1.0 / consts["OMEGA_SCALAR_MAX"]) - 0.5) / 3.0
        notes = []
        if d_lu < tau_floor:
            notes.append(f"TAU_MIN BINDS (D_lu<{tau_floor:.3e})")
        if capped and d_lu < omega_floor:
            notes.append(f"OMEGA_SCALAR_MAX BINDS (D_lu<{omega_floor:.4f})")
        return {
            "quantity": f"{name} relaxation",
            "value": (f"D={D_phys:.4g} m2/s  D_lu={d_lu:.4g}  tau={tau:.6g}  "
                      f"omega={omega:.6g}"
                      + ("  [omega capped at 1.95]" if capped
                         else "  [uncapped by design]")),
            "gate": (f"floors: tau>={consts['TAU_MIN']} (D_lu>={tau_floor:.3e}), "
                     f"omega<={consts['OMEGA_SCALAR_MAX']} "
                     f"(D_lu<={omega_floor:.4f})"),
            "binds": "; ".join(notes) if notes else "no (latent)",
        }

    tf_diff = _num(_val(tpf, "thermalDiff"))
    if tf_diff is not None:
        rows.append(scalar_row("TF (fluid T)", float(tf_diff), capped=False))
    ts_diff = _num(_val(tps, "thermalDiff"))
    if ts_diff is not None:
        rows.append(scalar_row("TS (solid T)", float(ts_diff), capped=False))
    for name, sp in (chem.get("species") or {}).items():
        if isinstance(sp, dict) and "diffusitivity" in sp and sp.get("type") == "fluid":
            d = _num(_val(sp, "diffusitivity"))
            if d is not None:
                rows.append(scalar_row(f"species {name}", float(d), capped=True))

    # --- TS mixture conductivity vs CONSTANT alpha ----------------------------
    solid_cond = tps.get("solidCond")
    td_type = (tps.get("thermalDiff") or {}).get("type")
    if solid_cond and td_type == "constant":
        cp = tps.get("solidCp") or {}
        rho_vals = [v for v in (_num(x) for x in _walk(cfg, "rho")) if v]
        rho_s = max(rho_vals) if rho_vals else None
        alpha = ({p: _num(solid_cond[p]) / (cp[p] * rho_s)
                  for p in solid_cond if p in cp} if rho_s else {})
        wood = float(ts_diff) if ts_diff is not None else 0.0
        rows.append({
            "quantity": "TS conductivity: mixture (declared) vs alpha (used)",
            "value": "  ".join(f"alpha_{p}={v:.3e}" for p, v in alpha.items())
                     + f"   but transport uses CONSTANT {wood:.4e}",
            "gate": "`_solid_diffusivity` consults the k/cp models ONLY in the "
                    "DERIVED branch; with thermalDiff.type=constant the "
                    "declared solidCond map is inert for transport",
            "binds": "MIXTURE kappa is DECORATIVE here; capacity mixture stays "
                     "live in the exchange/radiation sources => heat content "
                     "evolves while heat conduction does not",
        })

    # --- pyro mass-source T calibration --------------------------------------
    t_ref = float(basic.get("pyroMassSourceTCalib", 0.0) or 0.0)
    furnace_vals = [_num(v) for face in (cfg.get("boundaryCondition") or {}).values()
                    if isinstance(face, dict)
                    for v in ([face.get("thermalFluid", {}).get("value")]
                              if isinstance(face.get("thermalFluid"), dict) else [])]
    furnace = max((v for v in furnace_vals if v), default=688.0)
    if t_ref > 0:
        rows.append({
            "quantity": "pyroMassSourceTCalib",
            "value": (f"T_ref={t_ref:g} K, furnace={furnace:g} K  =>  x1.000 at "
                      f"T=T_ref, x{furnace / t_ref:.3f} at furnace T, x0 below 0 K"),
            "gate": "continuity injection scaled by max(T/T_ref, 0); species "
                    "and enthalpy books stay unscaled (_chemical.py:680)",
            "binds": (f"ACTIVE BY DESIGN — the rho book runs to "
                      f"x{furnace / t_ref:.2f} vs the species/enthalpy book at "
                      f"furnace T; the three books no longer share one mass "
                      f"identity"),
        })

    # --- chemistry rate law: rails, and the redundancy that replaced them ----
    band_lo = min(v for v in list(t_range_f) + list(t_range_s) if v is not None)
    band_hi = max(v for v in list(t_range_f) + list(t_range_s) if v is not None)
    ax_has_rails = bool(re.search(r"^ARRHENIUS_T_(MIN|MAX)\s*=",
                                  AX_CHEM_PY.read_text(encoding="utf-8",
                                                       errors="replace"),
                                  re.MULTILINE))
    shared_contained = (lut["ARRHENIUS_T_MIN"] <= band_lo
                        and band_hi <= lut["ARRHENIUS_T_MAX"])
    Ea_demo = 148000.0  # M1_wood_to_tar
    T_below = 250.0
    # What the RETIRED ax LUT did to a cold cell — the behaviour the
    # fix removes — and why the table bought nothing: in-domain it *is* the
    # direct rate.  Both numbers are computed against the old ax domain
    # [300, 2500]/50 bins, hardcoded here so a future edit of the shared file
    # cannot silently invalidate them.
    plateau = (_lut_replica(T_below, Ea_demo, 1.0, 0.0, 300.0, 2500.0, 50)
               / _direct(T_below, Ea_demo, 1.0, 0.0))
    in_band_worst = max(
        abs(_lut_replica(T, Ea, 1.0, 0.0, 300.0, 2500.0, 50)
            / _direct(T, Ea, 1.0, 0.0) - 1.0)
        for Ea in (117000.0, 148000.0, 161000.0)
        for T in [300.0 + 0.001 * i for i in range(0, 22000)]
    )
    rows.append({
        "quantity": "chemistry rate law: ax rails / shared 2D-3D LUT domain",
        "value": (f"ax: {'RAILS PRESENT (regression!)' if ax_has_rails else 'direct exp, none'}"
                  f"   shared LUT [{lut['ARRHENIUS_T_MIN']:g}, "
                  f"{lut['ARRHENIUS_T_MAX']:g}] K  vs this band "
                  f"[{band_lo:g}, {band_hi:g}] K"),
        "gate": (f"retired ax LUT: in-domain deviation vs direct exp = "
                 f"{in_band_worst:.3e} (table was redundant), cold plateau cost "
                 f"x{plateau:.3g} on M1 at {T_below:g} K.  ax now needs only "
                 f"T_floor > 0 K (_io.py::_check_chemistry_T_domain)"),
        "binds": ("AX RAILS ARE BACK — that is the behaviour the fix removed"
                  if ax_has_rails else
                  ("no ax clamp; shared 2D/3D coverage of this band: ok"
                   if shared_contained else
                   f"SHARED LUT DOES NOT COVER the band (rail {band_lo:g} K < "
                   f"{lut['ARRHENIUS_T_MIN']:g} K) — the same config run in "
                   f"2D/3D would plateau")),
    })

    return {"config": str(cfg_path.relative_to(ROOT)), "nr": nr, "nz": nz,
            "dx": dx, "dt": dt, "constants": consts, "lut": lut,
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("configs", nargs="*",
                    default=["configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    all_res = []
    for c in args.configs:
        res = census(Path(c) if Path(c).is_absolute() else ROOT / c)
        all_res.append(res)
        print(f"\n=== {res['config']}  ({res['nr']}x{res['nz']}, "
              f"dx={res['dx']:g}, dt={res['dt']:g}) ===")
        for row in res["rows"]:
            print(f"\n[{row['quantity']}]")
            print(f"   value : {row['value']}")
            print(f"   gate  : {row['gate']}")
            print(f"   verdict: {row['binds']}")
    if args.json:
        Path(args.json).write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
