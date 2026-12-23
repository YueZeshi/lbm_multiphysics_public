"""Audit the 736 K T03 product-yield budget with corrected gas-source units.

Usage (LBM venv, from repo root):
    python -X utf8 scripts/experiments/audit_t03_product_yield_budget.py \
        --checkpoint runs/cf_t03_2026-12-03_speciesfix/checkpoint_T736_p3 \
        --out _tmp/t03_product_yield_budget.json

Solid products are read from cell inventories; gas products are time-integrated
from the per-step mass-fraction source sp_dS multiplied by lam=P0/(R*T_f).
This is the product-yield (reaction stoichiometry) book, not the rho-flux
ledger and not the species inventory sum phi/rho.
"""
import argparse, json, math, os, re
from pathlib import Path
import numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dx", type=float, default=0.001)
    p.add_argument("--dt", type=float, default=0.0025)
    p.add_argument("--nr", type=int, default=54)
    p.add_argument("--r-spec", type=float, default=8.314462618 / 0.0280134)
    p.add_argument("--p0", type=float, default=100000.0)
    p.add_argument("--tv-ref", type=float, default=250.0)
    p.add_argument("--tv-scale", type=float, default=2050.0)
    p.add_argument("--target-times", default="0,30,100,255,400,650")
    p.add_argument("--raw-gas-source", action="store_true",
                   help="legacy caliber: sp_dS treated as kg/m3")
    p.add_argument("--species-source-book", choices=("legacy", "flow"),
                   default="legacy",
                   help="legacy: sp_dS = physical source / lambda; flow: "
                        "sp_dS = physical source / rho_phys (ax "
                        "gasState.speciesSourceBook: flow)")
    return p.parse_args()

def main():
    a = parse_args()
    ck = Path(a.checkpoint)
    rad = (np.arange(a.nr) + 0.5) * a.dx
    vol = (2.0 * math.pi * rad * a.dx * a.dx)[:, None]
    def integ(field):
        return float(np.sum(field * vol))
    def source_fields(z):
        tf = a.tv_ref + z["TF_S"] * a.tv_scale
        lam = 1.0 if a.raw_gas_source else a.p0 / (a.r_spec * np.maximum(tf, 1.0))
        # Recover the physical gas-source increment from the stored species dS.
        # legacy ax writes dS_phys/lambda; speciesSourceBook: flow writes
        # dS_phys/rho_phys = dS_phys/(rho_lattice*lambda).
        divisor_scale = lam if a.species_source_book == "legacy" else z["rho"] * lam
        return {"tar": z["specie_tar_dS"] * divisor_scale,
                "syn": z["specie_syngas_dS"] * divisor_scale,
                "drho": z["drho"]}
    frames = []
    for p in ck.glob("step_*.npz"):
        m = re.match(r"step_(\d+)\.npz$", p.name)
        if m:
            frames.append((int(m.group(1)), p))
    frames.sort()
    if not frames:
        raise SystemExit("no checkpoint frames in " + str(ck))
    acc = {"tar": 0.0, "syn": 0.0, "drho": 0.0}
    prev = None
    rows = []
    for step, path in frames:
        z = np.load(path)
        cur = source_fields(z)
        if prev is not None:
            n = step - prev[0]
            for k in acc:
                acc[k] += integ((cur[k] + prev[1][k]) * 0.5) * n
        prev = (step, cur)
        rows.append({"t": float(z["t"]), "step": step,
            "wood": integ(z["specie_wood_S"]),
            "char": integ(z["specie_char_S"]),
            "inter": integ(z["specie_intermediate_S"]),
            "tar": acc["tar"], "syn": acc["syn"], "drho": acc["drho"]})
    w0 = rows[0]["wood"]
    targets = [float(x) for x in a.target_times.split(",") if x.strip()]
    out_rows = []
    for target in targets:
        row = min(rows, key=lambda r: abs(r["t"] - target))
        consumed = w0 - row["wood"]
        products = row["char"] + row["inter"] + row["tar"] + row["syn"]
        out_rows.append({"target_t": target, "t": row["t"], "step": row["step"],
            "wood_consumed": consumed, "char": row["char"], "intermediate": row["inter"],
            "tar_corrected": row["tar"], "syngas_corrected": row["syn"],
            "product_sum": products,
            "closure_pct": 100.0 * products / consumed if consumed > 1e-12 else None,
            "integrated_drho": row["drho"],
            "gas_source_vs_drho_pct": 100.0 * (row["tar"] + row["syn"] - row["drho"]) / row["drho"] if abs(row["drho"]) > 1e-12 else None})
    report = {"checkpoint": str(ck), "dx": a.dx, "dt": a.dt, "nr": a.nr,
        "r_spec": a.r_spec, "p0": a.p0, "tv_ref": a.tv_ref, "tv_scale": a.tv_scale,
        "frames": len(rows), "gas_source_caliber": "raw" if a.raw_gas_source else "corrected",
        "species_source_book": a.species_source_book,
        "rows": out_rows}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out, "frames", len(rows))
    for row in out_rows:
        if row["closure_pct"] is not None:
            print("PRODUCT", row["t"], row["closure_pct"], row["gas_source_vs_drho_pct"])

if __name__ == "__main__":
    main()
