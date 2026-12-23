"""Role:
    Integrate inlet/outlet species fluxes from stored checkpoints into a ledger CSV.
Callers:
    manual only -- `.venv/bin/python scripts/experiments/outlet_flux_ledger.py --run <run dir> --out <csv>`.

Why
---
The Park6 histories record field sums but no boundary flux book, so a product that
leaves the domain is invisible.  This reads the paired checkpoints (read-only, safe
while a guarded run is active), samples the plane just inside each open face and
integrates ``u_x * (S or S*rho) * dx`` per species.  The boundary column itself is
excluded on purpose: it carries the boundary condition state, not the interior solution.
The form (concentration vs mass_fraction) is read from the checkpoint's ``species_form``.
All values are solver units, not kg or mol.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def _checkpoints(run: Path) -> list[Path]:
    pat = re.compile(r"^step_(\d+)\.npz$")
    files = [p for p in (run / "checkpoints").iterdir() if pat.match(p.name)]
    return sorted(files, key=lambda p: int(pat.match(p.name).group(1)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=100, help="use every Nth checkpoint")
    ap.add_argument("--species", default="wood,intermediate,tar,syngas,char,N2")
    a = ap.parse_args()
    run = a.run.resolve()
    dx = float(json.loads((run / "run_config.json").read_text(encoding="utf-8"))["dx_m"])
    dt = float(json.loads((run / "run_config.json").read_text(encoding="utf-8"))["dt_s"])
    files = _checkpoints(run)[:: max(1, a.stride)]
    if not files:
        raise ValueError(f"no checkpoints under {run}")
    names = [s.strip() for s in a.species.split(",") if s.strip()]
    rows = []
    for path in files:
        z = np.load(path)
        step = int(re.findall(r"(\d+)", path.stem)[0])
        rho = z["rho"][:, :, 0]
        ux = z["v"][:, :, 0, 0]
        form = str(np.asarray(z["species_form"]).reshape(-1)[0]) if "species_form" in z.files else "concentration"
        row = {"step": step, "time_s": step * dt, "species_form": form}
        for plane, sign, label in ((1, 1.0, "inlet"), (-2, 1.0, "outlet")):
            face_ux = ux[plane]
            row[f"{label}_mass_flux"] = float(np.sum(face_ux) * dx)
            for name in names:
                key = f"specie_{name}_S"
                if key not in z.files:
                    continue
                s = z[key][:, :, 0][plane]
                value = s if form.startswith("concentration") else s * rho[plane]
                row[f"{label}_{name}"] = float(np.sum(np.maximum(face_ux, 0.0) * value) * dx)
        rows.append(row)
    cols = list(rows[0].keys())
    for r in rows:
        for c in cols:
            r.setdefault(c, float("nan"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    t = np.array([r["time_s"] for r in rows])
    summary = {"checkpoints": len(rows), "t_range_s": [float(t[0]), float(t[-1])], "species_form": rows[-1]["species_form"]}
    for name in names:
        for label in ("inlet", "outlet"):
            key = f"{label}_{name}"
            if key in cols:
                y = np.array([r[key] for r in rows])
                summary[f"cumulative_{key}"] = float(np.trapezoid(y, t))
    (a.out.parent / (a.out.stem + "_summary.json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
