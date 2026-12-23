"""What does each species-diffusion FORM actually store?  (storage-level probe)

WHY.  `LBM.run.runner._species_mass_totals` computes the gas total as `sum(S * rho)` and its
docstring states the 2D/ax assumption: "2D 用 S·rho（S=phi/rho）" -- i.e. it assumes the stored
field is the MASS FRACTION.  That is the mass-fraction form's convention; the concentration
form stores the inventory C = rho*Y, so for it the same expression carries an extra rho (the
axisym normalisation rho_cfg = 1.0 hides this until the density excursion is large).  So a
ledger reading cannot, on its own, tell "the field collapsed" from "the instrument read it in
the other convention".  This probe prints the stored arrays themselves: per species the fix
flag, sum(S), sum(S*rho), min/max(S), plus the density's own range.

Usage:
    $env:PYTHONPATH = "src"
    python scripts/experiments/ax_species_form_storage_probe.py --config <cfg> --steps 2000

ASCII output only; no plotting; one process per tree.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from LBM.run.runner import SimulationRunner

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    log = logging.getLogger("storage_probe")
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.setLevel(logging.WARNING)          # the loader's chatter is not the measurement

    import LBM
    print(f"[probe] tag={args.tag}  LBM from {LBM.__file__}")
    form = (cfg.get("chemicalProperties") or {}).get("diffusionForm", "<omitted>")
    print(f"[probe] diffusionForm = {form}  steps = {args.steps}")

    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    def dump(label: str) -> None:
        rho = lb.rho.to_numpy()
        print(f"[probe] {label}: rho min={rho.min():.4f} mean={rho.mean():.4f} max={rho.max():.4f}")
        for sp in lb.species:
            s = sp.S.to_numpy()
            print(
                f"[probe]   {sp.name:<13} fix={bool(getattr(sp, 'fix', False))!s:<5} "
                f"sum(S)={s.sum():12.4f}  sum(S*rho)={(s * rho).sum():12.4f}  "
                f"S min={s.min():.3e} max={s.max():.3e}"
            )

    dump("t0")
    for n in range(args.steps):
        runner._apply_ramps(lb)
        lb.step()
    dump(f"t{args.steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
