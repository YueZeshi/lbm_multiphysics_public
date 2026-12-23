"""Check that per-species solid ``thermal`` cp/k reach the 2D/3D mixture book.

Background: ``chemicalProperties.species.<name>.thermal.{capacity,conductivity}``
was applied only on ``LBM_ax`` (the loader gates it on
``hasattr(lb, "set_solid_cp_species")``), so a 2D/3D config with
``thermalPropertiesSolid: {capacity,conductivity}: mixture`` silently kept the
constructor defaults (cp 100 J/kgK, k 1 W/mK).  This probe loads a config up to
``SimulationRunner._load_all`` (no stepping, no kernel compile) and prints the
species table, the TS mixture model and the resulting mass capacities.

Usage (repo root, after ``make setup``)::

    .venv/Scripts/python.exe scripts/experiments/_park6_3d_species_check.py \
        -c configs/park6_3d_2026-11-01/T633_park6_3d.yaml

Exit 0 = every species with a ``thermal`` mapping carries the configured value.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", required=True, help="YAML config path")
    ap.add_argument(
        "--arch",
        default="cpu",
        choices=("cpu", "gpu", "cuda", "vulkan"),
        help="override basic.arch (default cpu: this probe never launches a kernel, "
        "so it must not grab the CUDA context of a running simulation)",
    )
    args = ap.parse_args(argv)

    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    logger = logging.getLogger("species_check")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False

    cfg = load_config(Path(args.config), plain=True)
    cfg.setdefault("basic", {})["arch"] = args.arch
    runner = SimulationRunner(cfg, logger)
    # ``mode`` is normally set by ``run()``; ``_load_all`` reads it while staging the
    # output control (verify keeps writes off), so pin it before loading.
    runner.mode = "verify"
    runner._load_all()  # build + load properties, no init_simulation / stepping
    lb = runner.lb

    species = getattr(lb, "species", None) or getattr(lb, "species_objs", [])
    ts = lb.TS
    print("\n=== TS (solid) models ===")
    for attr in ("capacity_model", "conductivity_model", "thermal_diff_model"):
        model = getattr(ts, attr, None)
        print(f"  {attr}: {getattr(model, 'name', model)}")
    print(f"  flat ax-style TS_capacity_model: "
          f"{getattr(lb, 'TS_capacity_model', '<absent, uses lb.TS.capacity_model>')}")

    print("\n=== species (state / FIX / cp book / k book) ===")
    print(f"  {'name':<14}{'state':<8}{'FIX':<6}{'thermo':<10}{'capa':>10}{'unit':<8}"
          f"{'cp_m':>10}{'cond_model':<10}{'cond':>8}")
    expected = {"wood": (1800.0, 0.2046), "intermediate": (1054.0, 0.0936),
                "char": (1054.0, 0.0936)}
    bad = []
    for sp in species:
        name = getattr(sp, "name", "?")
        state = getattr(sp, "state", None)
        state_name = getattr(state, "name", state)
        fix = bool(getattr(sp, "fix", getattr(sp, "FIX", False)))
        if getattr(sp, "is_solid", False):
            state_name = "solid"
        thermo = getattr(sp, "thermo_model", None)
        thermo_name = getattr(thermo, "name", thermo)
        capa = float(getattr(sp, "capa", float("nan")))
        unit = getattr(sp, "unit", None)
        unit_name = getattr(unit, "name", unit)
        cond_model = getattr(sp, "cond_model", None)
        cond_name = getattr(cond_model, "name", cond_model)
        cond = float(getattr(sp, "cond", float("nan")))
        # capacity_m = capacity_mole / molemass; unit=MASS multiplies capa by molemass
        # before that division (common/_specie_base.py:77-78,160-161) => cp_m == capa.
        molemass = float(getattr(sp, "molemass", float("nan")))
        if unit_name == "MASS":
            cp_m = capa
        else:
            cp_m = capa / molemass if molemass else float("nan")
        print(f"  {name:<14}{str(state_name):<8}{str(fix):<6}{str(thermo_name):<10}"
              f"{capa:>10.4g}{str(unit_name):<8}{cp_m:>10.4g}"
              f"{str(cond_name):<10}{cond:>8.4g}")
        exp = expected.get(name)
        if exp is not None and (abs(capa - exp[0]) > 1e-9 or abs(cond - exp[1]) > 1e-9):
            bad.append((name, capa, exp[0], cond, exp[1]))

    if bad:
        print("\nFAIL: species thermal map did not reach the mixture book:")
        for name, capa, want_cp, cond, want_k in bad:
            print(f"  {name}: cp {capa:.6g} (want {want_cp:g}), "
                  f"k {cond:.6g} (want {want_k:g})")
        return 1
    print("\nOK: species thermal capacity/conductivity match the config map")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
