"""Diagnostic: is the Stefan-flow switch reaching the kernel, and is drho live?"""

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, cpu_max_num_threads=1)

from LBM.app import run_case  # noqa: E402

BASE = "configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"


def load_base():
    import yaml
    with open(BASE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _deep_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def quiet(cfg):
    cfg["outputControl"]["vtk"]["interval"] = 1e18
    cfg["outputControl"]["log"]["interval"] = 1e18
    cfg["outputControl"]["checkpoint"]["enabled"] = False
    cfg["outputControl"]["snapshot"]["interval"] = 1e18
    cfg["sampling"]["interval"] = 1e18
    cfg["sampling"]["clear"] = False
    return cfg


def probe(name, mod, steps):
    print(f"=== {name} ===", flush=True)
    cfg = quiet(_deep_merge(load_base(), mod))
    cfg["basic"]["name"] = f"diag_{name}"
    lb = run_case(cfg, steps=0, mode="verify")
    print(f"  _stefan_on      = {lb._stefan_on!r}", flush=True)
    print(f"  _stefan_vmax    = {lb._stefan_vmax!r}", flush=True)
    print(f"  _pyro_mass_source_strict = {lb._pyro_mass_source_strict!r}", flush=True)
    print(f"  strict_flow     = {lb.strict_flow!r}", flush=True)
    print(f"  _gas_p0         = {lb._gas_p0!r}", flush=True)
    print(f"  _pyro_projection= {lb._pyro_projection!r}", flush=True)
    for s in range(1, steps + 1):
        lb.step()
        if s in (1, 5, 20, 100):
            drho = np.asarray(lb.drho.to_numpy(), dtype=np.float64)
            solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
            wood = None
            for sp in lb.species:
                if sp.name == "wood":
                    wood = float(np.asarray(sp.S.to_numpy(), dtype=np.float64).sum())
            # solid gradient magnitude on the pore cells
            gr = np.diff(solid, axis=0, append=solid[-1:, :]) * 0.5
            gz = np.diff(solid, axis=1, append=solid[:, -1:]) * 0.5
            gm = np.sqrt(gr * gr + gz * gz)
            pore = solid > 0.05
            print(f"  step {s:4d}: drho[nz] {int((drho != 0).sum()):6d} "
                  f"drho[max] {float(np.abs(drho).max()):.3e} "
                  f"|grad solid|[max] {float(gm.max()):.3f} "
                  f"pore cells {int(pore.sum()):6d} "
                  f"wood {wood:.6e}", flush=True)


probe("baseline", {}, 100)
probe("stefan", {"basic": {"stefanFlow": True}}, 100)
