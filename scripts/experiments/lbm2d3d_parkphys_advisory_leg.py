"""Config-path leg: does the migrated advisory speak on the archived 3D failure?

The one-step-map bench (``lbm2d3d_darcy_one_step_map_probe.py``) measures the
edge, and the census (``lbm2d3d_explicit_drag_beta_census.py``) reads it off the
yaml.  This script closes the third corner: it drives the **real config path**
(``_config_loader`` + ``SimulationRunner``) for ONE step and reports whether the
advisory actually reaches that run.

Why one step is the right probe: the advisory fires at the first ``step()``
(host numpy, once-latched), so a single-step run exercises the whole entry
chain -- ``porousMedia.darcy`` LU fill -> ``solid`` mask from the geometry zone
-> ``set_viscosity`` -> ``eos: incompressible`` -> the provability gates --
without touching a single field (warning-only, so archived trajectories stay
bit-identical).

The target is ``configs/park_macro_3d_688_parkphys.yaml``, whose archived run
exploded at step 6 (````
SS16.1).  Its documented numbers:
DX = DT = 1e-3, nu = 1.5e-5 => nu_lu = 1.5e-2;  darcy = 6.0e10 m^-2
=> coef_LU = 6e4;  porosity = 0.4
=> beta = 0.4 * 1.5e-2 * 6e4 = **360**, 180x past the measured edge of 2.

Read this as a reachability check, not as the criterion: the criterion content
stays with the map bench.  Run serialized (it JITs the 3D kernels):

    OMP_NUM_THREADS=1 ... .venv/Scripts/python.exe \
        scripts/experiments/lbm2d3d_parkphys_advisory_leg.py
"""

import warnings

import yaml

from LBM.app import run_case

CFG = "configs/park_macro_3d_688_parkphys.yaml"
MARKER = "beta = eps*nu_lu*coefDarcy_lu"

with open(CFG, encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    run_case(cfg, steps=1, mode="verify")
    hits = [
        w
        for w in caught
        if issubclass(w.category, RuntimeWarning) and MARKER in str(w.message)
    ]

print(f"ADVISORY-LEGS cfg={CFG} n_runtime_warnings={len(hits)}")
for w in hits:
    print("  " + str(w.message).replace("\n", " "))
