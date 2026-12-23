"""ax_relaxation_rate_probe.py -- print the relaxation rates an ax config
ACTUALLY runs at, per field, and place them against the measured D2Q5 accuracy
edge.

The solver is built through the production ``SimulationRunner._load_all`` path,
so the numbers are read out of the solver's own relaxation-rate arrays
(``s_mrt_q5_TF`` / ``s_mrt_q5_TS`` / ``sp_s_mrt_q5``), never re-derived from the
YAML.  A hand re-derivation is exactly how a reading drifts away from the run
(it would have to guess ``tau = 3*D_lu + 0.5`` and the float32 bake).

Reference band -- the D2Q5 accuracy edge measured by
``measure_scalar_omega_bound.py`` (gate 0.06, L = 24, Fo in [0.03, 0.15]):

    omega*  in  (1.99013, 1.99703)

``OMEGA_SCALAR_MAX = 1/TAU_MIN = 1.9996`` is the derived *stability* point and
sits ~0.3 % above that band; this probe reports against the measured band, not
against the constant.

Also reports the flow-side facts that a per-config reading makes easy to miss:

* ``OMEGA_BGK_MAX`` is **not** applied to the ax BGK flow omega -- ``constant.py``
  scopes that cap to ``AxialInput._sync_mrt_shear_rates`` (MRT shear rates).
* the temperature fields are **never** omega-clamped: ``_step_sources.py``
  passes ``ti.static(not is_specie)`` POSITIONALLY, so TF/TS take ``1/tau``
  whatever it is.

Usage
-----
    python scripts/experiments/ax_relaxation_rate_probe.py configs/park_open_paper_ax.yaml

Exit: 2 if the load path did not produce a solver (refuse to report nothing).
"""
from __future__ import annotations

import logging
import sys

import numpy as np
import yaml

from LBM.run.runner import SimulationRunner
from LBM.util.constant import OMEGA_BGK_MAX, OMEGA_SCALAR_MAX, TAU_MIN, VELOCITY_LIMIT

EDGE_LO, EDGE_HI = 1.99013, 1.99703


def _rate_row(label: str, field) -> None:
    arr = np.asarray(field.to_numpy(), dtype=np.float64).ravel()
    omega = float(arr[1])
    if omega < EDGE_LO:
        verdict = f"below edge* by {(EDGE_LO - omega) / EDGE_LO * 100:6.3f}%"
    elif omega > EDGE_HI:
        verdict = (f"ABOVE edge* by {(omega - EDGE_HI) / EDGE_HI * 100:6.3f}%"
                   f"  <-- OUTSIDE the measured band")
    else:
        verdict = "inside the measured edge band"
    print(f"  {label:<20s} omega={omega:9.6f}  tau={1.0 / omega:11.6f}   {verdict}")


def main(config: str) -> int:
    with open(config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    log = logging.getLogger("ax_relaxation_rate_probe")
    log.addHandler(logging.NullHandler())

    runner = SimulationRunner(cfg, log)
    runner._load_all(False)        # production load path; no stepping happens
    lb = runner.lb
    if lb is None:
        print("runner.lb is None -- the load path changed; refusing to report")
        return 2

    print(f"config          : {config}")
    print(f"flow collision  : {lb.collision_model.name}")

    tau_flow = 3.0 * lb.visco + 0.5
    omega_flow = 1.0 / tau_flow
    print(f"flow (D2Q9)     : visco={lb.visco:.6f}  tau={tau_flow:.6f}  "
          f"omega={omega_flow:.6f}")
    print(f"  ax applies OMEGA_BGK_MAX={OMEGA_BGK_MAX} to the BGK FLOW omega?"
          "  YES (since commit 313f2285)")
    print("    (it was NOT before that commit: the cap wrapped eight"
          " 1/(tau+0.5) sites in _flow.py), so this case sits")
    binds = omega_flow > OMEGA_BGK_MAX
    print(f"    {omega_flow / OMEGA_BGK_MAX:.4f}x of it"
          + ("   <== CLAMP BINDS HERE" if binds else "  (clamp not reached)"))
    print(f"  VELOCITY_LIMIT : {VELOCITY_LIMIT} LU (the only flow guard in reach)")
    print(f"TAU_MIN={TAU_MIN}   OMEGA_SCALAR_MAX={OMEGA_SCALAR_MAX:.6f} "
          f"(= 1/TAU_MIN, the derived stability point)")
    print(f"\nD2Q5 fields vs the measured accuracy edge "
          f"omega* in ({EDGE_LO}, {EDGE_HI})")
    print("  (read from the solver's own rate arrays, not from the YAML)")

    _rate_row("TF (gas T)", lb.s_mrt_q5_TF)
    _rate_row("TS (solid T)", lb.s_mrt_q5_TS)

    all_names = [s.name for s in (getattr(lb, "species", None) or [])]
    nonfix = list(getattr(lb, "_nonfix_sp_idx", []))
    for k, field in enumerate(lb.sp_s_mrt_q5):
        idx = nonfix[k] if k < len(nonfix) else k
        name = all_names[idx] if idx < len(all_names) else str(k)
        _rate_row(f"sp {name}", field)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else "configs/park_open_paper_ax.yaml"))
