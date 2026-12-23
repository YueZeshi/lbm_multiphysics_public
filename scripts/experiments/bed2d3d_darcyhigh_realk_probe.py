"""Probe: 2D bed geometry, real-wood K, explicit `darcy` vs implicit `darcy-high`.

Question the probe answers
--------------------------
The shipped 2D sweep configs sit at ``darcy = 1e7 m^-2`` (beta = eps*nu_lu*coef_lu
= 0.12) precisely because the explicit lane dies near beta ~ 2. Real wood is
K ~ 1e-13 m^2, i.e. ``darcy = 1e13`` -> beta ~ 90, six orders out of reach on the
explicit lane. Does the new 2D DARCY_HIGH lane carry that config through the full
YAML path on the actual bed geometry (PLIC disks, periodic transverse, inlet /
outlet), and does the explicit lane really die on the same case?

Method
------
Load ``configs/bed2d_flow_dp10.yaml``, patch ``initialCondition.solid.bed``:
  A) porousModel: darcy       darcy: 1e13   (expect blow-up)
  B) porousModel: darcy-high  darcy: 1e13   (expect finite)
Run 400 steps each; report max|u|, rho range, finite flags.

Caveat baked into the reading (do NOT forget it when quoting numbers): the inlet
is a fixed 1 mm/s velocity BC and the bed is 1e-13 m^2, so the physical steady
state needs dp/dx ~ 9e5 Pa/m (~5e4 Pa over this 56 mm domain) which a
weakly-compressible lattice carrier cannot hold. B therefore demonstrates
*stability of the lane*, not a converged pressure drop: rho will drift upward as
the inlet keeps feeding a nearly impermeable bed. A converged real-K leg needs
body-force / pressure-driven closure (or eos: incompressible), not this smoke.
"""

from __future__ import annotations

import copy
import logging
import pathlib
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from LBM.app import run_case  # noqa: E402

STEPS = 400


def _patched(model: str, cfg_name: str = "bed2d_flow_dp10.yaml") -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / cfg_name).read_text("utf-8"))
    cfg = copy.deepcopy(cfg)
    bed = cfg["initialCondition"]["solid"]["bed"]
    bed["porousModel"] = model
    bed["darcy"] = 1.0e13
    cfg["basic"]["name"] = f"probe_{cfg_name[:-5]}_{model}_k1e13"
    return cfg


def _leg(model: str, cfg_name: str) -> None:
    cfg = _patched(model, cfg_name)
    logger = logging.getLogger(f"probe.{cfg_name}.{model}")
    logger.setLevel(logging.INFO)
    try:
        lb = run_case(cfg, steps=STEPS, logger=logger)
    except Exception as exc:  # noqa: BLE001 - the point is to classify the failure
        print(f"  [{cfg_name[:-5]:22s} {model:11s}] RAISED "
              f"{type(exc).__name__}: {exc}")
        return
    v = np.asarray(lb.v.to_numpy(), dtype=float)
    rho = np.asarray(lb.rho.to_numpy(), dtype=float)
    finite = bool(np.all(np.isfinite(v)) and np.all(np.isfinite(rho)))
    print(
        f"  [{cfg_name[:-5]:22s} {model:11s}] finite={finite} "
        f"max|u|={np.abs(v).max():.4g} "
        f"rho=[{rho.min():.6g}, {rho.max():.6g}] "
        f"coefDarcy_max={np.asarray(lb.coefDarcy.to_numpy()).max():.4g}"
    )


CASES = (
    ("bed2d_flow_dp10.yaml", ("darcy", "darcy-high")),
    ("bed3d_flow_dp22.yaml", ("darcy", "darcy-high")),
)

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    print(f"2D/3D bed, darcy = 1e13 m^-2 (K = 1e-13 m^2), {STEPS} steps")
    for cfg_name, models in CASES:
        for model in models:
            _leg(model, cfg_name)
