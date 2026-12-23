"""Role:
    Read-only one-step zero-mode diagnostic for the R25 axial orifice checkpoint.
Callers:
    Manual audit only; it restores a checkpoint and runs one production AB step.

This deliberately does not edit or wrap the production kernel sequence. The
collision/source split is not captured exactly because an independent Taichi
expression may contract floating-point operations differently.
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CONFIG = ROOT / "configs/ax_jet_R15mm_bore_r2_5mm.yaml"
CHECKPOINT = ROOT / "tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/branch_checkpoint.npz"
OUT = ROOT / "tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/zero_mode_collision_audit.json"
BANDS = [(40, 80), (80, 160), (160, 240), (240, 360), (360, 480),
         (480, 600), (600, 720), (720, 840), (840, 920)]


def _stats(values):
    flat = np.asarray(values, dtype=np.float64).ravel()
    return {"fsum": float(np.sum(flat, dtype=np.float64)),
            "sumabs": float(np.sum(np.abs(flat), dtype=np.float64)),
            "count": int(flat.size)}


def main():
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite audit receipt: {OUT}")
    cfg = load_config(str(CONFIG), plain=True)
    dx = float(cfg["spaceControl"]["DX"])
    cfg["spaceControl"]["geometry"][0] = 121.0 * dx
    plate = cfg["geometry"]["zone_plate"]
    rout = 122.5 * dx
    plate["center"][0] = (0.0025 + rout) / 2.0
    plate["size"][0] = rout - 0.0025
    cfg["basic"]["arch"] = "cpu"
    runner = SimulationRunner(cfg, logging.getLogger("r25_zero_mode_audit"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    with np.load(CHECKPOINT, allow_pickle=False) as data:
        if int(data["step"]) != 400000 or data["G_comp"].dtype != np.float32:
            raise ValueError("expected checkpoint step=400000 and f32 populations")
        if not np.array_equal(data["solid"], lb.solid.to_numpy() > 0):
            raise ValueError("checkpoint solid mask does not match restored geometry")
        saved = {key: data[key].copy() for key in data.files}
    for field, key in (("rho", "rho"), ("v", "v_lu"), ("v_raw", "v_raw"),
                       ("G_comp", "G_comp"), ("G_buffer", "G_buffer"),
                       ("t", "t"), ("even_step", "even_step")):
        getattr(lb, field).from_numpy(saved[key])
    lb.tLattice = int(saved["step"])
    fluid = ~(lb.solid.to_numpy() >= 1)
    before = lb.G_comp.to_numpy().copy()
    lb.flow.ab_step_fluid()
    streamed = lb.G_buffer.to_numpy().copy()
    bands = []
    for start, stop in BANDS:
        mask = fluid.copy()
        mask[:, :start] = False
        mask[:, stop:] = False
        delta = (streamed.astype(np.float64) - before.astype(np.float64))[mask]
        bands.append({"z_start": start, "z_stop": stop,
                      "combined_production_population_delta": _stats(delta)})
    lb.flow.apply_flow_BC()
    bounded = lb.G_buffer.to_numpy().copy()
    endpoint = (bounded.astype(np.float64) - before.astype(np.float64))[fluid]
    result = {
        "diagnostic_only": True,
        "causal_claim": False,
        "case": "R25 orifice saved checkpoint",
        "checkpoint_step": 400000,
        "precision": "f32",
        "geometry_mask_matches_checkpoint": True,
        "source_mass_projection": bool(lb._source_mass_projection),
        "population_measure": "unweighted G=r*f population sums; not a physical mass integral",
        "flow_zero_mode_formula": "BGK predicted local collision/source sum = (1 - 0.5*omega) * sum(S); formula only, not measured",
        "requested_components": {
            "collision_source_pre_stream": "NOT captured; no independent replica accepted as bitwise equal",
            "axial_face_flux_and_radial_links": "not separated; included in combined production endpoint",
            "wall_axis_solid_links": "not separated; included in combined production endpoint"
        },
        "bands": bands,
        "global_combined_production_delta_pre_boundary": _stats((streamed.astype(np.float64) - before.astype(np.float64))[fluid]),
        "global_boundary_delta": _stats((bounded.astype(np.float64) - streamed.astype(np.float64))[fluid]),
        "global_endpoint_delta_after_boundary": _stats(endpoint),
        "limitations": [
            "No production kernel sequence was modified; one production AB fluid step and boundary update were invoked.",
            "No post-collision field capture means source projection and collision increments are not numerically measured.",
            "Inverse streaming was rejected because axis specular mapping, solid bounce-back, outer-wall stamps, and periodic z links make destination inversion non-unique or boundary-overwritten.",
            "Endpoint sums are diagnostic population statistics, not a physical conservation proof or causal explanation of long-time drift."
        ]
    }
    with OUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
