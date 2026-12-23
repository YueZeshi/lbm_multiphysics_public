"""Role:
    Measure one-step internal population-link fluxes from the saved R25 orifice checkpoint.
Callers:
    Manual R25 conservation audit; no production solver kernel is modified.
"""
import json
import logging
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CONFIG = ROOT / "configs/ax_jet_R15mm_bore_r2_5mm.yaml"
CHECKPOINT = ROOT / "tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/branch_checkpoint.npz"
OUT = ROOT / "tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/population_mass_ledger.json"


def main():
    cfg = load_config(str(CONFIG), plain=True)
    dx = float(cfg["spaceControl"]["DX"])
    cfg["spaceControl"]["geometry"][0] = 121.0 * dx
    plate = cfg["geometry"]["zone_plate"]
    rout = 122.5 * dx
    plate["center"][0] = (0.0025 + rout) / 2.0
    plate["size"][0] = rout - 0.0025
    cfg["basic"]["arch"] = "cpu"
    runner = SimulationRunner(cfg, logging.getLogger("r25_link_ledger"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    with np.load(CHECKPOINT, allow_pickle=False) as d:
        if int(d["step"]) != 400000 or d["G_comp"].dtype != np.float32:
            raise ValueError("unexpected checkpoint step or precision")
        if not np.array_equal(d["solid"], lb.solid.to_numpy() > 0):
            raise ValueError("checkpoint geometry mismatch")
        saved = {k: d[k].copy() for k in d.files}
    for field,key in (("rho","rho"),("v","v_lu"),("v_raw","v_raw"),
                      ("G_comp","G_comp"),("G_buffer","G_buffer"),("t","t"),("even_step","even_step")):
        getattr(lb,field).from_numpy(saved[key])
    lb.tLattice=int(saved["step"])
    solid=lb.solid.to_numpy()>=1
    fluid=~solid
    G0=lb.G_comp.to_numpy().copy()
    E=lb.e9.to_numpy()
    flux_scale=2*np.pi*lb.dx**2*60e6/lb.dt
    mass_scale=2*np.pi*lb.dx**2*60e6
    bands=[(40,80),(80,160),(160,240),(240,360),(360,480),(480,600),(600,720),(720,840),(840,920)]
    lb.flow.ab_step_fluid()
    streamed=lb.G_buffer.to_numpy().copy()
    def face_flux(j):
        # Count values in the actual destination slots after production streaming.
        # In +z, donor plane is j and destination plane j+1; vice versa for -z.
        outflow=0.0; inflow=0.0
        for k in range(9):
            dz=int(E[k,1])
            if dz==1:
                dest=j+1
                rr=np.arange(lb.nr)+int(E[k,0])
                valid=(rr>=0)&(rr<lb.nr)
                rr=rr[valid]
                mask=fluid[rr,dest]
                outflow+=float(np.sum(streamed[rr[mask],dest,k].astype(np.float64)))
            elif dz==-1:
                dest=j
                rr=np.arange(lb.nr)+int(E[k,0])
                valid=(rr>=0)&(rr<lb.nr)
                rr=rr[valid]
                mask=fluid[rr,dest]
                inflow+=float(np.sum(streamed[rr[mask],dest,k].astype(np.float64)))
        return (outflow-inflow)*flux_scale
    results=[]
    for a,b in bands:
        mask=fluid.copy(); mask[:,:a]=False; mask[:,b:]=False
        mass_before=float(np.sum(G0.astype(np.float64)[mask])*mass_scale)
        mass_after_stream=float(np.sum(streamed.astype(np.float64)[mask])*mass_scale)
        qin=face_flux(a-1); qout=face_flux(b-1)
        # A CV inventory change equals inflow-outflow plus interior collision/source
        # and non-axial-link exchanges. This residual is the measured non-axial term.
        residual=(mass_after_stream-mass_before)-(qin-qout)
        results.append({"j_start":a,"j_stop":b,"z_in_mm":a*dx*1e3,"z_out_mm":b*dx*1e3,
                        "exact_population_link_flux_in_ref_ml_min":qin,
                        "exact_population_link_flux_out_ref_ml_min":qout,
                        "population_inventory_delta_before_boundary_ref_ml_min":mass_after_stream-mass_before,
                        "collision_plus_radial_link_residual_ref_ml_min":residual})
    lb.flow.apply_flow_BC()
    bounded=lb.G_buffer.to_numpy().copy()
    boundary_delta=float(np.sum((bounded.astype(np.float64)-streamed.astype(np.float64))[fluid])*mass_scale)
    result={"case":"R25 orifice saved checkpoint","checkpoint_step":400000,"precision":"f32",
            "scope":"One production AB collision/stream and boundary update at the saved state. Internal plane flux is reconstructed from actual destination populations after streaming; this is not a time average.",
            "geometry_mask_matches_checkpoint":True,"bands":results,
            "global_population_delta_collision_stream_ref_ml_min":float(np.sum((streamed.astype(np.float64)-G0.astype(np.float64))[fluid])*mass_scale),
            "global_population_delta_boundary_ref_ml_min":boundary_delta,
            "limitations":["G=r*f axisymmetric collision/source and radial-link exchange are included in the residual; further stage attribution would need separate collision output capture.","The measurement is one state/step, not a proof that the long-run 0.5% drift is solely explained by this step."]}
    OUT.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
