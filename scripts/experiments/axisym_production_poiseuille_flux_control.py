"""Local, test-only production axial Poiseuille flux-bias experiment.

Runs configs/ax_poi_comp.yaml with an optional f32/f64 precision override,
keeps production AB collision/streaming and open-z boundaries, samples macro
and streamed-population flux at explicit axial cuts, then writes a compact
summary and sampled series. No production solver kernel is altered.
"""
import argparse
import json
import logging
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from LBM.config import load_config
from LBM.run.runner import SimulationRunner


def population_flux(s,post,j,fluid):
    e=s.e9.to_numpy(); net=0.0
    # AB stream destination slots are the exact post-collision populations
    # crossing the face, including diagonal links at their receiving radius.
    for k in range(9):
        dz=int(e[k,1])
        if dz==0: continue
        dest=j+1 if dz==1 else j
        rows=np.arange(s.nr)+int(e[k,0])
        valid=(rows>=0)&(rows<s.nr)
        rows=rows[valid]
        active=fluid[rows,dest]
        val=float(np.sum(post[rows[active],dest,k].astype(np.float64)))
        net += val if dz==1 else -val
    return net*2*np.pi*s.dx**2*60e6/s.dt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--precision",choices=("f32","f64"),default="f32")
    parser.add_argument("--steps",type=int,default=8000)
    parser.add_argument("--sample-start",type=int,default=7001)
    parser.add_argument("--out",default="tests/docs/experiments/axisym_production_poiseuille_flux_control_2026-10-29")
    args=parser.parse_args()
    if args.steps<args.sample_start or args.sample_start<1: parser.error("invalid sampling interval")
    cfg=load_config(str(ROOT/"configs/ax_poi_comp.yaml"),plain=True)
    cfg["basic"]["precision"]=args.precision
    cfg["timeControl"]["endTime"]=args.steps*float(cfg["timeControl"]["DT"])
    for key in ("log","vtk","snapshot"):
        cfg["outputControl"][key]["interval"]=1e9
    runner=SimulationRunner(cfg,logging.getLogger("prod_poiseuille_flux"))
    runner.mode="verify"; runner._load_all(); runner._load_initial()
    s=runner.lb; s.init_simulation()
    solid=s.solid.to_numpy()>=1; fluid=~solid
    sections=[6,8,10,12,16,20,24,28]
    r=(np.arange(s.nr)+.5)*float(s.dx)
    histories=[]
    for step in range(1,args.steps+1):
        s.step()
        if step<args.sample_start: continue
        streamed=s.G_buffer.to_numpy()
        rho=s.rho.to_numpy().astype(np.float64)
        uz=s.v.to_numpy().astype(np.float64)[:,:,1]
        macro=[]; pop=[]
        for j in sections:
            active=fluid[:,j]
            macro.append(float(np.sum(2*np.pi*r[active]*s.dx*rho[active,j]*uz[active,j])))
            pop.append(population_flux(s,streamed,j-1,fluid))
        inventory=float(np.sum(np.where(fluid,rho,0.0)*2*np.pi*r[:,None]*s.dx**2))
        histories.append({"step":step,"rho_inventory":inventory,"macro_Q_lu":macro,"population_Q_ref_ml_min":pop})
    macro=np.asarray([x["macro_Q_lu"] for x in histories]); pop=np.asarray([x["population_Q_ref_ml_min"] for x in histories])
    mean=pop.mean(0)
    summary={"case":"production strict AB Poiseuille open-z control","config":"configs/ax_poi_comp.yaml",
             "precision":args.precision,"steps":args.steps,"sample_start":args.sample_start,"sample_count":len(histories),
             "sections_j":sections,"macro_Q_lu_mean":macro.mean(0).tolist(),
             "population_link_Q_ref_ml_min_mean":mean.tolist(),
             "population_link_relative_span":float(mean.max()/mean.min()-1.0),
             "population_link_temporal_std":pop.std(0).tolist(),
             "rho_inventory_temporal_range":float(max(x["rho_inventory"] for x in histories)-min(x["rho_inventory"] for x in histories)),
             "note":"Link flux sums post-collision populations in the destination slots and converts with 2*pi*dx^2/dt. This probe is supplementary; the existing directed-z slow acceptance gate uses its separately validated macro-flux definition."}
    out=ROOT/args.out; out.mkdir(parents=True,exist_ok=True)
    (out/f"summary_{args.precision}.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/f"samples_{args.precision}.json").write_text(json.dumps(histories),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
