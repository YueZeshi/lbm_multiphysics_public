"""Role:
    Plot packed-bed thermal, conversion, and all Park6 species histories.
Callers:
    Post-process a completed or safely stopped Park6 run with history.json.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SPECIES=("wood","intermediate","tar","syngas","char","N2")


def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--allow-incomplete",action="store_true")
    a=p.parse_args()
    run=a.run.resolve();out=a.out.resolve();rows=json.loads((run/"history.json").read_text(encoding="utf-8"))
    if not rows:raise ValueError("Park6 history is empty")
    rows=sorted(rows,key=lambda r:int(r["step"]))
    steps=np.array([int(r["step"]) for r in rows],dtype=np.int64);t=np.array([float(r["time_s"]) for r in rows])
    if np.any(np.diff(steps)<=0) or np.any(np.diff(t)<=0):raise ValueError("history step/time must strictly increase")
    done=bool(rows[-1].get("species_done",False))
    if not done and not a.allow_incomplete:raise ValueError("Park6 run is not species_done; pass --allow-incomplete only for diagnostics")
    sums={s:np.array([float(r["species_sum"][s]) for r in rows]) for s in SPECIES}
    maxima={s:np.array([float(r["species_max"][s]) for r in rows]) for s in SPECIES}
    initial=sums["wood"][0]
    if not np.isfinite(initial) or initial<=0:raise ValueError("invalid initial wood field sum")
    residual=sums["wood"]/initial
    depleted=1-residual
    def _num(r,key):
        v=r.get(key)
        return float("nan") if v is None else float(v)
    particle=np.array([_num(r,"particle_completion_fraction") for r in rows])
    particle_residual=np.array([_num(r,"particle_residual_wood_max_fraction") for r in rows])
    gas=np.array([float(r["gas_T_mean_K"]) for r in rows]);solid=np.array([float(r["particle_TS_mean_K"]) for r in rows])
    threshold=float(rows[-1]["species_abs_stop_threshold"])
    out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(3,2,figsize=(16,14),constrained_layout=True)
    ax=axes[0,0];ax.plot(t,gas,label="Gas mean T");ax.plot(t,solid,label="Solid mean T");ax.set(title="Temperature",xlabel="Time [s]",ylabel="K");ax.grid(alpha=.25);ax.legend()
    ax=axes[0,1];ax.plot(t,residual,label="Wood field sum / initial");ax.plot(t,depleted,label="Wood depletion indicator");ax.set(title="Wood conversion trend",xlabel="Time [s]",ylabel="Normalized solver-field sum",ylim=(-.03,1.03));ax.grid(alpha=.25);ax.legend();ax.text(.02,.02,"Not kg/mol or product yield",transform=ax.transAxes,fontsize=8)
    ax=axes[1,0];ax.plot(t,particle,label="Particles at ≤1% wood residual");ax.plot(t,particle_residual,label="Max particle residual wood fraction");ax.set(title="Particle conversion indicators",xlabel="Time [s]",ylabel="Fraction",ylim=(-.03,1.03));ax.grid(alpha=.25);ax.legend(fontsize=8)
    ax=axes[1,1]
    for s in ("wood","intermediate","tar"):
        y=maxima[s];mask=y>0
        if np.any(mask):ax.semilogy(t[mask],y[mask],label=f"{s} max")
    ax.axhline(threshold,color="k",ls="--",label=f"stop={threshold:g}");ax.set(title="Completion precursors",xlabel="Time [s]",ylabel="Max solver concentration units");ax.grid(alpha=.25,which="both");ax.legend()
    ax=axes[2,0]
    for s in SPECIES:ax.plot(t,sums[s],label=s)
    ax.set(title="All species field-sum trajectories",xlabel="Time [s]",ylabel="Solver concentration-field sum");ax.grid(alpha=.25);ax.legend(ncol=3,fontsize=8);ax.text(.01,.01,"Not physical kg or mol",transform=ax.transAxes,fontsize=8)
    ax=axes[2,1]
    for s in SPECIES:
        y=maxima[s];mask=y>0
        if np.any(mask):ax.semilogy(t[mask],y[mask],label=s)
    ax.set(title="All species maximum trajectories",xlabel="Time [s]",ylabel="Max solver concentration units");ax.grid(alpha=.25,which="both");ax.legend(ncol=2,fontsize=8)
    fig.suptitle(f"Park Table 10 six reaction · {'COMPLETE' if done else 'INCOMPLETE'} · t={t[-1]:.4f}s")
    png=out/"park6_temperature_conversion_species_curves.png";fig.savefig(png,dpi=170);plt.close(fig)
    cols=["step","time_s","gas_T_mean_K","particle_TS_mean_K","wood_remaining_normalized_field_sum","wood_depletion_indicator_not_yield","particle_completion_fraction","particle_residual_wood_max_fraction","species_done"]
    cols += [f"{s}_{kind}" for s in SPECIES for kind in ("sum_solver_units","max_solver_units")]
    with (out/"park6_history_curves.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for i,r in enumerate(rows):
            d={"step":steps[i],"time_s":t[i],"gas_T_mean_K":gas[i],"particle_TS_mean_K":solid[i],
               "wood_remaining_normalized_field_sum":residual[i],"wood_depletion_indicator_not_yield":depleted[i],
               "particle_completion_fraction":particle[i],"particle_residual_wood_max_fraction":particle_residual[i],"species_done":r.get("species_done",False)}
            for s in SPECIES:d[f"{s}_sum_solver_units"]=sums[s][i];d[f"{s}_max_solver_units"]=maxima[s][i]
            w.writerow(d)
    print(json.dumps({"plot":str(png),"csv":str(out/"park6_history_curves.csv"),"rows":len(rows),"species_done":done,"final_step":int(steps[-1]),"final_time_s":float(t[-1]),"species_max":rows[-1]["species_max"]},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
