from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _plane(data, key):
    arr=np.asarray(data[key])
    return arr[:,:,0] if arr.ndim==3 else arr


def main():
    p=argparse.ArgumentParser(description="Visualize fields and history at a packed-bed simulation checkpoint")
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--step",type=int,required=True)
    p.add_argument("--out",type=Path,default=None)
    p.add_argument("--dpi",type=int,default=120,help="output raster DPI for both field and history figures")
    a=p.parse_args()
    run=a.run; out=a.out or run/"visualizations"/f"step_{a.step:07d}"
    out.mkdir(parents=True,exist_ok=True)
    cp=run/"checkpoints"/f"step_{a.step:07d}.npz"
    if not cp.is_file(): raise FileNotFoundError(cp)
    geom=json.loads((run/"geometry.json").read_text(encoding="utf-8"))
    config=json.loads((run/"run_config.json").read_text(encoding="utf-8"))
    with np.load(cp) as d:
        tf=200.+1000.*_plane(d,"TF_S")
        ts=200.+1000.*_plane(d,"TS_S")
        vel=np.asarray(d["v"])[:,:,0,:2]
        speed=np.linalg.norm(vel,axis=2)
        solid=_plane(d,"solid")
        species={name:_plane(d,f"specie_{name}_S") for name in ("wood","intermediate","char","tar","syngas")}
        stored=int(np.asarray(d["tLattice"]).reshape(-1)[0])
    if stored!=a.step: raise ValueError(f"checkpoint embeds step {stored}, requested {a.step}")
    dt=float(config["dt_s"]); time_s=stored*dt
    # Rotate the original (flow-x, bed-y) plane by 90 degrees for display:
    # bed length is the vertical axis and the 10-mm flow cross-section is horizontal.
    # Equal scaling in millimetres is required so disks remain circular.
    extent=(0,float(geom["width_m"])*1000,0,float(geom["height_m"])*1000)
    fields=[(tf.T,"Gas T [K]","inferno"),(ts.T,"Solid T [K]","inferno"),
            (speed.T,"Speed [LU]","viridis")]+[(species[k].T,f"{k.title()} [solver units]","magma") for k in species]
    fig,axes=plt.subplots(1,8,figsize=(48,20))
    fig.subplots_adjust(left=0.035,right=0.985,bottom=0.055,top=0.94,wspace=0.55)
    for ax,(arr,title,cmap) in zip(axes.flat,fields):
        im=ax.imshow(arr,origin="lower",extent=extent,aspect="equal",cmap=cmap,interpolation="nearest")
        if np.nanmax(solid)>0: ax.contour(solid.T,levels=[.1],colors="cyan",linewidths=.25,origin="lower",extent=extent)
        ax.set(title=title,xlabel="flow cross-section x [mm]")
        ax.set_ylabel("bed length y [mm]")
        fig.colorbar(im,ax=ax,shrink=.72,pad=.025)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"1070-particle bed | step {stored:,} | t={time_s:.2f} s | 90° rotated; circular disks, equal mm scale")
    field_png=out/f"fields_{stored:07d}.png";fig.savefig(field_png,dpi=a.dpi);plt.close(fig)

    history=json.loads((run/"history.json").read_text(encoding="utf-8"))
    history=[row for row in history if int(row["step"])<=stored]
    if not history: raise ValueError("history is empty")
    if int(history[-1]["step"]) > stored: raise ValueError("history is newer than the selected checkpoint")
    times=[float(row["time_s"]) for row in history]
    if len(history) == 1:
        times=[times[0]-1.0,times[0]]
        plot_rows=[history[0],history[0]]
    else:
        plot_rows=history
    fig,axes=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
    for key,label in (("gas_T_mean_K","Gas mean T [K]"),("particle_TS_mean_K","Solid mean T [K]")):
        axes[0,0].plot(times,[row[key] for row in plot_rows],"o-",ms=3,label=label)
    axes[0,0].set(title="Thermal history",xlabel="time [s]",ylabel="temperature [K]");axes[0,0].legend();axes[0,0].grid(True,alpha=.3)
    axes[0,1].plot(times,[row["wood_sum"] for row in plot_rows],"o-",ms=3,label="wood")
    axes[0,1].set(title="Wood field sum (solver units, not physical mass)",xlabel="time [s]",ylabel="field sum");axes[0,1].grid(True,alpha=.3)
    for key in ("particle_completion_fraction","particle_residual_wood_max_fraction"):
        axes[1,0].plot(times,[row[key] for row in plot_rows],"o-",ms=3,label=key)
    axes[1,0].set(title="Particle conversion indicators",xlabel="time [s]",ylabel="fraction");axes[1,0].legend();axes[1,0].grid(True,alpha=.3)
    axes[1,1].plot(times,[row["velocity_max_lu"] for row in plot_rows],"o-",ms=3,label="max velocity")
    axes[1,1].plot(times,[row["velocity_mean_lu"] for row in plot_rows],"o-",ms=3,label="mean velocity")
    axes[1,1].set(title="Velocity history",xlabel="time [s]",ylabel="lattice units");axes[1,1].legend();axes[1,1].grid(True,alpha=.3)
    hist_png=out/f"history_{stored:07d}.png";fig.savefig(hist_png,dpi=a.dpi);plt.close(fig)
    report={"step":stored,"time_s":time_s,"field_png":field_png.name,"history_png":hist_png.name,
            "history_rows":len(history),"last_history_step":history[-1]["step"],
            "last_row":history[-1],"field_stats":{"gas_T_min_K":float(tf.min()),"gas_T_max_K":float(tf.max()),
            "gas_T_mean_K":float(tf.mean()),"solid_T_mean_K":float(ts[solid>0].mean()),
            "solid_T_max_K":float(ts[solid>0].max()),**{f"{k}_sum":float(v.sum()) for k,v in species.items()}},
            "note":"History reflects only this run directory; field sums use solver units and are not physical mass."}
    (out/f"report_{stored:07d}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"field_png":str(field_png),"history_png":str(hist_png),"report":str(out/f"report_{stored:07d}.json"),"time_s":time_s},indent=2))
    return 0


if __name__=="__main__": raise SystemExit(main())
