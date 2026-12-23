"""Role:
    Draw the final particle-resolved vs homogeneous-REV Park6 comparison figure from the aligned CSV.
Callers:
    manual only -- `.venv/bin/python scripts/experiments/plot_particle_vs_rev_park6.py --csv ... --out ...`.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: Path) -> dict[str, np.ndarray]:
    rows=list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:raise ValueError(f"empty aligned CSV: {path}")
    return {c:np.array([float(r[c]) for r in rows]) for c in rows[0]}


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--particle-label",default="particle-resolved bed")
    p.add_argument("--rev-label",default="homogeneous REV")
    a=p.parse_args()
    d=_load(a.csv.resolve());t=d["time_s"]
    plt.rcParams.update({"font.size":10,"axes.titlesize":11,"axes.labelsize":10})
    fig,axes=plt.subplots(3,2,figsize=(15,13),constrained_layout=True)
    pc,rc="#1f77b4","#d62728"

    ax=axes[0,0]
    ax.plot(t,d["particle_gas_T_mean_K"],color=pc,lw=2,label=f"gas mean, {a.particle_label}")
    ax.plot(t,d["rev_gas_T_mean_K"],color=pc,lw=2,ls="--",label=f"gas mean, {a.rev_label}")
    ax.plot(t,d["particle_solid_T_mean_K"],color=rc,lw=2,label=f"solid mean, {a.particle_label}")
    ax.plot(t,d["rev_solid_T_mean_K"],color=rc,lw=2,ls="--",label=f"solid mean, {a.rev_label}")
    ax.set(title="Mean temperatures",xlabel="time [s]",ylabel="T [K]");ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2)

    ax=axes[0,1]
    ax.plot(t,d["delta_gas_T_mean_K"],color=pc,lw=2,label="gas Δ (REV − particle)")
    ax.plot(t,d["delta_solid_T_mean_K"],color=rc,lw=2,label="solid Δ (REV − particle)")
    ax.axhline(0,color="k",lw=.8)
    ax.set(title="Temperature difference",xlabel="time [s]",ylabel="ΔT [K]");ax.grid(alpha=.25);ax.legend(fontsize=8)

    ax=axes[1,0]
    ax.plot(t,d["particle_wood_max_fraction"],color=pc,lw=2,label=a.particle_label)
    ax.plot(t,d["rev_wood_max_fraction"],color=rc,lw=2,ls="--",label=a.rev_label)
    ax.set(title="Wood maximum, normalized by each run's initial maximum",xlabel="time [s]",ylabel="residual fraction",ylim=(-.03,1.03))
    ax.grid(alpha=.25);ax.legend(fontsize=8)

    ax=axes[1,1]
    for key,color,lab in (("intermediate_max",pc,"intermediate max"),("tar_max",rc,"tar max")):
        for side,ls in (("particle",'-'),("rev",'--')):
            y=d[f"{side}_{key}"];m=y>0
            ax.semilogy(t[m],y[m],color=color,ls=ls,lw=1.6,label=f"{lab}, {'REV' if side=='rev' else 'particle'}")
    ax.set(title="Precursor maxima (solver units)",xlabel="time [s]",ylabel="max S",ylim=(1e-20,1e3))
    ax.grid(alpha=.25,which="both");ax.legend(fontsize=8,ncol=2)

    ax=axes[2,0]
    ax.plot(t,d["particle_intermediate_sum"],color=pc,lw=2,label=f"intermediate sum, {a.particle_label}")
    ax.plot(t,d["rev_intermediate_sum"],color=pc,lw=2,ls="--",label=f"intermediate sum, {a.rev_label}")
    ax.plot(t,d["particle_tar_sum"],color=rc,lw=2,label=f"tar sum, {a.particle_label}")
    ax.plot(t,d["rev_tar_sum"],color=rc,lw=2,ls="--",label=f"tar sum, {a.rev_label}")
    ax.set(title="Species field sums (solver units, not kg/mol)",xlabel="time [s]",ylabel="Σ S");ax.grid(alpha=.25);ax.legend(fontsize=8)

    ax=axes[2,1]
    labels=["gas T [K]","solid T [K]","wood max frac."]
    keys=["gas_T_mean_K","solid_T_mean_K","wood_max_fraction"]
    mean_abs=[abs(d[f"delta_{k}"]).mean() for k in keys]
    max_abs=[abs(d[f"delta_{k}"]).max() for k in keys]
    ypos=np.arange(len(keys));hgt=.36
    ax.barh(ypos+hgt/2,mean_abs,height=hgt,color="#4c72b0",label="mean |Δ|")
    ax.barh(ypos-hgt/2,max_abs,height=hgt,color="#dd8452",label="max |Δ|")
    for y,mx,me in zip(ypos,max_abs,mean_abs):
        ax.text(mx,y-hgt/2,f" {mx:.3g}",va="center",fontsize=8)
        ax.text(me,y+hgt/2,f" {me:.3g}",va="center",fontsize=8)
    ax.set_yticks(ypos);ax.set_yticklabels(labels);ax.set_xscale("log")
    ax.set(title="Comparable-channel error summary",xlabel="|Δ| = |REV − particle|");ax.grid(alpha=.25,axis="x");ax.legend(fontsize=8)

    fig.suptitle("Park6 Table 10 · particle-resolved vs homogeneous REV · aligned 0–789.1 s\n"
                 "particle complete 798.4 s · REV complete 789.1 s · shared max(wood, intermediate, tar) threshold 6e-4",fontsize=12)
    out=a.out.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=170);plt.close(fig)
    print(out)
    return 0


if __name__=="__main__":raise SystemExit(main())
