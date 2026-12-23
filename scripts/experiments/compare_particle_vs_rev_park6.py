"""Role:
    Align and compare the particle-resolved Park6 history with the homogeneous REV history.
Callers:
    manual only -- `.venv/bin/python scripts/experiments/compare_particle_vs_rev_park6.py --particle ... --rev ... --out ...`.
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

SPECIES=("wood","intermediate","tar","syngas","char")
CHANNELS=(("wood_max_fraction","species_max","wood"),("intermediate_max","species_max","intermediate"),("tar_max","species_max","tar"),("syngas_max","species_max","syngas"),("char_max","species_max","char"),("wood_sum","species_sum","wood"),("intermediate_sum","species_sum","intermediate"),("tar_sum","species_sum","tar"),("gas_T_mean_K","gas_T_mean_K",None),("solid_T_mean_K","particle_TS_mean_K",None))


def _load(path: Path) -> list[dict]:
    rows=json.loads(path.read_text(encoding="utf-8"))
    if not rows:raise ValueError(f"empty history: {path}")
    return sorted(rows,key=lambda r:int(r["step"]))


def _series(rows: list[dict], kind: str, name: str|None):
    if name is None:return np.array([float(r[kind]) for r in rows])
    return np.array([float(r[kind][name]) for r in rows])


def _interp(t_src, y_src, t_out):
    return np.interp(t_out, t_src, y_src)


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--particle", type=Path, required=True)
    p.add_argument("--rev", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--step-seconds", type=float, default=5.0)
    p.add_argument("--allow-incomplete", action="store_true")
    a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True, exist_ok=True)
    pr=_load(a.particle.resolve()/"history.json");rr=_load(a.rev.resolve()/"history.json")
    if not bool(rr[-1].get("species_done",False)) and not a.allow_incomplete:
        raise ValueError("REV history is not species_done; pass --allow-incomplete for a diagnostic comparison only")
    tp=np.array([float(r["time_s"]) for r in pr]);tr=np.array([float(r["time_s"]) for r in rr])
    t_end=float(min(tp[-1], tr[-1]));grid=np.arange(0.0, t_end+1e-9, a.step_seconds)
    if grid.size<2:raise ValueError("overlap window is too short for comparison")
    data={"time_s":grid}
    wood0_p=float(pr[0]["species_max"]["wood"]);wood0_r=float(rr[0]["species_max"]["wood"])
    if wood0_p<=0 or wood0_r<=0:raise ValueError("initial wood maximum must be positive in both histories")
    for label,kind,name in CHANNELS:
        yp=_series(pr,kind,name);yr=_series(rr,kind,name)
        if label=="wood_max_fraction":
            yp=yp/wood0_p;yr=yr/wood0_r
        data[f"particle_{label}"]=_interp(tp,yp,grid)
        data[f"rev_{label}"]=_interp(tr,yr,grid)
        data[f"delta_{label}"]=data[f"rev_{label}"]-data[f"particle_{label}"]
    cols=list(data.keys())
    with (out/"particle_vs_rev_aligned.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(cols)
        for i in range(grid.size):w.writerow([data[c][i] for c in cols])
    fig,axes=plt.subplots(3,2,figsize=(16,14),constrained_layout=True)
    axes=axes.ravel()
    for ax,(label,kind,name) in zip(axes,CHANNELS):
        ax.plot(grid,data[f"particle_{label}"],label="particle-resolved")
        ax.plot(grid,data[f"rev_{label}"],label="homogeneous REV")
        ax.set(title=label.replace("_"," "),xlabel="Time [s]");ax.grid(alpha=.25)
    axes[-1].axis("off")
    for ax in axes:ax.legend(fontsize=8)
    fig.suptitle(f"Park6 particle-resolved vs homogeneous REV · overlap 0-{t_end:.2f}s · REV {'COMPLETE' if rr[-1].get('species_done') else 'INCOMPLETE (diagnostic)'}")
    fig.savefig(out/"particle_vs_rev_aligned.png",dpi=150);plt.close(fig)
    lines=["# Park6 particle-resolved vs homogeneous REV comparison","",
           f"- Particle history: `{a.particle.resolve()}` ({len(pr)} rows, final t={tp[-1]:.4f}s, complete={bool(pr[-1].get('species_done'))})",
           f"- REV history: `{a.rev.resolve()}` ({len(rr)} rows, final t={tr[-1]:.4f}s, species_done={bool(rr[-1].get('species_done'))})",
           f"- Overlap window: 0-{t_end:.2f}s sampled every {a.step_seconds:g}s",
           f"- Completion: particle {tp[-1]:.4f}s at step {int(pr[-1]['step'])}; REV {tr[-1]:.4f}s at step {int(rr[-1]['step'])}",
           f"- Shared stop threshold: {float(rr[-1]['species_abs_stop_threshold']):g} solver units on max(wood, intermediate, tar)",
           "- Wood maximum is normalized by each run's initial maximum; absolute solver units differ by the REV occupancy projection.",
           "- Intermediate/tar/char values are solver field maxima, not physical concentrations.", "",
           "| channel | particle final | REV final | mean Δ (REV−particle) | max |Δ| |", "|---|---|---|---|---|"]
    for label,_,_ in CHANNELS:
        yp=data[f"particle_{label}"];yr=data[f"rev_{label}"];d=data[f"delta_{label}"]
        lines.append(f"| {label} | {yp[-1]:.6g} | {yr[-1]:.6g} | {d.mean():+.6g} | {np.abs(d).max():.6g} |")
    lines+=["","## Model-form limits of the fixed REV closure","",
            "- The REV keeps a fixed averaged solid fraction and SAV; it cannot follow particle shrinkage, wake formation, or local heat-transfer geometry as conversion proceeds.",
            "- The flow closure matches only the initial low-speed Darcy drag; the source has linear Darcy resistance and no Forchheimer term, so no high-velocity pressure-drop curve is validated.",
            "- Species maxima are field maxima over a homogeneous solid region, so they are not cell-for-cell equivalent to a particle-resolved maximum.",
            "- The comparison is aligned on time only; both runs started from their own fields and each was stopped by its own implementation of the shared max-species threshold."]
    if not bool(rr[-1].get("species_done")):
        lines.append("- The REV leg has not reached the shared species threshold: treat the table as diagnostic, not final.")
    else:
        lines.append("- Both legs reached the shared max-species threshold, so the aligned window covers each full run.")
    (out/"particle_vs_rev_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"out":str(out),"window_s":t_end,"rows":int(grid.size),"rev_complete":bool(rr[-1].get("species_done"))},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
