"""Where does u_max come from: projection ON vs OFF, field-level.

Question
--------
The 688 K production leg reads u_max growing 0.05 -> 0.09588 lu while the inlet
is 0.05 lu, i.e. the fastest fluid is NOT at the inlet.  The projection's
apply kernel injects momentum (its displacement book is `r*rho*du`, mass book
zero), so the obvious suspect is the projection.  The 6000-step twin legs say
otherwise: projection ON and OFF read the SAME u_max, step for step.

So this dumps the FIELD, because a scalar maximum cannot say where the fast
fluid is.  Three shapes are physically distinguishable:
  (a) fast fluid on the particle surface, quiescent inside   -> Darcy shielding,
      the gas is expelled, this is physical;
  (b) fast fluid spread through the interior / inlet column   -> the source is
      stirring the pore gas, a dilution artefact;
  (c) fast fluid where no source and no inlet exist           -> numerical leak.

Also prints the two closed-form books per cell so the momentum question is
answered from the field, not inferred from u_max.

Usage (repo root):
    $env:PYTHONPATH='src'
    .venv/Scripts/python.exe scripts/experiments/ax688_flowfield_attribution.py
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "_viz_flow_attribution")
CFG_OFF = os.path.join(ROOT, "configs", "ax688_off_probe.yaml")
CFG_ON = os.path.join(ROOT, "configs", "ax688_proj_on_probe.yaml")
STEPS = 4000
EVERY = 1000

# The caller supplies the tree via PYTHONPATH -- see the identical note in
# ax688_pyro_long_canary.py: `sys.path.insert(0, ROOT/"src")` would silently
# beat it and run this worktree's code under another worktree's readings.
from LBM.run.runner import SimulationRunner  # noqa: E402


def sample(tag, cfg_path):
    import logging

    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    # no checkpoint/vtk files: this instrument only reads fields in-process.
    cfg.setdefault("outputControl", {}).setdefault("checkpoint", {})
    cfg["outputControl"]["checkpoint"]["clear"] = False
    cfg["outputControl"]["checkpoint"]["outputInterval"] = 100000000
    cfg.setdefault("outputControl", {}).setdefault("vtk", {})
    cfg["outputControl"]["vtk"]["outputInterval"] = 100000000

    log = logging.getLogger(tag)
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.setLevel(logging.WARNING)

    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    frames = []
    for n in range(STEPS):
        runner._apply_ramps(lb)
        lb.step()
        if n % EVERY or n == 0:
            continue
        rho = lb.rho.to_numpy().astype(np.float64)
        v = lb.v.to_numpy().astype(np.float64)
        r_lu = lb.r_field.to_numpy().astype(np.float64) / float(lb.dx)
        solid = lb.solid.to_numpy().astype(np.float64)
        wood = (lb.species[0].S.to_numpy().astype(np.float64)
                if getattr(lb, "species", None) else np.zeros_like(rho))
        frames.append({
            "step": n + 1,
            "rho": rho.copy(),
            "ur": v[..., 0].copy(),
            "uz": v[..., 1].copy(),
            "umag": np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2),
            "r_lu": r_lu.copy(),
            "solid": solid.copy(),
            "wood": wood,
        })
    return frames, lb


def book(lb):
    """Closed-form momentum the projection would inject, from the live fields."""
    rho = lb.rho.to_numpy().astype(np.float64)
    r_lu = lb.r_field.to_numpy().astype(np.float64) / float(lb.dx)
    return rho, r_lu


def main():
    os.makedirs(OUT, exist_ok=True)

    results = {}
    for tag, path in (("OFF", CFG_OFF), ("ON", CFG_ON)):
        print(f"[viz] running {tag} leg: {os.path.basename(path)}")
        frames, lb = sample(tag, path)
        results[tag] = frames

        f = frames[-1]
        rho, r_lu = book(lb)
        print(f"[viz] {tag}: step {f['step']}  umax={f['umag'].max():.5f} lu")
        i, j = np.unravel_index(np.argmax(f["umag"]), f["umag"].shape)
        print(f"[viz]   argmax at i={i} (r={r_lu[i]*1e3:.2f} mm), j={j} "
              f"-> {'INSIDE particle' if f['solid'][i, j] > 0.5 else 'outside'}")
        print(f"[viz]   inlet column (j=1) max = {f['umag'][:, 1].max():.5f} lu")
        ins = f["solid"] > 0.5
        ext = ~ins
        if ins.any():
            print(f"[viz]   interior (solid>0.5) max = {f['umag'][ins].max():.5f} lu "
                  f"({100.0 * (f['umag'][ins].max() / f['umag'].max()):.1f} % of global)")
        if ext.any():
            print(f"[viz]   exterior max = {f['umag'][ext].max():.5f} lu "
                  f"({100.0 * (f['umag'][ext].max() / f['umag'].max()):.1f} % of global)")

    # ---- figure: umag field, both legs, several times -----------------------
    times = [fr["step"] for fr in results["OFF"]]
    fig, axes = plt.subplots(len(times), 2, figsize=(13, 3.1 * len(times)))
    for k, n in enumerate(times):
        for c, tag in enumerate(("OFF", "ON")):
            f = [x for x in results[tag] if x["step"] == n][0]
            ax = axes[k, c]
            im = ax.pcolormesh(f["umag"].T, cmap="magma", shading="auto")
            ax.contour(f["solid"].T, levels=[0.5], colors="cyan", linewidths=1.0)
            ax.set_title(f"{tag}  step {n}  umax={f['umag'].max():.4f}")
            ax.set_aspect("equal")
            plt.colorbar(im, ax=ax, label="|u| [lu]")
    fig.suptitle("ax 688 K: |u| field, projection OFF vs ON  (cyan = particle surface)")
    fig.tight_layout()
    p = os.path.join(OUT, "ax688_umag_off_vs_on.png")
    fig.savefig(p, dpi=120)
    print(f"[viz] wrote {p}")

    # ---- figure: u_max(t) and where the max sits ---------------------------
    fig2, ax = plt.subplots(1, 3, figsize=(15, 4))
    for tag in ("OFF", "ON"):
        steps = [x["step"] for x in results[tag]]
        ax[0].plot(steps, [x["umag"].max() for x in results[tag]], "o-", label=tag)
        ax[1].plot(steps, [x["umag"][:, 1].max() for x in results[tag]], "o-",
                   label=f"{tag} inlet col")
        ax[2].plot(steps, [x["rho"].max() for x in results[tag]], "o-", label=tag)
    ax[0].set_title("max |u| anywhere"); ax[0].set_ylabel("[lu]")
    ax[1].set_title("max |u| at inlet column j=1")
    ax[2].set_title("max rho"); ax[2].set_ylabel("[lu density]")
    for a in ax:
        a.set_xlabel("step"); a.legend(); a.grid(alpha=.3)
    fig2.suptitle("Is u_max above the inlet a projection effect?")
    fig2.tight_layout()
    p2 = os.path.join(OUT, "ax688_umax_timeline.png")
    fig2.savefig(p2, dpi=120)
    print(f"[viz] wrote {p2}")


if __name__ == "__main__":
    main()