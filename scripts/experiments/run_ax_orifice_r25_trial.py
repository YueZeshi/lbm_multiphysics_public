"""Run a short axisymmetric flow trial and save field/mask diagnostics."""
import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CONFIG = ROOT / "configs/ax_jet_R15mm_bore_r2_5mm_recoverable.yaml"
OUT = ROOT / "tests/docs/experiments/ax_orifice_r25_trial_2026-10-30"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite trial outputs: {OUT}")
    OUT.mkdir(parents=True)
    cfg = load_config(str(CONFIG), plain=True)
    cfg["timeControl"]["endTime"] = 0.25
    for key in ("vtk", "snapshot", "log"):
        cfg["outputControl"][key]["interval"] = 1e9
    log = logging.getLogger("r25_trial")
    log.setLevel(logging.ERROR)
    runner = SimulationRunner(cfg, log)
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    solid = lb.solid.to_numpy() >= 1
    nr, nz = solid.shape
    dx, dt = float(lb.dx), float(lb.dt)
    steps = int(0.25 / dt)
    sample_every = 100
    r = (np.arange(nr) + 0.5) * dx
    z = np.arange(nz) * dx
    sections = [8, 16, 32, 64, 128, 240, 480, 720, 900]
    section_hist = []
    snapshots = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        lb.step()
        if step % sample_every == 0 or step == steps:
            rho = lb.rho.to_numpy().astype(np.float64)
            vel = lb.v.to_numpy().astype(np.float64)
            uz = vel[:, :, 1]
            valid = ~solid
            q_macro = []
            for j in sections:
                if j >= nz:
                    q_macro.append(None)
                else:
                    q_macro.append(float(np.sum(2.0 * np.pi * r[valid[:, j]]
                                                * dx * rho[valid[:, j], j]
                                                * uz[valid[:, j], j])))
            inv = float(np.sum(np.where(valid, rho, 0.0)
                               * (2.0 * np.pi * r[:, None] * dx**2)))
            section_hist.append({"step": step, "time_s": step * dt,
                                 "rho_min": float(np.min(rho[valid])),
                                 "rho_max": float(np.max(rho[valid])),
                                 "max_abs_speed_lu": float(np.max(np.linalg.norm(vel[valid], axis=1))),
                                 "inventory_lu": inv, "section_Q_m3_s": q_macro})
            snapshots.append((step, rho.copy(), uz.copy()))
    wall_s = time.perf_counter() - t0
    last = section_hist[-1]
    report = {
        "case": "R25 axisymmetric orifice short trial",
        "config": CONFIG.relative_to(ROOT).as_posix(),
        "config_sha256": sha256(CONFIG),
        "git_commit": __import__("subprocess").run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True, encoding="utf-8").stdout.strip(),
        "precision": cfg["basic"].get("precision", "f32"),
        "collision": cfg["basic"].get("collision"),
        "streaming": cfg["basic"].get("streaming"),
        "grid": {"nr": nr, "nz": nz, "cells": nr * nz, "dx_m": dx, "dt_s": dt,
                 "Lr_requested_m": float(cfg["spaceControl"]["geometry"][0]),
                 "Lz_m": float(cfg["spaceControl"]["geometry"][1])},
        "run": {"steps": steps, "simulated_time_s": steps * dt,
                "wall_clock_s": wall_s, "seconds_per_step": wall_s / steps},
        "solid_mask": {
            "solid_cells": int(solid.sum()), "fluid_cells": int((~solid).sum()),
            "mask_sha256": hashlib.sha256(solid.tobytes()).hexdigest(),
            "inlet_open_radial_cells": int((~solid[:, 0]).sum()),
            "last_radial_row_solid_planes": int(solid[-1].sum()),
            "plate_axial_columns": np.flatnonzero(solid.any(axis=0)).tolist(),
            "axial_sample_solid_counts": {str(j): int(solid[:, j].sum()) for j in [0, 1, 7, 8, 9, 20, 27, 28, 40, nz - 1] if j < nz}},
        "last_sample": last,
        "section_j": sections,
        "samples": section_hist,
        "note": "Short finite/stability trial only; not a 400k steady-state or mass-conservation certification. Q is cell-centered macro volume flux in SI m^3/s.",
    }
    (OUT / "trial_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "trial_fields.npz", step=np.asarray([x[0] for x in snapshots]),
                        rho=np.stack([x[1] for x in snapshots]), uz=np.stack([x[2] for x in snapshots]),
                        solid=solid, r_m=r, z_m=z)
    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    extent = [z[0] * 1e3, z[-1] * 1e3, 0, nr * dx * 1e3]
    ax.imshow(solid, origin="lower", aspect="auto", interpolation="nearest", extent=extent,
              cmap=matplotlib.colors.ListedColormap(["#f2f6fa", "#24384b"]), vmin=0, vmax=1)
    ax.set(xlabel="z (mm)", ylabel="r (mm)", title="Actual solid mask loaded by R25 trial config")
    fig.savefig(OUT / "solid_mask.png", dpi=180)
    plt.close(fig)
    # Velocity magnitude final snapshot plotted only over fluid; mark inlet plate.
    mag = np.hypot(snapshots[-1][2], lb.v.to_numpy()[:, :, 0].astype(np.float64))
    mag[solid] = np.nan
    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    ax.imshow(mag.T, origin="lower", aspect="auto", interpolation="nearest", extent=extent,
              cmap="viridis")
    ax.set(xlabel="z (mm)", ylabel="r (mm)", title=f"Velocity magnitude at step {steps} (lattice units)")
    fig.colorbar(ax.images[0], ax=ax, label="|u| (LU)")
    fig.savefig(OUT / "velocity_final.png", dpi=180)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
