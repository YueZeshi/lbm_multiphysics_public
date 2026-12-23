"""Role:
    Resolve the saved R25 one-step mass ledger by axial bands and radial shells.
Callers:
    Manual checkpoint audit; does not modify production kernels or run time steps beyond the explicitly requested diagnostic.

This script runs exactly one production AB fluid step from the saved checkpoint.
It does not isolate collision-only mass: the shell/band residual still combines
collision/source terms, radial links, and local axis/solid/wall link effects.
"""
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CONFIG = ROOT / "configs/ax_jet_R15mm_bore_r2_5mm.yaml"
CHECKPOINT = ROOT / "tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/branch_checkpoint.npz"
DEFAULT_OUT = ROOT / "tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/population_mass_ledger_shells.json"
AXIAL_BANDS = [(40, 80), (80, 160), (160, 240), (240, 360), (360, 480), (480, 600), (600, 720), (720, 840), (840, 920)]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_value(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
        encoding="utf-8",
    ).stdout.strip()


def main():
    cfg = load_config(str(CONFIG), plain=True)
    dx = float(cfg["spaceControl"]["DX"])
    cfg["spaceControl"]["geometry"][0] = 121.0 * dx
    plate = cfg["geometry"]["zone_plate"]
    rout = 122.5 * dx
    plate["center"][0] = (0.0025 + rout) / 2.0
    plate["size"][0] = rout - 0.0025
    cfg["basic"]["arch"] = "cpu"
    runner = SimulationRunner(cfg, logging.getLogger("r25_shell_ledger"))
    runner.mode = "verify"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    with np.load(CHECKPOINT, allow_pickle=False) as data:
        if int(data["step"]) != 400000 or data["G_comp"].dtype != np.float32:
            raise ValueError("unexpected checkpoint step or precision")
        if not np.array_equal(data["solid"], lb.solid.to_numpy() > 0):
            raise ValueError("checkpoint geometry mismatch")
        saved = {key: data[key].copy() for key in data.files}
    for field, key in (("rho", "rho"), ("v", "v_lu"), ("v_raw", "v_raw"),
                       ("G_comp", "G_comp"), ("G_buffer", "G_buffer"),
                       ("t", "t"), ("even_step", "even_step")):
        getattr(lb, field).from_numpy(saved[key])
    lb.tLattice = int(saved["step"])
    solid = lb.solid.to_numpy() >= 1
    fluid = ~solid
    before = lb.G_comp.to_numpy().copy().astype(np.float64)
    velocities = lb.e9.to_numpy()
    mass_scale = 2.0 * np.pi * lb.dx**2 * 60e6
    flux_scale = mass_scale / lb.dt

    # The one unchanged production kernel call is required to obtain the actual stream.
    lb.flow.ab_step_fluid()
    streamed = lb.G_buffer.to_numpy().copy().astype(np.float64)

    def axial_flux(j, radial_mask):
        outgoing = incoming = 0.0
        for q in range(9):
            dz = int(velocities[q, 1])
            if dz == 0:
                continue
            dest = j + 1 if dz == 1 else j
            rows = np.arange(lb.nr) + int(velocities[q, 0])
            valid = (rows >= 0) & (rows < lb.nr)
            rows = rows[valid]
            active = fluid[rows, dest] & radial_mask[rows]
            amount = float(np.sum(streamed[rows[active], dest, q]))
            if dz == 1:
                outgoing += amount
            else:
                incoming += amount
        return (outgoing - incoming) * flux_scale

    radial_edges = [(i, i + 1) for i in range(lb.nr)]
    records = []
    for z0, z1 in AXIAL_BANDS:
        for r0, r1 in radial_edges:
            radial_mask = np.zeros(lb.nr, dtype=bool)
            radial_mask[r0:r1] = True
            cv = fluid & radial_mask[:, None]
            cv[:, :z0] = False
            cv[:, z1:] = False
            m0 = float(np.sum(before[cv]) * mass_scale)
            m1 = float(np.sum(streamed[cv]) * mass_scale)
            qin = axial_flux(z0 - 1, radial_mask)
            qout = axial_flux(z1 - 1, radial_mask)
            records.append({
                "j_start": z0, "j_stop": z1,
                "r_shell_index": r0,
                "r_inner_mm": r0 * dx * 1e3,
                "r_outer_mm": (r0 + 1) * dx * 1e3,
                "axial_in_link_flux_ref_ml_min": qin,
                "axial_out_link_flux_ref_ml_min": qout,
                "inventory_delta_ref_ml_min": m1 - m0,
                "collision_radial_axis_solid_link_residual_ref_ml_min": (m1 - m0) - (qin - qout),
            })

    lb.flow.apply_flow_BC()
    bounded = lb.G_buffer.to_numpy().astype(np.float64)
    boundary_delta = float(np.sum((bounded - streamed)[fluid]) * mass_scale)
    result = {
        "case": "R25 orifice saved checkpoint; one production AB step",
        "checkpoint_step": 400000,
        "precision": "f32",
        "tree": {"commit": git_value("rev-parse", "HEAD"), "working_tree": git_value("write-tree")},
        "inputs": {
            "config": CONFIG.relative_to(ROOT).as_posix(), "config_sha256": sha256(CONFIG),
            "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(), "checkpoint_sha256": sha256(CHECKPOINT),
            "basic_flags": {key: cfg["basic"].get(key) for key in ("arch", "precision", "flowFormat", "ibm")},
        },
        "scope": "Production AB collision/stream once, sample pre-boundary G_buffer, then apply production flow BC. Cell mass is sum(G)*2*pi*dx^2; face flux uses actual post-stream destination populations.",
        "geometry_mask_matches_checkpoint": True,
        "ledger_rows": records,
        "global_population_delta_collision_stream_ref_ml_min": float(np.sum((streamed - before)[fluid]) * mass_scale),
        "global_population_delta_boundary_ref_ml_min": boundary_delta,
        "attribution_limitations": [
            "Shell/band residual is exact for this measured inventory and axial link flux, but combines collision/source mass moment with radial-link exchange and local axis/solid/outer-wall link contributions.",
            "No inverse-stream donor reconstruction is claimed: axis reflection, halfway solid bounce-back, outer-wall closure, and multiple writers make some destination slots ambiguous.",
            "A collision-only fraction requires an exact post-collision capture for the same production kernel sequence, or an independent mirror proven bitwise equal in G_buffer; neither is implemented here.",
            "This is one checkpoint state and one step, not a causal explanation of long-time drift.",
        ],
    }
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_OUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
