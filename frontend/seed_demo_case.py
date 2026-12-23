"""Seed the console workspace with a case + VTK frames for manual E2E checks.

Usage (from frontend/):  ../.venv/Scripts/python.exe seed_demo_case.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from server.services import case_store

CASE_ID = "demo3d"
DT = 1e-3
DIMS = (60, 40, 30)
SPACING = (1e-3, 1e-3, 1e-3)


def write_frame(path, step):
    import pyvista as pv

    nx, ny, nz = DIMS
    axes = [np.linspace(0, (n - 1) * s, n) for n, s in zip(DIMS, SPACING)]
    mx, my, mz = np.meshgrid(*axes, indexing="ij")
    grid = pv.StructuredGrid(mx, my, mz)

    def F(a):
        return a.ravel(order="F")

    r = np.hypot(np.hypot(mx - mx.max() * 0.5, my - my.max() * 0.5), mz - mz.max() * 0.5)
    t_field = 300.0 + 400.0 * np.exp(-(r**2) / (0.02 + 0.004 * step))
    v = np.zeros((*DIMS, 3))
    v[..., 0] = 0.05 * np.sin(my * 50)
    grid.point_data["solid"] = F((mx < 0.02).astype(float))
    grid.point_data["rho"] = F(np.full(DIMS, 1.0))
    grid.point_data["velocity"] = v.reshape(-1, 3, order="F")
    grid.point_data["Tf"] = F(t_field)
    grid.point_data["Ts"] = F(t_field * 0.98)
    grid.point_data["Wood"] = F(np.clip(0.8 - 0.1 * step * np.exp(-(r**2) / 0.03), 0, 1))
    grid.point_data["d Wood"] = F(-0.001 * np.ones(DIMS))
    grid.point_data["N2(S)"] = F(np.full(DIMS, 0.3))
    grid.save(str(path))


def main() -> None:
    case_dir = case_store.case_dir(CASE_ID)
    out = case_store.output_dir(CASE_ID)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "basic": {"name": CASE_ID, "dimension": 3},
        "module": {"flow": True, "temperature": True, "chemistry": True},
        "timeControl": {"DT": DT, "endTime": 0.05},
        "outputControl": {"vtk": {"interval": 10, "path": "output/vtk"}},
    }
    (case_dir / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    index = case_store._load()
    index[CASE_ID] = {
        "id": CASE_ID,
        "name": "demo3d 加热块",
        "dimension": 3,
        "arch": "cpu",
        "streaming": "ab",
        "collision": "bgk",
        "steps": 50,
        "created_at": "2026-09-09T00:00:00",
        "updated_at": "2026-09-09T00:00:00",
        "config_path": str(case_dir / "config.yaml"),
        "status": "finished",
    }
    case_store._save(index)

    entries = []
    for k in range(1, 6):
        step = 10 * k
        fname = f"{CASE_ID}_{step}.vts"
        write_frame(out / fname, k)
        entries.append((fname, step * DT))
        print("wrote", fname)
    lines = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', "  <Collection>"]
    for i, (f, t) in enumerate(entries):
        lines.append(f'    <DataSet part="{i}" file="{f}" time="{t}"/>')
    lines += ["  </Collection>", "</VTKFile>"]
    (out / f"{CASE_ID}.pvd").write_text("\n".join(lines), encoding="utf-8")
    print("seeded case", CASE_ID, "in", out)


if __name__ == "__main__":
    main()
