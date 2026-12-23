"""Export reproducible FV comparison arrays without importing LBM or Taichi."""

import argparse
import json
from pathlib import Path

import numpy as np
from porous_fv import PorousFV1D


def export(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    x = (np.arange(64) + 0.5) / 64
    eps = 0.5 + 0.2 * np.sin(2 * np.pi * x)
    rho = 1.2 + 0.3 * np.cos(2 * np.pi * x)
    dp = 0.02 + 0.005 * np.sin(2 * np.pi * x)
    y = np.array(
        [
            0.3 * np.exp(-(((x - 0.3) / 0.08) ** 2)),
            0.25 * np.exp(-(((x - 0.7) / 0.1) ** 2)),
        ]
    )
    summary = {}
    for name, boundary, m in [
        ("periodic_diffusion", "periodic", 0.0),
        ("wall_diffusion", "wall", 0.0),
        ("periodic_advection", "periodic", 0.025),
    ]:
        base = PorousFV1D(eps, rho, dp, 1 / 64, boundary)
        q = m / base.rho_face
        solver = PorousFV1D(eps, rho, dp, base.dx, boundary, q)
        c0 = solver.r * y
        c = c0.copy()
        dt = 0.9 * solver.stable_dt()
        steps = 250
        first = solver.step(c, dt)
        for _ in range(steps):
            c = solver.step(c, dt)
        mass0 = c0.sum(axis=1) * solver.dx
        mass = c.sum(axis=1) * solver.dx
        np.savez(
            output / f"{name}.npz",
            x=x,
            eps=eps,
            rho_g=rho,
            R=solver.r,
            D_p=dp,
            D_eff=eps * dp,
            dx=solver.dx,
            q_face=q,
            mass_flux_face=solver.mass_flux,
            A_face=solver.a_face,
            boundary=boundary,
            C_initial=c0,
            Y_initial=y,
            F_initial=solver.flux(c0),
            C_step1=first,
            C_final=c,
            Y_final=c / solver.r,
            inert_final=solver.r - c.sum(axis=0),
            dt=dt,
            steps=steps,
            time=dt * steps,
        )
        summary[name] = {
            "file": f"{name}.npz",
            "boundary": boundary,
            "cells": 64,
            "species": 2,
            "dt": dt,
            "steps": steps,
            "time": dt * steps,
            "mass_initial": mass0.tolist(),
            "mass_final": mass.tolist(),
            "max_mass_abs_error": float(np.max(np.abs(mass - mass0))),
            "min_C": float(c.min()),
            "min_inert": float((solver.r - c.sum(axis=0)).min()),
        }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="tests/reference/data/porous_fv")
    export(parser.parse_args().output)
