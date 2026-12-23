"""Replica of the LBM2D TS (solid temperature) collide/stream/macro chain.

Copies the exact production arithmetic (bgk_collide_D2Q5 + confined streaming
+ macro recovery with dS zero/rebook) into a standalone 5-population field on
an 8x8 all-solid periodic box, with a continuous exchange source booked at
the inlet column. Compares the replica against the production layer case
behaviour: the production run retains <1% of the booked source; this probe
determines whether the replica retains it (production path has an extra
destroying piece) or leaks it too (the copied arithmetic itself is broken).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ts_source_replica_probe.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import taichi as ti  # noqa: E402

ti.init(arch=ti.cpu, default_fp=ti.f32)

N = 8
w5 = [0.25, 0.1875, 0.1875, 0.1875, 0.1875]
e5 = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
LR = [0, 2, 1, 4, 3]

g_comp = [ti.field(float, shape=(N, N)) for _ in range(5)]
G_comp = [ti.field(float, shape=(N, N)) for _ in range(5)]
dS = ti.field(float, shape=(N, N))
S = ti.field(float, shape=(N, N))
tau_field = ti.field(float, shape=())
booked_total = ti.field(float, shape=())
applied_in_replica = ti.field(float, shape=())


@ti.kernel
def init_fields():
    for i, j in S:
        for q in ti.static(range(5)):
            g_comp[q][i, j] = 0.0
            G_comp[q][i, j] = 0.0
        S[i, j] = 0.0
        dS[i, j] = 0.0


@ti.kernel
def step_replica():
    """Mirror of step_ab_scalar_sources (collide+stream) and
    step_ab_macro_scalar (macro: S=ΣG, zero dS, rebook), all-solid."""
    # ── K2: collide + stream (production arithmetic) ──
    for i, j in S:
        omega = 1.0 / tau_field[None]
        g_local = ti.Vector([g_comp[q][i, j] for q in ti.static(range(5))])
        S_local = S[i, j]
        g_collided = ti.Vector([0.0] * 5)
        for q in ti.static(range(5)):
            invar = w5[q]
            geq = invar * S_local
            g_collided[q] = g_local[q] - omega * (g_local[q] - geq)
            g_collided[q] += invar * dS[i, j]
        # stream: all neighbors are solid (0.5 > 0) -> plain streaming,
        # domain faces bounce back in place
        for q in ti.static(range(5)):
            ip = (i + e5[q][0]) % N, (j + e5[q][1]) % N
            G_comp[q][ip[0], ip[1]] = g_collided[q]
    # ── K4: macro recovery + zero/rebook dS ──
    for i, j in S:
        S[i, j] = G_comp[0][i, j] + G_comp[1][i, j] + G_comp[2][i, j] \
            + G_comp[3][i, j] + G_comp[4][i, j]
        for q in ti.static(range(5)):
            g_comp[q][i, j] = G_comp[q][i, j]
        # exchange source rebook: constant +book at column 0
        dS[i, j] = 2.547e-3 if i < 2 else 0.0
        booked_total[None] += dS[i, j]


def main():
    init_fields()
    tau_field[None] = 0.59  # D_lu = 0.03 -> omega 1.695 (the layer value)
    print("step  S_total   booked_total  retained%")
    for k in range(1, 301):
        step_replica()
        if k % 50 == 0:
            S_total = float(S.to_numpy().sum())
            book = float(booked_total[None])
            ret = S_total / book * 100.0 if book > 0 else 0.0
            print(f"{k:5d}  {S_total:.6f}  {book:.6f}  {ret:8.2f}")


if __name__ == "__main__":
    main()
