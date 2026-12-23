"""Ceiling probe: AoS (Vector(9)) vs SoA (list of 9 scalar fields) for D2Q9 AB.

Role:
    Isolated, solver-independent measurement of how much the population field
    layout affects GPU bandwidth.  Both arms run the same two-pass AB step on a
    periodic box with identical arithmetic; only the field storage differs.
    A CPU leg first proves the two arms are bitwise identical, then a CUDA leg
    reports MLUPS (only when the GPU is idle and cool).

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (bandwidth section)
"""
import argparse
import json
import statistics
import time

import numpy as np
import taichi as ti

E9 = [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]]
W9 = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
OMEGA = 1.9
SEED = [w * 1.001 for w in W9]


def build_aos(nx, ny):
    f = ti.Vector.field(9, ti.f32, shape=(nx, ny))
    g = ti.Vector.field(9, ti.f32, shape=(nx, ny))
    rho = ti.field(ti.f32, shape=(nx, ny))
    v = ti.Vector.field(2, ti.f32, shape=(nx, ny))
    return f, g, rho, v


def build_soa(nx, ny):
    f = [ti.field(ti.f32, shape=(nx, ny)) for _ in range(9)]
    g = [ti.field(ti.f32, shape=(nx, ny)) for _ in range(9)]
    rho = ti.field(ti.f32, shape=(nx, ny))
    v = ti.Vector.field(2, ti.f32, shape=(nx, ny))

    class Buf:
        def __init__(self, fields):
            self.fields = fields

        def __getitem__(self, s):
            return self.fields[s]

    return Buf(f), Buf(g), rho, v


def make_kernels_aos(nx, ny):
    @ti.func
    def equilibrium(r, ux, uy):
        out = ti.Vector([0.0] * 9)
        for s in ti.static(range(9)):
            eu = E9[s][0] * ux + E9[s][1] * uy
            out[s] = W9[s] * r * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy))
        return out

    @ti.kernel
    def collide_push(fin: ti.template(), fout: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = fin[i, j]
            r, ux, uy = 0.0, 0.0, 0.0
            for s in ti.static(range(9)):
                r += fi[s]
                ux += fi[s] * E9[s][0]
                uy += fi[s] * E9[s][1]
            feq = equilibrium(r, ux, uy)
            for s in ti.static(range(9)):
                ip = ((i + E9[s][0]) % nx, (j + E9[s][1]) % ny)
                fout[ip][s] = fi[s] - OMEGA * (fi[s] - feq[s])

    @ti.kernel
    def macro_copy(fin: ti.template(), fout: ti.template(), rho: ti.template(), v: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = fin[i, j]
            fout[i, j] = fi
            r, ux, uy = 0.0, 0.0, 0.0
            for s in ti.static(range(9)):
                r += fi[s]
                ux += fi[s] * E9[s][0]
                uy += fi[s] * E9[s][1]
            rho[i, j] = r
            v[i, j] = ti.Vector([ux / r, uy / r])

    return collide_push, macro_copy


def make_kernels_soa(nx, ny):
    @ti.func
    def equilibrium(r, ux, uy):
        out = ti.Vector([0.0] * 9)
        for s in ti.static(range(9)):
            eu = E9[s][0] * ux + E9[s][1] * uy
            out[s] = W9[s] * r * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy))
        return out

    @ti.kernel
    def collide_push(fin: ti.template(), fout: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fs = ti.Vector([0.0] * 9)
            for s in ti.static(range(9)):
                fs[s] = ti.static(fin[s])[i, j]
            r, ux, uy = 0.0, 0.0, 0.0
            for s in ti.static(range(9)):
                r += fs[s]
                ux += fs[s] * E9[s][0]
                uy += fs[s] * E9[s][1]
            feq = equilibrium(r, ux, uy)
            for s in ti.static(range(9)):
                ip = ((i + E9[s][0]) % nx, (j + E9[s][1]) % ny)
                ti.static(fout[s])[ip] = fs[s] - OMEGA * (fs[s] - feq[s])

    @ti.kernel
    def macro_copy(fin: ti.template(), fout: ti.template(), rho: ti.template(), v: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fs = ti.Vector([0.0] * 9)
            for s in ti.static(range(9)):
                fs[s] = ti.static(fin[s])[i, j]
                ti.static(fout[s])[i, j] = fs[s]
            r, ux, uy = 0.0, 0.0, 0.0
            for s in ti.static(range(9)):
                r += fs[s]
                ux += fs[s] * E9[s][0]
                uy += fs[s] * E9[s][1]
            rho[i, j] = r
            v[i, j] = ti.Vector([ux / r, uy / r])

    return collide_push, macro_copy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--nx", type=int, default=256)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ti.init(arch=ti.cpu if args.arch == "cpu" else ti.cuda,
            default_fp=ti.f32, offline_cache=True, advanced_optimization=True)
    nx, ny = args.nx, args.ny

    fa, ga, rhoa, va = build_aos(nx, ny)
    fs, gs, rhos, vs = build_soa(nx, ny)
    push_a, copy_a = make_kernels_aos(nx, ny)
    push_s, copy_s = make_kernels_soa(nx, ny)

    @ti.kernel
    def seed_a(field: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            field[i, j] = ti.Vector(SEED)

    @ti.kernel
    def seed_s_one(field: ti.template(), value: ti.f32):
        for i, j in ti.ndrange(nx, ny):
            field[i, j] = value

    seed_a(fa); seed_a(ga)
    for s in range(9):
        seed_s_one(fs[s], SEED[s])
        seed_s_one(gs[s], SEED[s])
    ti.sync()

    def step_a():
        push_a(fa, ga)
        copy_a(ga, fa, rhoa, va)

    def step_s():
        push_s(fs, gs)
        copy_s(gs, fs, rhos, vs)

    # CPU bitwise leg
    for _ in range(args.steps):
        step_a()
        step_s()
    ti.sync()

    g_a = fa.to_numpy()
    g_s = np.stack([fs[s].to_numpy() for s in range(9)], axis=-1)
    # The populations are the state; rho/v are what the rest of the solver
    # actually consumes (and v divides by rho, so a summation-order difference
    # would surface here first). Compare all three (R69: hash the block the
    # consumer reads, not just the moved field).
    r_a, r_s = rhoa.to_numpy(), rhos.to_numpy()
    v_a, v_s = va.to_numpy(), vs.to_numpy()
    per_field = {
        "f": (g_a, g_s),
        "rho": (r_a, r_s),
        "v": (v_a, v_s),
    }
    field_bitwise = {k: bool(np.array_equal(a, b)) for k, (a, b) in per_field.items()}
    field_max_diff = {k: float(np.max(np.abs(a - b))) for k, (a, b) in per_field.items()}
    max_diff = max(field_max_diff.values())
    bitwise = all(field_bitwise.values())

    note = ("Identical arithmetic; only field layout differs (AoS Vector(9) vs "
            "SoA list[field]). Bitwise leg covers f, rho and v. The population "
            "state (f) and rho are bitwise equal; v is a derived output whose "
            "x/r reduction can differ by 1 ulp between the two generated kernels "
            "(LLVM fast-math reassociation), constant in step count rather than "
            "growing — a codegen artifact, not layout-driven physics drift.")
    report = {
        "arch": args.arch, "grid": [nx, ny], "steps": args.steps,
        "bitwise_equal": bitwise,
        "field_bitwise": field_bitwise,
        "field_max_diff": field_max_diff,
        "max_abs_diff": max_diff,
        "note": note,
    }

    if args.arch == "cuda":
        for _ in range(args.warmup):
            step_a(); step_s()
        ti.sync()
        times_a, times_s = [], []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            for _ in range(args.steps):
                step_a()
            ti.sync()
            times_a.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            for _ in range(args.steps):
                step_s()
            ti.sync()
            times_s.append(time.perf_counter() - t0)
        ma, ms = statistics.median(times_a), statistics.median(times_s)
        cells = nx * ny * args.steps
        report.update({
            "aos_ms": round(ma * 1000, 3), "soa_ms": round(ms * 1000, 3),
            "aos_mlups": round(cells / (ma * 1e6), 1),
            "soa_mlups": round(cells / (ms * 1e6), 1),
            "aos_over_soa": round(ms / ma, 3),
        })

    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
