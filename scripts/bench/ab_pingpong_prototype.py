"""Ceiling probe: does a ping-pong AB step (no F->f copy) beat the two-pass push?

Standalone D2Q9 probe, no solver code involved.  Both arms run the same
collision+stream kernel; they differ only in the macro pass:

* ``copy``  -- ``ab_macro_flow`` shape used by the solver: read F, sum rho/v AND
  copy F into f, so the next collision reads f again (two full passes).
* ``pingpong`` -- the macro pass only sums rho/v; the next collision reads F
  directly and writes the other buffer (arm A: f->F, arm B: F->f), so the copy
  disappears (still two passes, but one buffer stream less).

Run:  python scripts/bench/ab_pingpong_prototype.py --nx 1024 --ny 512
"""

import argparse
import json
import time

import taichi as ti

E9 = [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]]
W9 = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
OMEGA = 1.9
SEED = [w * 1.001 for w in W9]


def build(nx: int, ny: int):
    f = ti.Vector.field(9, ti.f32, shape=(nx, ny))
    g = ti.Vector.field(9, ti.f32, shape=(nx, ny))
    rho = ti.field(ti.f32, shape=(nx, ny))
    v = ti.Vector.field(2, ti.f32, shape=(nx, ny))
    return f, g, rho, v


def make_kernels(nx: int, ny: int):
    @ti.func
    def equilibrium(r, ux, uy):
        out = ti.Vector([0.0] * 9)
        for s in ti.static(range(9)):
            eu = E9[s][0] * ux + E9[s][1] * uy
            out[s] = W9[s] * r * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy))
        return out

    @ti.kernel
    def collide_push(fin: ti.template(), fout: ti.template(), rho: ti.template(), v: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = fin[i, j]
            r = 0.0
            ux = 0.0
            uy = 0.0
            for s in ti.static(range(9)):
                r += fi[s]
                ux += fi[s] * E9[s][0]
                uy += fi[s] * E9[s][1]
            feq = equilibrium(r, ux, uy)
            for s in ti.static(range(9)):
                ip = (i + E9[s][0], j + E9[s][1])
                if 0 <= ip[0] < nx and 0 <= ip[1] < ny:
                    fout[ip][s] = fi[s] - OMEGA * (fi[s] - feq[s])

    @ti.kernel
    def macro_sum(fin: ti.template(), rho: ti.template(), v: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = fin[i, j]
            r = 0.0
            ux = 0.0
            uy = 0.0
            for s in ti.static(range(9)):
                r += fi[s]
                ux += fi[s] * E9[s][0]
                uy += fi[s] * E9[s][1]
            rho[i, j] = r
            v[i, j] = ti.Vector([ux / r, uy / r])

    @ti.kernel
    def macro_copy(fin: ti.template(), fout: ti.template(), rho: ti.template(), v: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = fin[i, j]
            fout[i, j] = fi
            r = 0.0
            ux = 0.0
            uy = 0.0
            for s in ti.static(range(9)):
                r += fi[s]
                ux += fi[s] * E9[s][0]
                uy += fi[s] * E9[s][1]
            rho[i, j] = r
            v[i, j] = ti.Vector([ux / r, uy / r])

    return collide_push, macro_sum, macro_copy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=1024)
    ap.add_argument("--ny", type=int, default=512)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ti.init(arch=ti.cuda, default_fp=ti.f32, offline_cache=True, advanced_optimization=True)
    nx, ny = args.nx, args.ny
    f, g, rho, v = build(nx, ny)
    collide_push, macro_sum, macro_copy = make_kernels(nx, ny)

    @ti.kernel
    def seed(field: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            field[i, j] = ti.Vector(SEED)

    seed(f)
    seed(g)
    ti.sync()

    def arm_copy(steps: int) -> None:
        for _ in range(steps):
            collide_push(f, g, rho, v)
            macro_copy(g, f, rho, v)

    def arm_pingpong(steps: int) -> None:
        for _ in range(steps):
            collide_push(f, g, rho, v)
            macro_sum(g, rho, v)
            collide_push(g, f, rho, v)
            macro_sum(f, rho, v)
            # two lattice steps per iteration; caller divides steps accordingly

    def time_arm(fn, steps: int):
        out = []
        fn(args.warmup)
        for _ in range(args.repeats):
            ti.sync()
            t0 = time.perf_counter()
            fn(steps)
            ti.sync()
            out.append((time.perf_counter() - t0) * 1000.0 / steps)
        return out

    copy_ms = time_arm(arm_copy, args.steps)
    # ping-pong does 2 steps per loop iteration
    pp_ms = [x / 2.0 for x in time_arm(arm_pingpong, args.steps // 2)]

    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    rep = {
        "kind": "ab_pingpong_ceiling",
        "grid": [nx, ny],
        "copy_ms_per_step": copy_ms,
        "pingpong_ms_per_step": pp_ms,
        "copy_median": med(copy_ms),
        "pingpong_median": med(pp_ms),
        "copy_mlups": nx * ny / (med(copy_ms) * 1e3),
        "pingpong_mlups": nx * ny / (med(pp_ms) * 1e3),
        "speedup": med(copy_ms) / med(pp_ms) if med(pp_ms) else None,
        "note": "standalone probe: D2Q9 AB, no BCs, no sparse mask, no Taichi BC kernels; compare the two arms only with each other",
    }
    print(json.dumps(rep, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
