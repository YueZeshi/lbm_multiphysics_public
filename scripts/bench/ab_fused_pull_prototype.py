"""Ceiling probe: can AB's two population passes fuse into one pull kernel?

Standalone D2Q9 probe, no solver code. Traffic analysis (ab_traffic_census)
shows the shipped AB does two full population passes per step:

* collide_push: read 9 at cell i, collide, WRITE 9 at neighbours i+e;
* macro_flow : read 9 at cell i, copy F->f, write rho/v.

That is 9 reads + 9 writes twice = 36 population accesses/cell = 144 B.
A single pull kernel reads the 9 pre-collision neighbours (stream), computes
rho/v from those gathered populations, collides ONCE and writes the 9 values
to its own cell, then writes rho/v: 9 reads + 9 writes = 72 B/cell (2x less).

FINDING (negative): the fused pull is NOT equivalent to the shipped two-pass
AB on a non-uniform field.  AB is collide-then-stream: the collision at cell j
uses rho/u of j's OWN pre-stream populations.  A single pull pass is
stream-then-collide: it gathers post-stream populations from 9 neighbours and
collides with THOSE moments.  The feq arguments differ, so on a gradient field
f/rho/v differ by ~10-20% (see the emitted evidence).  A uniform seed makes the
two agree to 1-2 ulp -- that is the classic R70 no-teeth trap, NOT equivalence.

Consequence: the 2x population-traffic ceiling (144 -> 72 B/cell) is not
reachable by a naive single pull kernel without changing the numerical scheme.
To fuse collide-then-stream faithfully, cell j would need each neighbour's full
9-population pre-collision moments (9x9 reads), which is worse than two passes;
that is why the guide records neighbour-register reuse as a new kernel-family
design.  This probe is a ceiling audit only: no shipped code is touched.

Run:  python scripts/bench/ab_fused_pull_prototype.py --arch cpu --nx 128 --ny 64
CUDA timing is intentionally deferred until the device is free; pass --arch cuda
then.  CPU timings are NOT GPU evidence (see note in the emitted report).
"""
import argparse
import json
import time

import numpy as np
import taichi as ti

E9 = [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]]
W9 = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
OMEGA = 1.7
SEED = [w * 1.001 for w in W9]


def make_kernels(nx: int, ny: int):
    @ti.func
    def equilibrium(r, ux, uy):
        out = ti.Vector([0.0] * 9)
        for s in ti.static(range(9)):
            eu = E9[s][0] * ux + E9[s][1] * uy
            out[s] = W9[s] * r * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy))
        return out

    @ti.func
    def moments(fi):
        r = 0.0
        ux = 0.0
        uy = 0.0
        for s in ti.static(range(9)):
            r += fi[s]
            ux += fi[s] * E9[s][0]
            uy += fi[s] * E9[s][1]
        return r, ux / r, uy / r

    # ---- shipped shape: two passes ----
    @ti.kernel
    def collide_push(fin: ti.template(), fout: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = fin[i, j]
            r, ux, uy = moments(fi)
            feq = equilibrium(r, ux, uy)
            for s in ti.static(range(9)):
                ip = ((i + E9[s][0]) % nx, (j + E9[s][1]) % ny)
                fout[ip][s] = fi[s] - OMEGA * (fi[s] - feq[s])

    @ti.kernel
    def macro_copy(fin: ti.template(), fout: ti.template(), rho: ti.template(), v: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = fin[i, j]
            fout[i, j] = fi
            r, ux, uy = moments(fi)
            rho[i, j] = r
            v[i, j] = ti.Vector([ux, uy])

    # ---- fused pull: ONE pass ----
    @ti.kernel
    def fused_pull(fin: ti.template(), fout: ti.template(), rho: ti.template(), v: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            fi = ti.Vector([0.0] * 9)
            for s in ti.static(range(9)):
                src = ((i - E9[s][0]) % nx, (j - E9[s][1]) % ny)
                fi[s] = fin[src][s]
            r, ux, uy = moments(fi)
            feq = equilibrium(r, ux, uy)
            for s in ti.static(range(9)):
                fout[i, j][s] = fi[s] - OMEGA * (fi[s] - feq[s])
            rho[i, j] = r
            v[i, j] = ti.Vector([ux, uy])

    return collide_push, macro_copy, fused_pull


def seed_fields(f, g, rho, v, nx, ny):
    """Spatially varying seed. A uniform seed makes collide-then-stream and
    stream-then-collide agree trivially (R70 no-teeth trap): every cell sees
    the same populations, so the two schemes are indistinguishable. A gradient
    is required to actually probe the ordering difference."""
    @ti.kernel
    def seed(field: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            gx = (i + 1) / nx
            gy = (j + 1) / ny
            scale = 1.0 + 0.25 * gx + 0.10 * gy
            base = ti.Vector(SEED) * scale
            # direction-dependent tilt, periodic-safe
            base[1] += 0.01 * ti.sin(6.2831853 * gx)
            base[2] += 0.01 * ti.cos(6.2831853 * gy)
            field[i, j] = base
    seed(f)
    seed(g)
    ti.sync()


def classify(fields, growth, ulp):
    """Pure verdict: equivalent only if both frames are within ulp and do not grow."""
    equiv = lambda fc: all(x["max_abs_diff"] <= ulp for x in fc.values())  # noqa: E731
    stable = all(growth[k]["max_abs_diff"] <= fields[k]["max_abs_diff"] + ulp
                 for k in fields)
    if equiv(fields) and equiv(growth) and stable:
        return "NUMERICALLY_EQUIVALENT_ULP"
    return "SCHEMES_DIFFER_NOT_FUSABLE"


def snapshot(f, rho, v):
    return (f.to_numpy().copy(), rho.to_numpy().copy(), v.to_numpy().copy())


def compare(a, b):
    out = {}
    for name, x, y in zip(("f", "rho", "v"), a, b):
        diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
        out[name] = {"bitwise_equal": bool(x.tobytes() == y.tobytes()),
                     "max_abs_diff": float(diff.max()) if diff.size else 0.0}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--growth-step", type=int, default=200,
                    help="run a second (short) equivalence at this step count; "
                         "a growing max-diff means semantic drift, not reassociation")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ti.init(arch=ti.cpu if args.arch == "cpu" else ti.cuda,
            default_fp=ti.f32, offline_cache=True, advanced_optimization=True)
    # Verdict contract: fast-math reassociation gives a constant 1-2 ulp
    # difference that DOES NOT grow with steps (checked by --growth-step).
    # A growing difference would be semantic drift and must fail.
    ulp = 4.0 * np.spacing(np.float32(1.0))
    nx, ny = args.nx, args.ny
    cp, mc, fp = make_kernels(nx, ny)

    # --- equivalence: two independent field sets, same seed, N steps ---
    fa = ti.Vector.field(9, ti.f32, shape=(nx, ny)); fb = ti.Vector.field(9, ti.f32, shape=(nx, ny))
    ga = ti.Vector.field(9, ti.f32, shape=(nx, ny)); gb = ti.Vector.field(9, ti.f32, shape=(nx, ny))
    ra = ti.field(ti.f32, shape=(nx, ny)); rb = ti.field(ti.f32, shape=(nx, ny))
    va = ti.Vector.field(2, ti.f32, shape=(nx, ny)); vb = ti.Vector.field(2, ti.f32, shape=(nx, ny))
    seed_fields(fa, ga, ra, va, nx, ny)
    seed_fields(fb, gb, rb, vb, nx, ny)
    for _ in range(args.steps):
        cp(fa, ga); mc(ga, fa, ra, va)   # shipped: collide+push, then macro copy
    for _ in range(args.steps):
        fp(fb, gb, rb, vb)               # fused: one pull pass
    ti.sync()
    fields = compare(snapshot(fa, ra, va), snapshot(gb, rb, vb))

    # --- growth leg: same check at a larger step count, to rule out drift ---
    seed_fields(fa, ga, ra, va, nx, ny)
    seed_fields(fb, gb, rb, vb, nx, ny)
    for _ in range(args.growth_step):
        cp(fa, ga); mc(ga, fa, ra, va)
        fp(fb, gb, rb, vb)
    ti.sync()
    growth = compare(snapshot(fa, ra, va), snapshot(gb, rb, vb))
    verdict = classify(fields, growth, ulp)

    # --- timing (relative only) ---
    def time_arm(fn, steps):
        fn(args.warmup); ti.sync()
        out = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            fn(steps)
            ti.sync()
            out.append((time.perf_counter() - t0) * 1000.0 / steps)
        return out

    two_pass = time_arm(lambda n: [ (cp(fa, ga), mc(ga, fa, ra, va)) for _ in range(n) ], args.steps)
    fused = time_arm(lambda n: [ fp(fb, gb, rb, vb) for _ in range(n) ], args.steps)
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731

    report = {
        "kind": "ab_fused_pull_ceiling",
        "date": "2026-12-06",
        "arch": args.arch,
        "grid": [nx, ny],
        "steps": args.steps,
        "growth_step": args.growth_step,
        "fields": fields,
        "growth_fields": growth,
        "ulp_tolerance": float(ulp),
        "verdict": verdict,
        "two_pass_ms_per_step": two_pass,
        "fused_ms_per_step": fused,
        "two_pass_median": med(two_pass),
        "fused_median": med(fused),
        "speedup": med(two_pass) / med(fused) if med(fused) else None,
        "population_bytes_per_cell": {"two_pass": 144, "fused": 72, "ceiling": "2x"},
        "note": ("Standalone D2Q9 periodic probe, no BC/sparse/force. Gradient seed: "
                 "uniform seed is a no-teeth trap (both schemes agree to 1-2 ulp because "
                 "collision is translation-invariant there). Timing is relative only. "
                 + ("CPU timing is NOT GPU evidence." if args.arch == "cpu"
                    else "CUDA timing claims only what this probe measures, not solver MLUPS.")),
    }
    print(json.dumps({"verdict": verdict, "speedup": report["speedup"]}, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
    # Both verdicts are valid findings; the probe succeeds as long as it ran.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
