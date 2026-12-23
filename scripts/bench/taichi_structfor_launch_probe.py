"""Count device launches for two top-level struct-fors vs one fused loop.

Role:
    Reproducible probe for the ax swap-fold design question: can the G_buffer
    -> G_comp copy be moved into a SECOND struct-for inside ab_macro_from_G
    (keeping the macro loop byte-identical, hence readout bit-identical) while
    still saving a launch?  Taichi 1.7.4 lowers each top-level struct-for to its
    own kernel, so two loops = two launches = no saving; the 1-ulp readout diff
    from folding into the SAME loop is therefore intrinsic, not fixable by a
    codegen-neutral reshuffle.  Pure instrumentation, no solver code.
Callers:
    scripts/experiments/taichi_structfor_launch_ab.py and
    tests/misc/test_taichi_structfor_launch.py (CPU leg); run directly for CUDA.
"""
from __future__ import annotations

import contextlib
import io
import sys

import taichi as ti

N = 65536


def build():
    """Create fields + kernels AFTER ti.init (fields cannot precede init)."""
    a = ti.field(ti.f32, shape=N)
    b = ti.field(ti.f32, shape=N)

    @ti.kernel
    def two_loops():
        for i in a:
            a[i] = i * 1.001
        for i in b:
            b[i] = a[i] + 1.0

    @ti.kernel
    def one_loop():
        for i in a:
            a[i] = i * 1.001
            b[i] = a[i] + 1.0

    return two_loops, one_loop


def launch_count(fn) -> int:
    ti.profiler.clear_kernel_profiler_info()
    for _ in range(5):
        fn()
    s = io.StringIO()
    with contextlib.redirect_stdout(s):
        ti.profiler.print_kernel_profiler_info("count")
    return sum("range_for" in line for line in s.getvalue().splitlines())


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    ti.init(arch=ti.cuda if which == "cuda" else ti.cpu, kernel_profiler=True)
    two_loops, one_loop = build()
    n_two, n_one = launch_count(two_loops), launch_count(one_loop)
    print(f"arch={which} two_loops_launches={n_two} one_loop_launches={n_one}")
    # Invariant: two top-level struct-fors are two launches, one fused loop one.
    return 0 if (n_two == 2 and n_one == 1) else 1


if __name__ == "__main__":
    raise SystemExit(main())
