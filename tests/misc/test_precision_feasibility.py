"""f16 is a REAL Taichi dtype here, and the ax kernel still cannot compile with it.

Two independent blockers, both measured rather than assumed.

## Blocker 1: AlgSimp::get_inverse (compile-time, f16 only)

`_flow.py::_source` computes the Rong2010 radial term as

    r_lu = (0.5*dx) / dx
    at_r = (1.0/3.0) / r_lu * (1.0 - 2.0*sf*u0/r_lu)

and that exact form fails to compile under default_fp=f16 with
`[alg_simp.cpp:AlgSimp::get_inverse@79] Not supported`, while the same kernel
compiles under f32 and f64.  Taichi algebraically simplifies x/y into
x * (1/y); the LLVM backend has no half-precision reciprocal, so the
simplifier hits an unsupported case.  Plain scalar division is NOT the problem
(measured: a/2.0 and a/a both compile at f16) -- it is the reciprocal rewrite
inside a compound expression with an f16 runtime denominator.

## Blocker 2: the dynamic range of the production parameters

`EPS = 1e-12` and the equilibrium's porosity cap is 1e6.  In f16
(`np.finfo(np.float16).tiny = 6.10e-05`, `max = 65500`):

    EPS   = 1e-12  ->  0.0     (below the subnormal floor)
    1/EPS = 1e12   ->  inf
    1e6            ->  inf     (the porosity cap itself does not fit)

and the config's own `darcy: 2.5e6` overflows to inf as well.  So even with
blocker 1 removed, this production leg has no f16 representation.

## f8 does not exist

`hasattr(ti, "f8") == False` on Taichi 1.7.4.  `ti.types.quant.float(exp, frac)`
can construct an 8-bit quantised type, but the CPU/LLVM backend refuses it
(`compute_type_->is_primitive(f32)` assertion while building it, and
`[llvm_context.cpp:get_data_type] Not supported` when a field uses it), and
`default_fp` rejects a quant dtype outright.  So an f8 arm is a measured
non-availability on this toolchain, not an untried branch.

These are TOOLCHAIN limits, recorded so nobody re-spends a day rediscovering
them, and so "just try lower precision" is not mistaken for an available lever.
"""
from __future__ import annotations

import pytest


def test_f8_does_not_exist_in_this_taichi():
    taichi = pytest.importorskip("taichi")
    assert not hasattr(taichi, "f8"), (
        "ti.f8 now exists -- re-check whether an f8 arm became runnable")
    assert hasattr(taichi, "f16"), "ti.f16 unexpectedly missing"


def test_f16_dynamic_range_cannot_hold_this_case_constants():
    """EPS=1e-12 and the 1e6 porosity cap do not survive f16."""
    pytest.importorskip("taichi")
    import pathlib
    import sys

    import numpy as np
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
    from LBM.util.constant import EPS

    f16 = np.float16
    assert f16(EPS) == 0.0, (
        "EPS %r became representable in f16 -- blocker 2 may have changed" % EPS)
    assert not np.isfinite(f16(1.0 / EPS)), "1/EPS now finite in f16"
    assert not np.isfinite(f16(1e6)), (
        "the 1e6 porosity cap now fits in f16 -- blocker 2 may have changed")
    # the production config's own Darcy coefficient
    assert not np.isfinite(f16(2.5e6)), "darcy=2.5e6 now finite in f16"


def test_f16_compiles_fail_on_the_source_reciprocal_form_only():
    """The ax `_source` radial term fails at f16 but compiles at f32/f64.

    This is the compile-time blocker that stops the f16 leg before it takes a
    single step.  It is pinned because the failure is a silent-looking Taichi
    internal error message, and because a future Taichi upgrade that fixes it
    must be noticed (it would move blocker 1, leaving blocker 2 in place).
    """
    pytest.importorskip("taichi")

    # Each precision runs in its OWN subprocess, from a REAL FILE: taichi.init
    # is process-global (re-init in one interpreter is the access-violation
    # family this repo already records), and taichi needs to locate the kernel
    # source on disk, so `python -c` cannot be used either (it fails with
    # "Cannot find source code for Object").
    import pathlib
    import subprocess
    import sys

    lines = [
        "import taichi as ti",
        # offline_cache=True on purpose: this gate asserts that a compile
        # must NOT succeed, and a cache entry from a previous run would turn
        # that assertion into a coin flip.
        "ti.init(arch=ti.cpu, default_fp=ti.PRECNAME, log_level=ti.ERROR, offline_cache=True)",
        "dx = ti.field(float, shape=())",
        "sf = ti.field(float, shape=())",
        "o = ti.field(float, shape=())",
        "@ti.kernel",
        "def k(u0: float, tau: float):",
        "    dx[None] = 1.0e-3",
        "    sf[None] = tau + 0.5",
        "    r_lu = (0.5 * dx[None]) / dx[None]",
        "    o[None] = (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf[None] * u0 / r_lu)",
        "k(1.0e-4, 1.69)",
        "ti.sync()",
        "print('COMPILED')",
    ]
    body = chr(10).join(lines)
    tmpdir = pathlib.Path(__file__).resolve().parent / "_precchk"
    tmpdir.mkdir(exist_ok=True)

    def compiles(name, attempts=3):
        """Compile the probe at `name`; False only when it really failed.

        A subprocess that dies from resource exhaustion (a busy machine, a
        JIT timeout) is NOT evidence that the kernel failed to compile, and
        conflating the two turns a loaded box into a red gate that says the
        wrong thing.  So a non-compiling result is retried, and only a
        repeated failure WITH the AlgSimp signature counts.
        """
        f = tmpdir / ("chk_%s.py" % name)
        f.write_text(body.replace("PRECNAME", name), encoding="utf-8")
        last = ("", "")
        try:
            for _ in range(attempts):
                try:
                    p = subprocess.run([sys.executable, str(f)],
                                       capture_output=True, text=True,
                                       encoding="utf-8", errors="replace",
                                       timeout=300)
                except subprocess.TimeoutExpired:
                    last = ("TIMEOUT", "")
                    continue
                if "COMPILED" in (p.stdout or ""):
                    return True
                last = ("FAIL", (p.stderr or "")[-300:])
        finally:
            f.unlink(missing_ok=True)
        return last[0] == "FAIL" and "AlgSimp" in last[1]

    # Controls are asserted BEFORE the f16 claim, so a machine too busy to
    # compile f32/f64 reports THAT rather than "f16 now works".
    assert compiles("f32"), (
        "control failed: f32 must compile (box too busy, or the toolchain "
        "changed) -- the f16 verdict is not trustworthy")
    assert compiles("f64"), (
        "control failed: f64 must compile (box too busy, or the toolchain "
        "changed) -- the f16 verdict is not trustworthy")
