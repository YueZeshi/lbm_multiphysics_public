"""Run a WIP-gated ax AA leg directly, bypassing `pytestmark = skip`.

WHY THIS EXISTS
---------------
The ax AA/MRT/SLBM legs carry a module-level

    pytestmark = pytest.mark.skip(reason="WIP: ax ... AA/MRT/SLBM ...")

so at HEAD  8 of the lane's 9 modules carried that skip and `pytest`
read the ax AA lane as 3 passed / 17 skipped while 17 of its 20 legs never
executed -- and 11 of the 20 are not even collected by the default lane, whose
addopts are `-m 'not slow'`.  A skip is not a green reading, and the
repo's own rule is to ask "did the gate read anything" before trusting a green.

`pytestmark` is applied at COLLECTION time only, so importing the module and
calling the test function directly runs the real body.  That turns an unread
skip into a measurement without editing any tracked test file.

ONE LEG PER PROCESS, on purpose: ~9 accumulated Taichi solvers in one process hit
an access violation at kernel launch (AGENTS, IBM section item 3).  Every leg here
builds 2 solvers, so a single leg per invocation keeps that budget.

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/ax_aa_wip_leg_runner.py \
        --module test_guo2009_aa_single_buffer_taichi \
        --func test_one_field_aa_populations_track_ab \
        [--param BGK]

Exit 0 = the leg PASSED (AA still equals AB), 1 = it failed, 2 = harness error.
ASCII-only prints (the Windows console is GBK).
"""
from __future__ import annotations

import argparse
import functools
import importlib
import pathlib
import sys
import traceback


def _find_root() -> pathlib.Path:
    """Walk up for the repo marker instead of counting parents.

    A fixed `parents[N]` silently points at the wrong directory when the script
    is moved (here: `_tmp/` vs `scripts/experiments/`), and the failure surfaces
    as "module not found" rather than "wrong root" -- so locate the marker.

    WORSE THAN "MODULE NOT FOUND" -- THIS WAS PAID FOR.  A sibling one-shot
    applier written to un-skip these legs used `parents[2]` while sitting at the
    ROOT of a git worktree, which resolved to the MAIN checkout rather than the
    worktree; it then rewrote six test files in ANOTHER SESSION's working tree
    (reverted immediately, tree verified clean).  A wrong root does not fail
    loudly -- it edits the wrong repository.  The marker walk below cannot land
    anywhere but the tree that physically contains this file, which is why every
    script here must use it rather than `parents[N]`.
    """
    here = pathlib.Path(__file__).resolve()
    for cand in [here.parent, *here.parents]:
        if (cand / "pyproject.toml").is_file() and (cand / "tests").is_dir():
            return cand
    raise RuntimeError("repo root (pyproject.toml + tests/) not found above %s" % here)


ROOT = _find_root()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--module", required=True,
                    help="test module stem, e.g. test_guo2009_aa_single_buffer_taichi")
    ap.add_argument("--func", required=True, help="test function name")
    ap.add_argument("--param", default=None,
                    help="COLLISION_MODEL member name to pass, e.g. BGK / MRT")
    ap.add_argument("--param-float", type=float, default=None,
                    help="numeric parameter to pass (e.g. the tau of a "
                         "parametrized convergence leg)")
    ap.add_argument("--param-streaming", default=None,
                    help="STREAMING_MODEL member name to pass, e.g. AB / AA / SLBM")
    ap.add_argument("--list", action="store_true", help="list callables then exit")
    args = ap.parse_args()

    strict_dir = ROOT / "tests" / "axisym" / "strict"
    sys.path.insert(0, str(strict_dir))
    sys.path.insert(0, str(ROOT / "tests"))

    try:
        mod = importlib.import_module(args.module)
    except Exception:
        print("HARNESS ERROR: could not import %s" % args.module)
        traceback.print_exc()
        return 2

    if args.list:
        for name in sorted(dir(mod)):
            if name.startswith("test_"):
                print("  %s" % name)
        return 0

    fn = getattr(mod, args.func, None)
    if fn is None:
        print("HARNESS ERROR: %s has no %s" % (args.module, args.func))
        return 2

    # pytest's session fixture would have done this; calling the leg directly
    # means we must init Taichi ourselves with the SAME settings conftest uses
    # (tests/conftest.py::_ensure_ti) -- otherwise field creation raises
    # "maybe you forgot to call ti.init()", which reads like a test failure.
    import taichi as ti
    try:
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)
    except Exception:
        pass  # already initialised

    print("module : %s" % args.module)
    print("leg    : %s" % args.func)
    if args.param is not None:
        # Resolve the COLLISION_MODEL member by name.
        from LBM.util.flag import COLLISION_MODEL
        param = getattr(COLLISION_MODEL, args.param, None)
        if param is None:
            print("HARNESS ERROR: COLLISION_MODEL has no %s" % args.param)
            return 2
        print("param  : %s = %r" % (args.param, param))
        call = functools.partial(fn, param)
    elif args.param_float is not None:
        print("param  : tau = %r" % args.param_float)
        call = functools.partial(fn, args.param_float)
    elif args.param_streaming is not None:
        # Resolve the STREAMING_MODEL member by name.
        from LBM.util.flag import STREAMING_MODEL
        param = getattr(STREAMING_MODEL, args.param_streaming, None)
        if param is None:
            print("HARNESS ERROR: STREAMING_MODEL has no %s" % args.param_streaming)
            return 2
        print("param  : %s = %r" % (args.param_streaming, param))
        call = functools.partial(fn, param)
    else:
        call = fn

    try:
        call()
    except Exception:
        print("RESULT : FAIL")
        traceback.print_exc()
        return 1
    print("RESULT : PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
