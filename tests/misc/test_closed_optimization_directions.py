"""Lock the rejected GPU optimizations so a future commit cannot re-enable them.

Role:
    Static regression gate over the 'closed directions' recorded in
    tests/docs/experiments/gpu_bandwidth_analysis_2026-12-06.md §4. Each was
    measured and rejected with evidence; none is a matter of taste. The gate
    reads the current source, so re-enabling any of them on a later commit
    turns a fast, GPU-free test red before a costly on-site A/B is wasted.
Callers:
    docs/dev/gpu-optimization-iteration-guide.md (section 4, closed directions)

Why static:
    These are all source-shape facts (a default-off env flag, a retained kernel
    call, retained ti.sync()). They need no GPU and importing Taichi here would
    risk a CUDA context next to a running probe, so this module uses ast only.
"""
import ast
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]


def _src(rel):
    return (REPO / rel).read_text(encoding="utf-8")


def _pingpong_defaults(text):
    """Return {env_name: default_literal} for os.environ.get(...) assignments."""
    tree = ast.parse(text)
    out = {}
    for node in ast.walk(tree):
        # The get() sits inside a Compare (``... == "1"``), not as a bare
        # assignment value, so walk every Call node rather than Assign.value.
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not (isinstance(f, ast.Attribute) and f.attr == "get"
                and isinstance(f.value, ast.Attribute)
                and f.value.attr == "environ"):
            continue
        if len(node.args) != 2:
            continue
        name, default = node.args
        if isinstance(name, ast.Constant) and isinstance(default, ast.Constant):
            out[name.value] = default.value
    return out


def _func(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _called_names(fn):
    names = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                names.append(f.attr)
            elif isinstance(f, ast.Name):
                names.append(f.id)
    return names


def test_pingpong_stays_opt_in_off():
    """Ping-pong measured 1.075x and 1 ulp on NEE walls -> default must stay off."""
    defaults = _pingpong_defaults(_src("src/LBM/util/ab_pingpong.py"))
    assert defaults.get("LBM_AB_PINGPONG") == "0", (
        f"AB ping-pong must default OFF (rejected: 1.075x, NEE-wall 1 ulp), got {defaults}")
    assert defaults.get("LBM_AB_PINGPONG_COPY") == "0", (
        f"FORCE_COPY is test-only, must default OFF, got {defaults}")


def test_reg_bouzidi_keep_sync_macro_from_f():
    """Deleting sync_macro_from_f was rejected: it is the sole macro source for
    REGULARIZED/BOUZIDI. Both branches must still call it."""
    tree = ast.parse(_src("src/LBM/LBM2D/_flow.py"))
    fn = _func(tree, "apply_boundary_model")
    assert fn is not None, "apply_boundary_model not found (gate has no teeth)"
    calls = _called_names(fn)
    assert calls.count("sync_macro_from_f") >= 2, (
        "REGULARIZED and BOUZIDI must each keep sync_macro_from_f "
        f"(found {calls.count('sync_macro_from_f')} call(s))")


def test_ax_keeps_its_deliberate_syncs():
    """L12: ax step-end ti.sync() is intentional, not a defect. Removing it gave
    only 1.058x and was rejected. Keep a floor of sync calls in the step module."""
    tree = ast.parse(_src("src/LBM/LBM_ax/_evolution.py"))
    n = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == "sync")
    assert n >= 10, f"ax step module must retain its deliberate ti.sync() calls, found {n}"


@pytest.mark.parametrize("name", ["LBM_AB_PINGPONG", "LBM_AB_PINGPONG_COPY"])
def test_gate_has_teeth_on_default_flip(name):
    """Mutation leg: flipping either env default to '1' must be detected."""
    text = _src("src/LBM/util/ab_pingpong.py")
    mutated = text.replace(f'get("{name}", "0")', f'get("{name}", "1")')
    assert mutated != text, f"mutation did not apply for {name}"
    assert _pingpong_defaults(mutated).get(name) == "1", "gate cannot see a default flip"
