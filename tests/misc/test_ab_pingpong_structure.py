"""Pin the 3D AB ping-pong structure so a later edit cannot silently undo it.

Role:
    Static (AST/text) gate over the parts of the 3D ping-pong that are easy to
    lose in a refactor and hard to notice: the buffer/template parameters of
    ``ab_step_fluid``, the periodic-scope condition, and the export
    normalization that makes ``f_comp`` canonical again before a checkpoint.
Callers:
    docs/dev/gpu-optimization-iteration-guide.md (section 4.15)
"""

import ast
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]


def _src(rel):
    return (REPO / rel).read_text(encoding="utf-8")


def _func(rel, name):
    tree = ast.parse(_src(rel))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node, tree
    raise AssertionError(f"{name} not found in {rel} (gate has no teeth)")


def test_ab_step_fluid_takes_buffer_and_copy_args():
    """The buffer choice must be a kernel argument: a no-arg kernel is compiled
    once, so reading ``self._ab_in`` inside it silently froze the first parity."""
    fn, _ = _func("src/LBM/LBM3D/_evolution.py", "ab_step_fluid")
    names = [a.arg for a in fn.args.args]
    assert names[:4] == ["self", "f_in", "f_out", "do_copy"], (
        f"ab_step_fluid must take (f_in, f_out, do_copy) as template args, got {names}")


def test_pingpong_scope_checks_periodic_and_flag():
    fn, tree = _func("src/LBM/LBM3D/_evolution.py", "_ab_pingpong_active")
    src = ast.get_source_segment(_src("src/LBM/LBM3D/_evolution.py"), fn)
    assert "PINGPONG_ENABLED" in src, "ping-pong must stay behind its env flag"
    assert "BC_FLOW.periodic" in src, (
        "the bitwise-proven all-periodic condition must stay in the activation test")
    assert "NEE" in src, "the NEE branch is parameterized; keep it in the scope test"


def test_export_normalizes_before_snapshot_read():
    """Ping-pong leaves the streamed state in the alternating buffer; an export
    must normalize it back into ``f_comp`` before the `s.f` SOA view is read.
    The dense mirror and its sync kernel were removed (R13/R16); `s.f` is now a
    view over `f_comp`, so ordering is: normalize -> first `self.f.to_numpy()`."""
    text = _src("src/LBM/LBM3D/_io_output.py")
    assert "self.ab_normalize()" in text, "ab_normalize() call was removed from the export"
    assert "self.sync_f_mirrors()" not in text, "removed mirror-sync kernel is still called"
    idx = text.index("self.f.to_numpy()")
    assert text.index("self.ab_normalize()") < idx, (
        "ab_normalize() must run before the checkpoint SOA snapshot is read")
