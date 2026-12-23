"""Pin the two source-shape cleanups in the 3D/2D AB path.

Role:
    AST gate over (1) the collapsed BGK-only source-injection guard in
    LBM3D `_ab_scalar_collide_source`, and (2) the all-periodic pure-flow
    gate on the no-op NEE BC tail in both 2D and 3D step orchestration.

    Both changes are compile-time/host-only: no kernel statement is added,
    removed or reordered, so canonical fields are bitwise unchanged. The
    gate reads the current tree; re-introducing the redundant double guard
    or dropping the periodic gate turns it red without a GPU.

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (AB closed directions)
"""
import ast
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]


def _func(rel, name, text=None):
    if text is None:
        text = (REPO / rel).read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node, text
    raise AssertionError(f"{name} not found in {rel} (gate has no teeth)")


def _seg(rel, name, anchor, text=None):
    node, text = _func(rel, name, text)
    seg = ast.get_source_segment(text, node)
    assert seg is not None, f"cannot read source of {name}"
    idx = seg.find(anchor)
    assert idx >= 0, f"{anchor!r} not in {name} of {rel}"
    return seg[idx:]


D3 = "src/LBM/LBM3D/_evolution.py"
D2 = "src/LBM/LBM2D/_evolution.py"
GUARD3 = "Source injection"
TAIL3 = "The NEE BC tail is a compile-time no-op"
TAIL2 = "R13 mirror of the 3D gate"


def test_3d_source_injection_has_single_mrt_guard():
    seg = _seg(D3, "_ab_scalar_collide_source", GUARD3)
    head = seg.split("if ti.static(self.temperature):", 1)[0]
    pred = "self.collision_model != COLLISION_MODEL.MRT"
    n = head.count(pred)
    assert n == 1, (
        "source injection must have exactly one MRT predicate; found "
        f"{n} (old double guard may have returned)"
    )
    assert "or ti.static(" not in head, "redundant second guard returned"


def _periodic_gate_present(rel, func_name, anchor, call):
    seg = _seg(rel, func_name, anchor)
    ci = seg.find(call, len(anchor))
    assert ci > 0, f"{call} not after {anchor!r} in {func_name}"
    between = seg[len(anchor):ci]
    assert "BC_FLOW.periodic" in between, "periodic predicate missing"
    assert "BC_MODEL.NEE" in between, "NEE scope missing"
    assert "not (" in between, "gate polarity flipped (launch removed broadly)"


def test_3d_bc_tail_gated_on_all_periodic_pure_flow():
    _periodic_gate_present(D3, "step", TAIL3, "self.step_ab_bc_tail(self._ab_bc)")


def test_2d_bc_tail_gated_on_all_periodic_pure_flow():
    _periodic_gate_present(D2, "_step_ab", TAIL2, "self.flow.apply_boundary_model()")


@pytest.mark.parametrize("rel,name,anchor", [
    (D3, "_ab_scalar_collide_source", GUARD3),
    (D3, "step", TAIL3),
    (D2, "_step_ab", TAIL2),
])
def test_gate_has_teeth(rel, name, anchor):
    """Mutation leg: removing the anchor means the source-shape checks above
    cannot locate the region, i.e. the gate would fail on a reverted tree."""
    path = REPO / rel
    original = path.read_text(encoding="utf-8")
    mutated = original.replace(anchor, "MUTATED_ANCHOR_REMOVED", 1)
    assert mutated != original, f"mutation did not apply for {anchor}"
    with pytest.raises(AssertionError):
        _seg(rel, name, anchor, text=mutated)
