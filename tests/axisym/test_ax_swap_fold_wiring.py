"""Structure gate for the default-on LBM_AX_SWAP_FOLD rollover fold.

Locks the wiring so the flag cannot silently rot:
  1. ax_swap_fold.py reads LBM_AX_SWAP_FOLD, default "1" (ON), "0" is the opt-out;
  2. ab_macro_from_G writes G_comp <- G_buffer under ti.static(AX_SWAP_FOLD);
  3. swap_flow_and_scalar_G guards the flow copy with ti.static(not AX_SWAP_FOLD);
  4. _step_ab guards the swap launch with the temperature/chemistry escape hatch.

Each leg is mutation-tested (rename the flag / invert a guard makes it fail).
The default was flipped opt-in -> ON per R85; leg 1 asserts the new polarity.
Leg 6 locks the R13 format boundary: this is an ax-only flag and must not leak
into the 2D/3D solvers.
"""
from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FLOW = REPO / "src" / "LBM" / "LBM_ax" / "_flow.py"
EVOL = REPO / "src" / "LBM" / "LBM_ax" / "_evolution.py"
FLAG = REPO / "src" / "LBM" / "util" / "ax_swap_fold.py"


def _func_src(path: Path, name: str) -> str:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            seg = ast.get_source_segment(text, node)
            assert seg is not None, f"cannot source-segment {name}"
            return seg
    raise AssertionError(f"function {name!r} not found in {path}")


def test_flag_module_defaults_on() -> None:
    text = FLAG.read_text(encoding="utf-8")
    ast.parse(text)  # syntax leg
    assert "LBM_AX_SWAP_FOLD" in text
    assert 'get(_ENV_KEY, "1")' in text, "flag must default ON (R85)"
    assert '== "1"' in text, "'0' / non-'1' is the documented opt-out"


def test_macro_folds_g_comp_under_flag() -> None:
    src = _func_src(FLOW, "ab_macro_from_G")
    assert "ti.static(AX_SWAP_FOLD)" in src, "ab_macro_from_G missing ti.static(AX_SWAP_FOLD)"
    # the guarded body must actually do the rollover copy
    assert "G_comp[i, j] = self.LBM.G_buffer[i, j]" in src, \
        "no G_comp <- G_buffer rollover copy in ab_macro_from_G"


def test_swap_guards_flow_copy() -> None:
    src = _func_src(EVOL, "swap_flow_and_scalar_G")
    assert "ti.static(not AX_SWAP_FOLD)" in src, "swap flow copy guard missing/inverted"
    assert "self.G_comp[i, j] = self.G_buffer[i, j]" in src, "swap flow copy body missing"


def test_step_ab_guards_launch() -> None:
    src = _func_src(EVOL, "_step_ab")
    guard = "ti.static(not AX_SWAP_FOLD or self.temperature or self.chemistry)"
    assert guard in src, "_step_ab swap-launch guard missing"
    assert src.index(guard) < src.index("self.swap_flow_and_scalar_G()"), \
        "guard must precede the swap launch"


def test_scalar_copy_survives_default_on() -> None:
    """Default-ON fold must not swallow the scalar D2Q5 rollover.

    ``ab_macro_from_G`` now does the flow G_comp <- G_buffer copy for every case,
    so ``swap_flow_and_scalar_G`` gates its *flow* copy with ``not AX_SWAP_FOLD``.
    The *scalar* copies (TF/TS/sp g_comp <- G_comp) use a separate temperature or
    chemistry gate and must stay OUTSIDE the fold gate: otherwise the default-on
    flip would silently drop scalar rollover for thermal/chemical cases even
    though _step_ab still launches the kernel. Lock both halves.
    """
    src = _func_src(EVOL, "swap_flow_and_scalar_G")
    lines = src.splitlines()
    fold_i = next(
        i for i, line in enumerate(lines)
        if "if ti.static(not AX_SWAP_FOLD):" in line
    )
    indent = len(lines[fold_i]) - len(lines[fold_i].lstrip())
    end = len(lines)
    for j in range(fold_i + 1, len(lines)):
        line = lines[j]
        if line.strip() and (len(line) - len(line.lstrip())) <= indent:
            end = j
            break
    fold_block = "\n".join(lines[fold_i:end])
    rest = "\n".join(lines[:fold_i] + lines[end:])

    # The fold gate may hold only the flow D2Q9 copy -- no scalar buffer.
    assert "self.G_comp[i, j] = self.G_buffer[i, j]" in fold_block
    assert "g_comp" not in fold_block, \
        "scalar copy leaked under the fold gate: default-on drops scalar rollover"
    # Liveness: the scalar copies really exist outside the gate (no-TEETH).
    assert "self.TF_g_comp[s][i, j] = self.TF_G_comp[s][i, j]" in rest
    assert "self.sp_g_comp[sp_idx][s]" in rest
    # _step_ab must still launch the kernel when thermal/chem is active.
    assert "or self.temperature or self.chemistry" in _func_src(EVOL, "_step_ab")


def test_flag_is_ax_only() -> None:
    """R13: the rollover fold is ax-specific; 2D/3D must not reference it.

    The ax D2Q9 G=r*f layout and its standalone swap are unique to the axisym
    solver. If someone wires the flag into LBM2D/LBM3D, the default-on flip would
    change those formats too with no A/B evidence. Lock the format boundary.
    """
    for fmt in ("LBM2D", "LBM3D"):
        d = REPO / "src" / "LBM" / fmt
        hits = [
            p for p in d.rglob("*.py")
            if "AX_SWAP_FOLD" in p.read_text(encoding="utf-8")
            or "LBM_AX_SWAP_FOLD" in p.read_text(encoding="utf-8")
        ]
        assert not hits, f"ax-only fold flag leaked into {fmt}: {[p.name for p in hits]}"
