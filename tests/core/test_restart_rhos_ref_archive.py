"""Role: gate -- every format must archive and restore rhos_ref (the denominator of
thermalDiff: derived), and each must restore it AFTER the block that restores rhos.

Callers: pytest tests/core/test_restart_rhos_ref_archive.py (fast lane, no Taichi init).

Why this gate exists (README 8.92 / OI-12, 2026-11-21)
-----------------------------------------------------
rhos_ref is the t=0 apparent solid density the tabulated conductivity was paired with
(src/LBM/common/_thermal_base.py:196-216, src/LBM/LBM_ax/_step_sources.py:505). It is
seeded only from the config path (set_porous_solid / set_solid_density), and
src/LBM/run/runner.py:344-366 SKIPS the config when restarting -- so a checkpoint that
does not carry the field hands back 0, max(0, tol) collapses the denominator and solid
conduction freezes (measured: D ~2.8e7, omega ~9e-9). 3D was fixed first; 2D and ax had
the same hazard because their seeding lives in the same config-only path.

Teeth (R62): test_detector_has_teeth strips the block from a copy of each source, and
test_ordering_leg_has_teeth builds a synthetic module with the restore placed before the
poro loader. Both must go red, and the synthetic good-ordering twin must stay green.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SOURCES = {
    "2D": REPO / "src" / "LBM" / "LBM2D" / "_io_output.py",
    "3D": REPO / "src" / "LBM" / "LBM3D" / "_io_output.py",
    "ax": REPO / "src" / "LBM" / "LBM_ax" / "_io.py",
}

GUARD = 'getattr(self, "rhos_ref", None) is not None'
KEY = '"rhos_ref" in ckpt'


def _function_source(text: str, name: str) -> str:
    """Source of method name (first definition found), via the AST, no import."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            seg = ast.get_source_segment(text, node)
            if seg is None:
                raise AssertionError(f"cannot read source segment of {name}")
            return seg
    raise AssertionError(f"{name} is not defined")


def check_export(text: str) -> list[str]:
    """Problems with export_checkpoint: it must write the key behind a field guard."""
    src = _function_source(text, "export_checkpoint")
    problems = []
    if 'data["rhos_ref"]' not in src:
        problems.append('export_checkpoint never writes data["rhos_ref"]')
    if GUARD not in src:
        problems.append("export does not guard on the field existing")
    return problems


def check_import(text: str) -> list[str]:
    """Problems with import_checkpoint: key guard, fallback, warning and ordering."""
    src = _function_source(text, "import_checkpoint")
    problems = []
    if KEY not in src:
        problems.append('import has no "rhos_ref" in ckpt branch (legacy archives)')
    if "logger.warning" not in src or "rhos_ref" not in src.split("logger.warning")[-1]:
        problems.append("the legacy-archive fallback does not warn about rhos_ref")
    if "self.rhos_ref.from_numpy" not in src:
        problems.append("import never restores the field (neither branch)")
    poro = src.find("_ckpt_load_poro(")
    restore = src.find(KEY)
    if poro < 0 or restore < 0:
        problems.append("cannot locate the poro loader or the restore block")
    elif restore < poro:
        problems.append(
            "rhos_ref is restored BEFORE the poro loader: a legacy archive would "
            "freeze at 0 instead of at the restored density"
        )
    return problems


def test_every_format_archives_rhos_ref() -> None:
    for label, path in SOURCES.items():
        problems = check_export(path.read_text(encoding="utf-8"))
        assert not problems, f"{label} ({path}): {problems}"


def test_every_format_restores_rhos_ref_after_rhos() -> None:
    for label, path in SOURCES.items():
        problems = check_import(path.read_text(encoding="utf-8"))
        assert not problems, f"{label} ({path}): {problems}"


def test_detector_has_teeth() -> None:
    """Strip the key from a copy of each source: both checkers must go red."""
    for label, path in SOURCES.items():
        text = path.read_text(encoding="utf-8")
        assert not check_export(text) and not check_import(text), f"{label} baseline is red"

        stripped_export = text.replace('data["rhos_ref"]', 'data["rhos_ref_disabled"]')
        assert check_export(stripped_export), f"{label}: export check has no teeth"

        stripped_import = text.replace(KEY, '"rhos_ref_removed" in ckpt')
        assert check_import(stripped_import), f"{label}: import check has no teeth"


def _synthetic_import(poro_first: bool) -> str:
    """Minimal import_checkpoint; poro_first picks the good vs bad ordering."""
    restore = [
        "if " + GUARD + ":",
        "    if " + KEY + ":",
        '        self.rhos_ref.from_numpy(ckpt["rhos_ref"])',
        "    else:",
        '        logger.warning("  checkpoint has no rhos_ref (legacy archive)")',
    ]
    body = ["self._ckpt_load_metadata(ckpt)"]
    if poro_first:
        body += ["self._ckpt_load_poro(ckpt, logger)"] + restore
    else:
        body += restore + ["self._ckpt_load_poro(ckpt, logger)"]
    body.append("ckpt.close()")
    head = "def import_checkpoint(self, path, config, logger):"
    return head + "\n" + "\n".join("    " + line for line in body) + "\n"


def test_ordering_leg_has_teeth() -> None:
    """Restoring rhos_ref before the poro loader must be rejected.

    This leg uses a synthetic module: ast.get_source_segment returns the method with its
    first line dedented while the body keeps its indentation, so a mutated real segment is
    not re-parseable (measured: IndentationError at the moved statement). The detector
    logic is what is under test here, and the good-ordering twin proves it is not always
    red (R62: a leg that cannot pass is not a leg).
    """
    problems = check_import(_synthetic_import(poro_first=False))
    assert any("BEFORE the poro loader" in p for p in problems), problems

    good = _synthetic_import(poro_first=True)
    assert not check_import(good), check_import(good)
