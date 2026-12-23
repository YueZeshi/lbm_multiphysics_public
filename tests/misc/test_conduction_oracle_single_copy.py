"""The slab-conduction oracle must exist once, and be right on its own terms.

Two separate risks, one gate.

1. FORKING.  ``tests/conduction_oracle.series_slab`` is the reference both the
   ax and the 3D conduction gates are scored against, and two instruments that
   produced published numbers used to carry private copies of it --
   ``measure_scalar_omega_bound.py``, which produced the omega* bound
   (0.05993 PASS / 0.06037 FAIL, a 0.1 % margin), and
   ``conduction_production_oracle.py``.  This repository already lost a
   campaign's numbers to a criterion existing as two transcriptions where only
   one got fixed (AGENTS A38: the te-anchor loop was copied, the copy read
   ``1 - p/100`` where the family convention is "fallen to p %", and it
   survived because p = 50 is invariant under the error).  "Exactly one
   definition, and every consumer imports it" is machine-checked now instead of
   being a convention in a docstring.  The consolidation is behaviourally inert:
   the three copies were compared over Fo in [0.005, 1.0] x L in {24, 48} and
   agreed to 0.000e+00, including between their n=200 and n=400 truncations.

2. BEING WRONG.  A shared oracle is also a single point of failure: one typo
   propagates to both formats and looks like agreement.  So the series is
   checked against the PDE it is supposed to solve,
   ``d(theta)/dFo = d2(theta)/dz2``, by finite differences.  That pins the
   transcription this file is most exposed to -- the eigenvalue
   ``lam = m pi / 2`` folding the quarter-range expansion -- which no
   boundary-value spot check would see.

Zero Taichi, zero field allocation, default lane.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from conduction_oracle import series_slab

ROOT = Path(__file__).resolve().parents[2]
ORACLE_FILE = (ROOT / "tests" / "conduction_oracle.py").resolve()
GATES = {
    "ax": ROOT / "tests" / "axisym" / "test_ax_conduction_analytic.py",
    "3d": ROOT / "tests" / "core" / "test_lbm3d_conduction_analytic.py",
    "3d_probe": ROOT / "scripts" / "experiments" / "lbm3d_slab_conduction_rms.py",
    # Both of these carry published readings: the omega* bound (0.05993 PASS /
    # 0.06037 FAIL, a 0.1 % margin) and the production-rung RMS.  A criterion
    # that thin cannot rest on a private copy of the reference.
    "omega_bound": ROOT / "scripts" / "experiments" / "measure_scalar_omega_bound.py",
    "production_rung": ROOT / "scripts" / "experiments" / "conduction_production_oracle.py",
}

# The predicates work on a parsed tree and the file walk only supplies the text,
# so a planted sample goes through the same code the corpus scan uses --
# including the encoding convention, which is where this scanner was blind.
COPY_SRC = "def series_slab(z, fo, n=200):\n    return 0.0\n"
IMPORT_SRC = "from conduction_oracle import series_slab\n"


def _read_source(path: Path) -> str:
    """utf-8-sig, not utf-8.

    A leading BOM is legal Python (the tokenizer strips it), but ``ast.parse``
    on text read as plain utf-8 sees U+FEFF and raises, so a BOM'd file is
    simply invisible to a scanner that does not strip it.  One sat in
    ``scripts/experiments/p7fam_benchmark.py`` exactly that way until; the first version of this gate crashed on it rather than
    scanning it, which is the worse outcome -- a crash reads as a finding, while
    a blind skip reads as a clean repo.
    """
    return path.read_text(encoding="utf-8-sig")


def _defines_series_slab(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "series_slab":
                return True
    return False


def _imports_oracle(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "conduction_oracle":
            if any(alias.name == "series_slab" for alias in node.names):
                return True
    return False


def _imports_the_gate(tree: ast.AST) -> bool:
    """True when the file takes the series through the gate module instead.

    ``scripts/experiments/lbm3d_slab_conduction_rms.py`` is a thin CLI over
    ``tests/core/test_lbm3d_conduction_analytic.py`` -- it calls the gate's own
    ``run_rung`` so that the printed number and the asserted number cannot
    disagree.  Adding a second, direct import of the series there would give the
    file two routes to the same criterion for no benefit.  The property actually
    being protected is "nobody redefines the series", which
    ``test_no_second_definition_anywhere`` checks corpus-wide; this leg is the
    "and everyone reaches the one copy" half, transitively included.
    """
    for node in ast.walk(tree):
        if (isinstance(node, ast.ImportFrom)
                and node.module == "test_lbm3d_conduction_analytic"):
            return True
    return False


def _scan(paths) -> tuple[list, list]:
    """(files defining series_slab, files this scan could not parse)."""
    hits, unparsed = [], []
    for path in paths:
        try:
            tree = ast.parse(_read_source(path))
        except (SyntaxError, UnicodeDecodeError, ValueError):
            unparsed.append(path)
            continue
        if _defines_series_slab(tree):
            hits.append(path)
    return hits, unparsed


def _corpus() -> list[Path]:
    return [
        p
        for sub in ("src", "tests", "scripts")
        for p in (ROOT / sub).rglob("*.py")
    ]


class TestOracleIsOneCopy:
    """The anti-fork half."""

    def test_scanner_actually_read_the_corpus(self):
        """Denominator plus the blindness half: an unparseable file here means
        the 'exactly one' verdict below was reached without reading it."""
        corpus = _corpus()
        assert len(corpus) > 400, f"only {len(corpus)} files scanned -- blind"
        _hits, unparsed = _scan(corpus)
        assert not unparsed, "scan blind to: " + ", ".join(
            str(p.relative_to(ROOT)) for p in unparsed
        )

    def test_no_second_definition_anywhere(self):
        hits, _ = _scan(_corpus())
        assert [h.resolve() for h in hits] == [ORACLE_FILE], (
            "series_slab must be defined once and imported; found definitions in "
            + ", ".join(str(h.relative_to(ROOT)) for h in hits)
        )

    @pytest.mark.parametrize("which", sorted(GATES))
    def test_each_consumer_imports_the_shared_series(self, which):
        path = GATES[which]
        if not path.exists():
            pytest.skip(f"{which} consumer not in the tree yet")
        tree = ast.parse(_read_source(path))
        direct = _imports_oracle(tree)
        via_gate = _imports_the_gate(tree)
        assert direct or via_gate, (
            f"{which} neither imports the shared series nor calls into the gate "
            "that does -- it is reaching the reference by some third route"
        )
        if via_gate and not direct:
            # the transitive claim is only good if the gate it leans on really
            # imports the one copy; otherwise this leg would pass on a broken chain
            gate_tree = ast.parse(_read_source(GATES["3d"]))
            assert _imports_oracle(gate_tree), (
                f"{which} routes through the 3D gate, but that gate no longer "
                "imports the shared series"
            )

    def test_predicates_have_teeth(self):
        """Both directions: a copy is seen, an import is not a copy, and
        dropping the shared import is seen as losing it."""
        assert _defines_series_slab(ast.parse(COPY_SRC))
        assert not _defines_series_slab(ast.parse(IMPORT_SRC))

        assert _imports_oracle(ast.parse(IMPORT_SRC))
        dropped = ast.parse(
            IMPORT_SRC.replace("import series_slab", "import profile_coordinates")
        )
        assert not _imports_oracle(dropped)

        gate_src = "from test_lbm3d_conduction_analytic import run_rung\n"
        assert _imports_the_gate(ast.parse(gate_src))
        assert not _imports_the_gate(ast.parse(IMPORT_SRC))
        # and the transitive route must not be accepted from a file that imports
        # neither -- that is how "it reaches the reference somehow" stays honest
        assert not _imports_the_gate(ast.parse("import numpy\n"))

    def test_a_bom_does_not_blind_the_scan(self, tmp_path):
        planted = tmp_path / "planted_copy.py"
        planted.write_bytes(b"\xef\xbb\xbf" + COPY_SRC.encode("utf-8"))
        hits, unparsed = _scan([planted])
        assert hits == [planted], f"BOM hid the copy (unparsed={unparsed})"
        assert not unparsed


class TestOracleSolvesItsOwnEquation:
    """The being-right half: theta satisfies d(theta)/dFo = d2(theta)/dz2."""

    @pytest.mark.parametrize("fo", [0.02, 0.1, 0.4])
    def test_heat_equation_residual(self, fo):
        """Term by term, sin(lam z) e^{-lam^2 Fo} gives -lam^2 to both
        derivatives, so the identity is exact and a finite-difference check on
        it pins the eigenvalue folding.  Modes with lam^2 Fo >> 1 are
        annihilated by the exponential, so only the first few contribute and
        the stencil error stays far below the tolerance."""
        n_z = 400
        z = (np.arange(n_z) + 0.5) / n_z
        dz = 1.0 / n_z
        d_fo = 2e-4

        theta = series_slab(z, fo)
        d_theta_d_fo = (series_slab(z, fo + d_fo) - series_slab(z, fo - d_fo)) / (
            2 * d_fo
        )
        d2_theta_dz2 = (theta[2:] - 2.0 * theta[1:-1] + theta[:-2]) / (dz * dz)

        interior = slice(1, n_z - 1)
        resid = d_theta_d_fo[interior] - d2_theta_dz2
        scale = max(np.abs(d_theta_d_fo[interior]).max(), np.abs(d2_theta_dz2).max())
        rel = float(np.abs(resid).max() / scale)
        assert rel < 2e-3, (
            f"series is not a solution of the heat equation at Fo={fo}: "
            f"max residual {np.abs(resid).max():.3e} vs scale {scale:.3e} "
            f"(rel {rel:.3e})"
        )

    def test_boundary_and_limit_values(self):
        """theta(0, Fo) = 0 at the stamped face; large Fo equilibrates; Fo -> 0
        returns the uniform initial state away from the face."""
        assert abs(series_slab(np.array([0.0]), 0.5)[0]) < 1e-12
        late = series_slab(np.array([0.5]), 3.0)[0]
        assert abs(late) < 1e-3, f"Fo=3 should be equilibrated, got {late:.2e}"
        start = series_slab(np.linspace(0.05, 0.95, 40), 1e-6)
        assert float(np.abs(start - 1.0).max()) < 0.1, (
            f"Fo->0 should be the initial state, got "
            f"{start.min():.3f}..{start.max():.3f}"
        )
