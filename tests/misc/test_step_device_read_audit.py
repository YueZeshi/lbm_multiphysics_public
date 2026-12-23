"""Gate: no device→host field read in any format's Python-domain step methods.

Complements `test_step_gate_mirrors_2d.py` / `test_ax_step_gate_mirrors.py`,
which check a hard-coded allow-list of 6 gate fields. This gate derives the
FULL ``ti.field`` set from each ``_core.py`` and scans every step-prefixed
Python method, so a newly introduced field read is caught.

Legs:
1. Real source: all three formats parse fields/methods (teeth) and have zero
   ``self.<field>[None]`` LOAD reads in step methods.
2. Teeth (mutation): inject a synthetic `self.t[None]` LOAD into a step method
   and assert the scanner reports it; a clean tree must report none.
"""
import ast

from scripts.experiments.step_device_read_audit import (
    FORMATS,
    ROOT,
    _scan_tree,
    census,
    field_names,
    scan_evolution,
)


def test_real_source_has_no_device_reads_and_has_teeth():
    r = census()
    assert r["verdict"] == "OK", r
    for fmt in FORMATS:
        f = r["formats"][fmt]
        assert f["fields_parsed"] >= 10, (fmt, "field parse produced no teeth")
        assert f["methods_scanned"], (fmt, "no step method scanned")
        assert f["device_reads"] == [], (fmt, f["device_reads"])


def test_scanner_detects_an_injected_device_read():
    fmt = "2d"
    core = ROOT / "src/LBM" / FORMATS[fmt]["package"] / "_core.py"
    fields = field_names(core)
    assert "t" in fields
    evo = ROOT / FORMATS[fmt]["evolution"]
    methods, clean = scan_evolution(evo, fields)
    assert "_step_ab" in methods and clean == []

    # Mutate a *copy* of the AST: insert `x = self.t[None]` into _step_ab.
    tree = ast.parse(evo.read_text(encoding="utf-8"))
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "_step_ab":
                inj = ast.parse("x = self.t[None]").body[0]
                fn.body.insert(0, inj)
                break
    tmp = ROOT / "_tmp" / "_step_read_mutation_probe.py"
    try:
        tmp.write_text(ast.unparse(tree), encoding="utf-8")
        _, reads = scan_evolution(tmp, fields)
        assert any(r["method"] == "_step_ab" and r["field"] == "t" for r in reads), reads
    finally:
        tmp.unlink(missing_ok=True)


def test_scanner_detects_aliased_read_in_helper_step():
    """ Blind-spot regression: 3D SLBM's step() reads `lbm.visco[None]` via an
    alias, not `self.<field>`. The old scanner missed it. Inject such a read into
    a step method and assert the alias-aware scanner reports it with its object.
    """
    core = ROOT / "src/LBM" / FORMATS["3d"]["package"] / "_core.py"
    fields = field_names(core)
    assert "visco" in fields
    tree = ast.parse("class S:\n    def step(self):\n        lbm = self.LBM\n        x = lbm.visco[None]\n")
    methods, reads = _scan_tree(tree, fields, "_slbm.py")
    assert methods == ["step"], methods
    assert len(reads) == 1, reads
    assert reads[0]["field"] == "visco" and reads[0]["object"] == "lbm", reads

    # Clean source: no device reads in any format (the mirror removed the real one).
    r = census()
    assert r["verdict"] == "OK" and all(
        not r["formats"][f]["device_reads"] for f in FORMATS
    ), r
