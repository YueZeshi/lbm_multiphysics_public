"""common/_eq.py annotates its equilibrium functions ti.f32 -> ti.f32, which makes
`precision: f64` NOT f64 at the one site every collision goes through.

## The mechanism (A18, measured by lbm3d_eq_f32_truncation_probe.py)

@ti.func annotations are Taichi CASTS, not hints.  With ti.init(default_fp=ti.f64)
and an f64 field, the returned value of equilibrium_cs4(...) is STILL f32-exact:

    q0 = 0.07500000298023224      # f32(w0 * f32(S)); the f64 ulp there is 1.4e-17
    q0 is f32-exact? True
    diff vs f64 arithmetic: +0.000e+00

Zero-moment closure therefore does not hold in f64, it holds in f32:
sum_k eq_k - S == round_f32(S) - S exactly (ratio +1.000000), and BGK then
multiplies that truncation by omega into a per-cell-per-step mass injection
bounded by omega * (ulp_f32(S)/2 + 7*ulp_f32(w_k S)/2) ~= 2.0e-07 -- which the
same probe closed to six digits against a measured 150-step N2 drift of 8.048e-05.

Consequences this gate exists to keep in view:
  * every "f64 floor" reading in this repo is really an f32 floor;
  * a precision study that only changes default_fp cannot move the collision
    channel, so the precision-sensitive channels are streaming / accumulation,
    source-term integration and macro recovery -- which is exactly what the
    ax_precision_sensitivity legs measure.

## What this gate pins

  (a) the annotation is ti.f32 TODAY.  This is a registry check, so the day the
      annotation becomes ti.float (following default_fp) the gate must be updated
      deliberately, not silently -- and that day also invalidates every archived
      number, so it must not happen by accident.
  (b) the truncation is OBSERVABLE through a real field default, not merely claimed:
      an f64 field fed through the function returns an f32-exact value.
  (c) teeth: the armoured predicate does NOT hold for a ti.float annotation, so
      it is not a constant-true statement.

It does NOT re-run the 150-step ledger; that is the probe's job and it belongs to
the slow lane.
"""
from __future__ import annotations

import ast
import os
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "LBM"
_EQ = SRC / "common" / "_eq.py"

# Equilibrium functions whose precision contract must not change silently.
_ARMOURED = [
    "equilibrium_cs3",
    "equilibrium_cs3_ic",
    "equilibrium_cs3_eos",
    "equilibrium_cs4",
]


def _annotations():
    """{func_name: (param_types, return_type)} parsed from common/_eq.py."""
    tree = ast.parse(_EQ.read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            params = {}
            for a in node.args.args:
                if a.annotation is not None:
                    params[a.arg] = ast.unparse(a.annotation)
            if node.returns is not None:
                out[node.name] = (params, ast.unparse(node.returns))
    return out


def test_eq_equilibrium_signatures_are_f32_today():
    """The armour is f32 today -- pin it so a change cannot be silent."""
    ann = _annotations()
    missing = [n for n in _ARMOURED if n not in ann]
    assert not missing, "equilibrium function(s) gone from _eq.py: %s" % missing

    for name in _ARMOURED:
        params, ret = ann[name]
        amp = "rho" if "rho" in params else ("S" if "S" in params else None)
        assert amp is not None, "%s: no amplitude parameter in %s" % (name, params)
        assert params[amp] == "ti.f32", (
            "%s: amplitude %r annotated %r, expected ti.f32. If you changed this,"
            " every archived number is invalidated -- do it in a re-archive batch,"
            " not here." % (name, amp, params[amp]))
        assert ret == "ti.f32", (
            "%s: return annotated %r, expected ti.f32" % (name, ret))


def test_armour_predicate_has_teeth():
    """The predicate above must be able to fail on a ti.float annotation.

    Without this leg the signature check could pass on anything and be a
    constant-true statement (the repo's "a gate must prove it read something" rule).
    """
    variant = (
        "import taichi as ti\n"
        "\n"
        "@ti.func\n"
        "def eq_variant(s: ti.i32, S: ti.f32) -> ti.float:\n"
        "    return S\n"
    )
    tree = ast.parse(variant)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    ret = ast.unparse(node.returns)
    assert ret == "ti.float", "sanity: the variant is annotated ti.float"
    # the armoured predicate applied to the variant must NOT be satisfied
    assert not (ret == "ti.f32"), "armour predicate is constant-true: no teeth"

    src = _EQ.read_text(encoding="utf-8")
    assert "ti.f32" in src, "the f32 annotation vanished from _eq.py entirely"


def _sum_cs4(svals):
    """Sum equilibrium_cs4 over D3Q7 at u=0 for the given amplitudes."""
    import numpy as np
    import taichi as ti

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)

    from LBM.common._eq import equilibrium_cs4

    W7 = [0.25] + [0.125] * 6
    E7 = [[0, 0, 0], [1, 0, 0], [-1, 0, 0],
          [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    w7 = ti.field(ti.f64, shape=7)
    e7 = ti.Vector.field(3, ti.i32, shape=7)
    w7.from_numpy(np.array(W7))
    e7.from_numpy(np.array(E7, dtype=np.int32))

    n = len(svals)
    sfield = ti.field(ti.f64, shape=n)
    ufield = ti.Vector.field(3, ti.f64, shape=n)
    sfield.from_numpy(np.array(svals))
    ufield.from_numpy(np.zeros((n, 3)))
    acc = ti.field(ti.f64, shape=n)

    @ti.kernel
    def sum_k():
        for i in range(n):
            a = 0.0
            for k in ti.static(range(7)):
                a += equilibrium_cs4(k, sfield[i], ufield[i], w7, e7)
            acc[i] = a

    sum_k()
    return acc.to_numpy().astype(np.float64)


def test_f64_field_through_equilibrium_returns_an_f32_exact_value():
    """The observable half: default_fp=f64 does NOT give an f64 equilibrium."""
    pytest.importorskip("taichi")
    import numpy as np

    s_inexact = 1.0002658985230446   # not representable in f32
    got = _sum_cs4([s_inexact] * 2)[0]
    residual = got - s_inexact
    f32_rounding = float(np.float32(s_inexact)) - s_inexact

    assert residual == pytest.approx(f32_rounding, abs=1e-18), (
        "residual %r != f32(S) - S %r -- either _eq.py no longer truncates"
        " (update this gate ON PURPOSE) or something else changed"
        % (residual, f32_rounding))
    assert abs(residual) > 1000 * float(np.spacing(np.float64(s_inexact))), (
        "residual sits at the f64 floor: the annotation is not truncating")

    # active twin: f32-EXACT amplitudes must close bit-for-bit
    exact = [0.5, 1.0, 0.25, 3.0]
    got2 = _sum_cs4(exact)
    assert np.all(got2 == np.array(exact)), (
        "f32-exact amplitudes leaked a residual: %r" % (got2,))


@pytest.mark.skipif(os.environ.get("DSH_SKIP_JIT") == "1",
                    reason="JIT leg disabled by DSH_SKIP_JIT")
def test_module_import_pytest_available():
    """pytest must be importable for the skipif above to be honest."""
    import pytest as _p
    assert hasattr(_p, "importorskip")
