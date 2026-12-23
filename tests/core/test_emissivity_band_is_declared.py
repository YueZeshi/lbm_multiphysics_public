"""Gate: the evolution kernel must evaluate eps(T) on the DECLARED affine band.

Role:
    Audit F11.  The device-side refresh used to bake ``TS.Trange`` (which the capacity
    setters own and which is ``[0, 0]`` until a capacity model is set) into
    ``_emis_tr_lo``/``_emis_tr_scale`` at ``set_emissivity_udf`` time, while the numpy
    twin read ``TS.v_ref``/``TS.v_scale`` at every call.  The two backends therefore
    disagreed whenever ``normalize.Trange`` was applied after ``set_emissivity_udf``,
    and the kernel evaluated the UDF at the wrong temperature in silence.

    The fix passes the affine band as RUNTIME kernel scalars.  This gate pins:
      * the kernel signature takes exactly two extra scalars,
      * the kernel body reads them (no baked attribute),
      * the dispatcher passes the declared band (not ``Trange``),
      * the stale cache attributes are gone.

Callers:
    pytest (fast lane).  Source-level legs only (a behavioural leg needs a radiation
    solver + ``evo_refresh_backend: kernel``; that combination is exercised by the
    evolution gates, not here).
"""

import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.flow, pytest.mark.regression]

SRC = Path(__file__).resolve().parents[2] / "src" / "LBM" / "common" / "_evolution_udf.py"


@pytest.fixture(scope="module")
def text():
    assert SRC.is_file(), f"missing {SRC}"
    return SRC.read_text(encoding="utf-8")


def test_kernel_takes_the_affine_band_as_runtime_scalars(text):
    sig = re.search(
        r"def _refresh_evolution_fields_kernel\(self,\s*([^)]*)\)", text
    )
    assert sig, "kernel definition not found"
    assert [p.strip() for p in sig.group(1).split(",")] == [
        "tr_lo: ti.f32",
        "tr_scale: ti.f32",
    ], sig.group(1)


def test_kernel_body_uses_the_arguments(text):
    body = text.split("def _refresh_evolution_fields_kernel", 1)[1]
    assert "T = tr_lo + self.TS.S[idx] * tr_scale" in body
    assert "_emis_tr_lo" not in body and "_emis_tr_scale" not in body


def test_dispatcher_passes_the_declared_band_not_Trange(text):
    call = re.search(
        r"self\._refresh_evolution_fields_kernel\(\s*(.*?)\)\s*\n\s*else:", text, re.S
    )
    assert call, "dispatch call not found"
    args = " ".join(
        line.split("#")[0] for line in call.group(1).splitlines()
    )
    args = " ".join(args.split())
    assert "\"v_ref\"" in args and "\"v_scale\"" in args, args
    assert "Trange" not in args, args


def test_the_stale_cache_attributes_are_gone(text):
    code = "\n".join(line.split("#")[0] for line in text.splitlines())
    assert "_emis_tr_lo" not in code, "the baked cache must not come back"
    assert "_emis_tr_scale" not in code, "the baked cache must not come back"
