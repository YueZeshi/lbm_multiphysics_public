# -*- coding: utf-8 -*-
"""Role: Guard that the radiation book honours the emissivity UDF source (audit 5.277).

Callers: ``make test-fast`` (tests/misc), R62 gate.

Why: the axisymmetric chain applies ``emissivityUdf`` AT SOURCE TIME
(``LBM_ax/_step_sources.py::_emissivity_local``) and leaves ``TS.emissivity`` at its seed value, while
the 3D chain refreshes the FIELD every step. A book tool that reads the field alone therefore reads
eps = 1.0 on an ax frame whose case runs eps(T) and reports a phantom 7.4 % P_rad gap -- exactly the
defect that put audit 5.274.3 / OI-66 on the wrong trail for a round.

Teeth: the same synthetic frame is read twice, once with the field and once with ``eps_udf``; the two
P_rad values must differ by the UDF ratio (0.5 here), so a broken branch cannot pass by agreeing with
itself. The warning leg asserts the uniform-1.0 detector actually fires and names audit 5.277.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_book():
    path = ROOT / "scripts" / "experiments" / "solid_power_parts.py"
    spec = importlib.util.spec_from_file_location("_solid_power_parts_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frame(tmp_path: Path, eps_value: float = 1.0, uniform: bool = True) -> Path:
    book = _load_book()
    shape = (2, 2, 2)
    eps = np.full(shape, eps_value, dtype=np.float64)
    if not uniform:
        eps[0, 0, 0] = 0.25
    t_hot = 700.0
    p = tmp_path / "step_0000001.npz"
    np.savez(
        p,
        t=np.float64(1.0),
        solid=np.ones(shape),
        TS_S=np.full(shape, (t_hot - book.V_REF) / book.V_SCALE),
        TF_S=np.full(shape, (400.0 - book.V_REF) / book.V_SCALE),
        TS_radiation_surface=np.full(shape, 1.0e-3),
        TS_emissivity=eps,
        TS_exchangeCoef=np.zeros(shape),
        TS_exchangeSurface=np.zeros(shape),
        rhos=np.full(shape, 0.1),
    )
    return p


def test_eps_udf_overrides_the_field(tmp_path):
    book = _load_book()
    frame = _frame(tmp_path)
    from_field = book.parts(str(frame), "3d", 1.0e-3, None, tamb=879.0)
    from_udf = book.parts(str(frame), "3d", 1.0e-3, None, tamb=879.0, eps_udf="0.5")
    assert from_field["eps_src"] == "field"
    assert from_udf["eps_src"].startswith("udf:")
    assert from_field["eps_mean"] == pytest.approx(1.0)
    assert from_udf["eps_mean"] == pytest.approx(0.5)
    ratio = from_udf["P_rad"] / from_field["P_rad"]
    assert ratio == pytest.approx(0.5, rel=1e-12), ratio
    # the dose itself must NOT move: only the absorptivity did
    assert from_udf["sum_radV"] == pytest.approx(from_field["sum_radV"], rel=1e-15)


def test_uniform_field_warns_and_names_the_audit(tmp_path, capsys):
    book = _load_book()
    book.parts(str(_frame(tmp_path)), "3d", 1.0e-3, None, tamb=879.0)
    err = capsys.readouterr().err
    assert "TS_emissivity is uniform 1.0" in err
    assert "audit 5.277" in err


def test_non_uniform_field_is_silent(tmp_path, capsys):
    book = _load_book()
    book.parts(str(_frame(tmp_path, uniform=False)), "3d", 1.0e-3, None, tamb=879.0)
    assert "TS_emissivity is uniform" not in capsys.readouterr().err
