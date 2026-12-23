"""AX axisymmetric case roundtrip — the frontend seam for ``basic.axisym``.

The Setup form sends ``axisym``; the bridge routes it through the solver's own
``build_case`` (which validates the combination and stamps ``basic.axisym``)
and reads it back in ``config_to_kwargs``. ``basic.flowFormat`` is a removed
key (2026-11): the bridge must never write it, never echo it, and must reject a
stale ``flow_format`` payload loudly instead of silently dropping it (R16).

``build_case`` is a pure-Python config factory (no Taichi JIT); the solver
package must be importable, which it is inside the project venv.
"""
from __future__ import annotations

import pytest
from server.services import bridge

KW = dict(
    dim=2,
    nx=40,
    ny=20,
    nz=1,
    dx=1e-3,
    dt=1e-5,
    steps=100,
    name="ax_roundtrip",
)


def test_axisym_config_carries_basic_flags():
    cfg = bridge.build_config(**KW, axisym=True)
    assert cfg["basic"]["axisym"] is True
    # removed key: never written back
    assert "flowFormat" not in cfg["basic"], cfg["basic"]


def test_axisym_kwargs_roundtrip_idempotent():
    kw1 = bridge.config_to_kwargs(bridge.build_config(**KW, axisym=True))
    assert kw1["axisym"] is True
    assert "flow_format" not in kw1
    # form echo stability: kwargs -> YAML -> kwargs must be a fixed point
    kw2 = bridge.config_to_kwargs(bridge.build_config(**kw1))
    for key in ("axisym", "dim", "nx", "ny", "nz", "dx", "dt", "steps"):
        assert kw2[key] == kw1[key], key


@pytest.mark.parametrize("axisym", [True, False])
def test_stale_flow_format_payload_is_rejected_loudly(axisym):
    """已删除键：旧载荷带非空 flow_format ⇒ BuildError 点名删除，不静默忽略。"""
    with pytest.raises(bridge.BuildError) as exc:
        bridge.build_config(**KW, axisym=axisym, flow_format="strict")
    text = str(exc.value)
    assert "flow_format" in text and "flowFormat" in text, text
    assert "已删除" in text and "strict" in text, text


def test_validate_accepts_axisym_case():
    cfg = bridge.build_config(**KW, axisym=True)
    errors, warnings, _normalised = bridge.validate_config(cfg)
    assert errors == []
    assert isinstance(warnings, list)


@pytest.fixture(scope="module", autouse=True)
def _require_solver():
    if not bridge.solver_available():
        pytest.skip("solver package not importable — bridge falls back, nothing to pin")
