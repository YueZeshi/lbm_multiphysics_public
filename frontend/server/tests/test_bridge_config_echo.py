"""Config round-trip echo regression — the console seam for the 2026-10-23 ax sync.

These tests pin the contract that ``build_config`` (solver factory) and
``config_to_kwargs`` (YAML -> kwargs reverse map) agree on the *same* key
names, so "open case -> save" never silently rewrites a user's config.

Every test here is a "teeth" test: reverting any one echo fix flips the
asserted value and the test goes red. The three original silent-corruption
bugs (all reproduced in the 2026-10-23 console audit) are each covered:

* collision was read from ``basic.collisionModel`` (never written) -> MRT became bgk
* streaming was read from ``flowProperties.streaming`` (never written) -> AA became ab
* viscosity was flattened to a scalar -> a ``{type:...}`` record was written back
  as a *nested* dict that passed both validators yet crashed ``set_viscosity`` at runtime

``build_case`` is a pure-Python config factory (no Taichi JIT); the solver
package must be importable, which it is inside the project venv.
"""
from __future__ import annotations

import pytest
from server.schemas import CaseCreateRequest
from server.services import bridge


@pytest.fixture(scope="module", autouse=True)
def _require_solver():
    if not bridge.solver_available():
        pytest.skip("solver package not importable — bridge falls back, nothing to pin")


# 2D plain baseline (non-axisym): exercises collision/streaming/viscosity/eos
# without triggering ax-only guards.
KW_PLAIN = dict(
    dim=2, nx=40, ny=20, nz=1, dx=1e-3, dt=1e-5, steps=100, name="echo_plain",
)
# 2D axisymmetric baseline: exercises the ax-only pressure ledger / eucken /
# radiation passes.
KW_AX = dict(
    dim=2, nx=40, ny=20, nz=1, dx=1e-3, dt=1e-5, steps=100,
    name="echo_ax", axisym=True,
)


# ── collision: must read ``basic.collision`` (the key build_case writes) ──
def test_collision_mrt_survives_roundtrip():
    cfg = bridge.build_config(**KW_PLAIN, collision="mrt")
    # guard: build_case really stamps basic.collision
    assert cfg["basic"]["collision"] == "mrt"
    kw = bridge.config_to_kwargs(cfg)
    # regression: reverting the echo to basic.collisionModel yields "bgk"
    assert kw["collision"] == "mrt"


# ── streaming: must read ``basic.streaming`` (the key build_case writes) ──
def test_streaming_aa_survives_roundtrip():
    cfg = bridge.build_config(**KW_PLAIN, streaming="aa")
    assert cfg["basic"]["streaming"] == "aa"
    kw = bridge.config_to_kwargs(cfg)
    # regression: reverting the echo to flowProperties.streaming yields "ab"
    assert kw["streaming"] == "aa"


# ── viscosity record: must pass through verbatim, never flatten to scalar ──
def test_sutherland_record_not_flattened():
    rec = {"type": "sutherland", "As": 1.5e-6, "Ts": 110.0}
    cfg = bridge.build_config(**KW_PLAIN, viscosity=rec)
    assert cfg["flowProperties"]["viscosity"]["type"] == "sutherland"
    kw = bridge.config_to_kwargs(cfg)
    # regression: flattening the record to a scalar would drop As/Ts and the
    # wrapper would later rewrite the YAML as {"type":"constant","value":1e-5}
    assert isinstance(kw["viscosity"], dict)
    assert kw["viscosity"]["type"] == "sutherland"
    assert kw["viscosity"]["As"] == 1.5e-6


def test_constant_viscosity_roundtrip_is_float_and_idempotent():
    cfg = bridge.build_config(**KW_PLAIN, viscosity=3e-5)
    assert cfg["flowProperties"]["viscosity"] == {"type": "constant", "value": 3e-5}
    kw = bridge.config_to_kwargs(cfg)
    # constant records ARE legitimately flattened to a float for the NumberInput
    assert kw["viscosity"] == 3e-5


# ── eos: must round-trip even though build_case stamps a default when None ──
def test_eos_roundtrip_explicit_and_default():
    cfg = bridge.build_config(**KW_PLAIN, eos="incompressible")
    assert cfg["flowProperties"]["eos"] == "incompressible"
    assert bridge.config_to_kwargs(cfg)["eos"] == "incompressible"

    # default (None) normalises to compressible on the solver side and must
    # echo back as compressible, not get dropped to None
    cfg_none = bridge.build_config(**KW_PLAIN)
    assert cfg_none["flowProperties"]["eos"] == "compressible"
    assert bridge.config_to_kwargs(cfg_none)["eos"] == "compressible"


# ── ax pressure ledger: basic.pressureEvolution + pressureSourceMomentum ──
def test_axisym_pressure_ledger_roundtrip():
    cfg = bridge.build_config(
        **KW_AX, pressure_evolution=True, pressure_source_momentum=True
    )
    assert cfg["basic"]["pressureEvolution"] is True
    assert cfg["basic"]["pressureSourceMomentum"] is True
    kw = bridge.config_to_kwargs(cfg)
    assert kw["pressure_evolution"] is True
    assert kw["pressure_source_momentum"] is True


# ── fluid_conductivity record (eucken is ax-only): pass through verbatim ──
def test_fluid_conductivity_record_roundtrip():
    rec = {"type": "eucken"}
    cfg = bridge.build_config(
        **KW_AX, temperature=True, fluid_conductivity=rec
    )
    assert cfg["thermalPropertiesFluid"]["conductivity"]["type"] == "eucken"
    kw = bridge.config_to_kwargs(cfg)
    assert isinstance(kw["fluid_conductivity"], dict)
    assert kw["fluid_conductivity"]["type"] == "eucken"


# ── radiation_properties record: must survive, not collapse to a bool ──
def test_radiation_properties_record_roundtrip():
    rec = {"type": "rosseland", "emissivity": 0.9}
    cfg = bridge.build_config(**KW_AX, radiation=True, radiation_properties=rec)
    assert isinstance(cfg.get("radiationProperties"), dict)
    assert cfg["radiationProperties"]["type"] == "rosseland"
    kw = bridge.config_to_kwargs(cfg)
    assert isinstance(kw["radiation_properties"], dict)
    assert kw["radiation_properties"]["type"] == "rosseland"


# ── summarise_config must expose axisym + eos (both were missing before) ──
def test_summarise_exposes_axisym_and_eos():
    cfg = bridge.build_config(**KW_AX, eos="incompressible")
    summary = bridge.summarise_config(cfg)
    assert summary["axisym"] is True
    assert summary["eos"] == "incompressible"


# ── full YAML loop: build -> dump -> load -> kwargs must be a fixed point ──
# This is the strongest regression: any single echo divergence makes the
# reopened kwargs differ from intent, so the user's config silently flips on
# the next save.
def test_full_yaml_roundtrip_idempotent_for_new_keys():
    intent = dict(
        KW_AX,
        collision="mrt",
        streaming="aa",
        viscosity={"type": "sutherland", "As": 1.5e-6, "Ts": 110.0},
        eos="incompressible",
        pressure_evolution=True,
        pressure_source_momentum=True,
        temperature=True,
        fluid_conductivity={"type": "eucken"},
    )
    cfg1 = bridge.build_config(**intent)
    text = bridge.dump_yaml(cfg1)
    cfg2 = bridge.load_yaml(text)           # = what /cases/{id} returns to the editor
    kw2 = bridge.config_to_kwargs(cfg2)     # = what the editor form is seeded from

    assert kw2["collision"] == "mrt"
    assert kw2["streaming"] == "aa"
    assert isinstance(kw2["viscosity"], dict) and kw2["viscosity"]["type"] == "sutherland"
    assert kw2["eos"] == "incompressible"
    assert kw2["pressure_evolution"] is True
    assert kw2["pressure_source_momentum"] is True
    assert isinstance(kw2["fluid_conductivity"], dict)
    assert kw2["fluid_conductivity"]["type"] == "eucken"

    # and a second build must not diverge on those keys
    cfg3 = bridge.build_config(**kw2)
    assert cfg3["basic"]["collision"] == "mrt"
    assert cfg3["basic"]["streaming"] == "aa"
    assert cfg3["flowProperties"]["viscosity"]["type"] == "sutherland"
    assert cfg3["flowProperties"]["eos"] == "incompressible"
    assert cfg3["basic"]["pressureEvolution"] is True
    assert cfg3["basic"]["pressureSourceMomentum"] is True


# ── pydantic: the 7 new fields must survive model_dump (not silently dropped) ──
def test_schema_retains_all_new_fields():
    req = CaseCreateRequest(
        name="schema_echo",
        dim=2,
        axisym=True,
        viscosity={"type": "sutherland", "As": 1.5e-6, "Ts": 110.0},
        eos="incompressible",
        pressure_evolution=True,
        pressure_source_momentum=True,
        fluid_capacity_volumetric=True,
        fluid_conductivity={"type": "eucken"},
        radiation_properties={"type": "rosseland", "emissivity": 0.9},
    )
    dumped = req.model_dump()
    assert dumped["eos"] == "incompressible"
    assert dumped["pressure_evolution"] is True
    assert dumped["pressure_source_momentum"] is True
    assert dumped["fluid_capacity_volumetric"] is True
    assert dumped["fluid_conductivity"] == {"type": "eucken"}
    assert dumped["radiation_properties"] == {"type": "rosseland", "emissivity": 0.9}


# ── pydantic: the poison record (a whole record landed as ``value``) is rejected ──
def test_schema_rejects_poison_viscosity_record():
    # A whole viscosity record nested inside `value` is exactly the corruption
    # that used to pass BOTH the console and solver validators, only to detonate
    # inside set_viscosity at runtime. The pydantic layer must refuse it (422).
    with pytest.raises(Exception):
        CaseCreateRequest(
            viscosity={"type": "constant", "value": {"type": "constant", "value": 3e-5}}
        )


def test_schema_rejects_unknown_eos_rename():
    # ideal_gas was renamed to compressible on 2026-10-20; the old name must
    # not slip through (it would build a YAML the loader rejects at run time).
    with pytest.raises(Exception):
        CaseCreateRequest(eos="ideal_gas")
