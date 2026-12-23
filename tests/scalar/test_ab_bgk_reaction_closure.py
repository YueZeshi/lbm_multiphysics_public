"""Pure-gas AB BGK closure with an explicitly pending reaction source.

This regression does not require a freshly computed source to be consumed in
that same step. Fresh initialization has zero pending source; each collision
consumes the previous source and the macro pass prepares the next one.

The solid-to-gas regression additionally requires FIX, gas distributions and
flow density to consume the same pending source. Newly computed sources stay
pending until the next active chemistry step; they are not added twice to the
physical mass ledger. These tests target only 2D AB BGK, not MRT.
"""

import json
from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]


def _reaction_case():
    cfg = build_case(
        dim=2, nx=6, ny=4, dx=1e-3, dt=1e-4,
        name="ab_bgk_reaction_closure", chemistry=True, temperature=False,
        viscosity=1e-3,
        bc=dict.fromkeys(("left", "right", "down", "up"), "periodic"),
    )
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"]["value"] = 5e-4
    chemical["species"] = {name: deepcopy(template) for name in ("N2", "A", "B")}
    chemical["reactions"] = [{
        "name": "closed gas conversion",
        "equation": "A <=> B",
        "rate-constant": {"A": 1000.0, "b": 0.0, "Ea": 0.0},
        "deltaH": 0.0,
        "unit": "mass-based",
        "kinetics": "mass-based",
    }]
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    return cfg


def _snapshot(lb, active, step):
    rho = lb.rho.to_numpy().astype(np.float64)[..., 0]
    state = {
        "step": step,
        "time": float(lb.t[None]),
        "rho": rho,
        "drho": lb.drho.to_numpy().astype(np.float64)[..., 0],
        "inert": rho * lb.inertSpecie.S.to_numpy()[..., 0],
        "species": {},
    }
    for sp in active:
        state["species"][sp.name] = {
            "sumg": sum(f.to_numpy().astype(np.float64) for f in sp.g_comp),
            "rho_S": rho * sp.S.to_numpy()[..., 0],
            "dS": sp.dS.to_numpy().astype(np.float64)[..., 0],
        }
    return state


def _summary(state):
    result = {"step": state["step"], "time": state["time"]}
    for name in ("rho", "inert", "drho"):
        result[name + "_sum"] = float(np.sum(state[name]))
    result["drho_max_abs"] = float(np.max(np.abs(state["drho"])))
    result["species"] = {}
    for name, values in state["species"].items():
        result["species"][name] = {
            key + "_sum": float(np.sum(value)) for key, value in values.items()
        }
        result["species"][name]["closure_max_abs"] = float(
            np.max(np.abs(values["rho_S"] - values["sumg"]))
        )
    return result


def test_ab_bgk_closed_reaction_pending_source_closure(tmp_path, monkeypatch):
    """Record every step before asserting closure; no xfail hides a regression."""
    monkeypatch.chdir(tmp_path)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)
    cfg = _reaction_case()
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    assert lb.streaming_model == STREAMING_MODEL.AB
    assert lb.collision_model == COLLISION_MODEL.BGK
    assert not lb.temperature
    assert lb.chem_subcycle_interval[None] == 1
    assert all(not sp.fix for sp in lb.species)
    active = [sp for sp in lb.species if not sp.isInert]
    assert {sp.name for sp in active} == {"A", "B"}
    lb.rho.fill(1.3)
    lb.v.fill(0)
    lb.solid.fill(0)
    for sp in active:
        sp.S.fill({"A": 0.3, "B": 0.1}[sp.name])
    lb.inertSpecie.S.fill(0.6)
    lb.init_kernel()
    states = [_snapshot(lb, active, 0)]
    for step in range(1, 5):
        lb.step()
        states.append(_snapshot(lb, active, step))

    ledger = json.dumps([_summary(state) for state in states], indent=2)
    (tmp_path / "reaction_closure_ledger.json").write_text(ledger, encoding="utf-8")
    print("REACTION_CLOSURE_LEDGER\n" + ledger)

    initial = states[0]
    for values in initial["species"].values():
        np.testing.assert_allclose(values["dS"], 0, atol=0)
        np.testing.assert_allclose(values["rho_S"], values["sumg"], rtol=2e-6, atol=2e-7)
    assert np.max(np.abs(states[1]["species"]["A"]["dS"])) > 1e-3

    # Establish closed total gas source and a clean, positive uniform fixture
    # independently of the individual concentration time-layer assertion.
    for state in states:
        source_sum = sum(values["dS"] for values in state["species"].values())
        np.testing.assert_allclose(source_sum, 0, atol=2e-7)
        np.testing.assert_allclose(state["drho"], 0, atol=2e-7)
        np.testing.assert_allclose(state["rho"], initial["rho"], rtol=3e-6, atol=2e-7)
        np.testing.assert_allclose(state["inert"], initial["inert"], rtol=4e-6, atol=5e-7)
        for values in state["species"].values():
            for key in ("sumg", "rho_S"):
                assert np.all(np.isfinite(values[key]))
                assert np.min(values[key]) > 0.05
                np.testing.assert_allclose(values[key], values[key][0, 0], atol=2e-7)

    # Pending source is consumed once by the NEXT collision, including the
    # zero-source startup. Do not assert immediate consumption of new dS.
    for previous, current in zip(states, states[1:]):
        for name in ("A", "B"):
            old = previous["species"][name]
            new = current["species"][name]
            np.testing.assert_allclose(
                new["sumg"], old["sumg"] + old["dS"], rtol=3e-6, atol=2e-7,
                err_msg=f"step {current['step']} {name}: pending source balance",
            )

    # This fails on the unpatched macro-only (new-old)/rho correction.
    # Keep it as a normal assertion so the narrow production fix turns it green.
    for state in states[1:]:
        for name, values in state["species"].items():
            np.testing.assert_allclose(
                values["rho_S"], values["sumg"], rtol=3e-6, atol=2e-7,
                err_msg=f"step {state['step']} {name}: rho*S must match stored sumg",
            )


@pytest.mark.parametrize("chemistry", [False, True])
def test_ab_bgk_density_source_chemistry_gate(tmp_path, monkeypatch, chemistry):
    """Non-chemistry injection stays live; delayed chemistry keeps pending mass."""
    monkeypatch.chdir(tmp_path)
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)
    cfg = build_case(
        dim=2, nx=6, ny=4, dx=1e-3, dt=1e-4,
        chemistry=chemistry, temperature=False, viscosity=1e-3,
        bc=dict.fromkeys(("left", "right", "down", "up"), "periodic"),
    )
    if chemistry:
        cfg["chemicalProperties"]["reactions"] = []
        for face in cfg["boundaryCondition"].values():
            face["chemical"] = {"type": "periodic"}
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    assert lb.streaming_model == STREAMING_MODEL.AB
    assert lb.collision_model == COLLISION_MODEL.BGK
    lb.rho.fill(1.3)
    lb.v.fill(0)
    lb.solid.fill(0)
    if chemistry:
        for sp in lb.species:
            sp.S.fill(1.0 if sp.isInert else 0.0)
        lb.chemistry_field_delay[None] = 1.0
    lb.init_kernel()
    lb.drho.fill(0.02)
    # Stale active state must be overwritten before the first flow collision.
    if chemistry:
        lb._chem_active[None] = 1
    lb.step()
    if chemistry:
        assert lb._chem_active[None] == 0
        np.testing.assert_allclose(lb.rho.to_numpy(), 1.3, atol=3e-7)
        np.testing.assert_allclose(lb.drho.to_numpy(), 0.02, rtol=1e-7)
        lb.chemistry_field_delay[None] = 0.0
        lb.step()
    np.testing.assert_allclose(lb.rho.to_numpy(), 1.32, atol=4e-7)
    np.testing.assert_allclose(lb.drho.to_numpy(), 0.0, atol=0)
    lb.step()
    np.testing.assert_allclose(lb.rho.to_numpy(), 1.32, atol=5e-7)
    np.testing.assert_allclose(lb.drho.to_numpy(), 0.0, atol=0)


@pytest.mark.parametrize("interval", [1, 2])
def test_ab_bgk_solid_to_gas_pending_mass_ledger(tmp_path, monkeypatch, interval):
    """All phases consume old sources; startup only prepares the first source.

    Uniform mixed cells (solid fraction 0.2) exercise _split_macro_species,
    including rhos rebuilding, without a pure-solid streaming interface.
    Intervals one and two expose flow consumption on inactive chemistry steps.
    """
    monkeypatch.chdir(tmp_path)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)
    cfg = _reaction_case()
    fixed_template = build_case(dim=2, nx=6, ny=4, chemistry=True)[
        "chemicalProperties"
    ]["species"]["wood"]
    chemical = cfg["chemicalProperties"]
    chemical["species"].pop("A")
    chemical["species"]["wood"] = deepcopy(fixed_template)
    chemical["reactions"][0]["equation"] = "wood <=> B"
    chemical["reactions"][0]["name"] = "solid to gas conversion"
    cfg["module"]["porous_media"] = True
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    assert lb.streaming_model == STREAMING_MODEL.AB
    assert lb.collision_model == COLLISION_MODEL.BGK
    assert lb.poro and not lb.temperature
    lb.chem_subcycle_interval[None] = interval
    assert lb._chem_step_counter[None] == 0
    wood = next(sp for sp in lb.species if sp.name == "wood")
    gas = next(sp for sp in lb.species if sp.name == "B")
    assert wood.fix and not gas.fix and not gas.isInert
    lb.rho.fill(1.3)
    lb.v.fill(0)
    lb.solid.fill(0.2)
    wood.S.fill(0.4)
    gas.S.fill(0.1)
    lb.inertSpecie.S.fill(0.9)
    lb.init_kernel()

    def capture(step):
        state = _snapshot(lb, [gas], step)
        state["active"] = step > 0 and (step - 1) % interval == 0
        state["fixed"] = wood.S.to_numpy().astype(np.float64)[..., 0]
        state["fixed_dS"] = wood.dS.to_numpy().astype(np.float64)[..., 0]
        state["rhos"] = lb.rhos.to_numpy().astype(np.float64)[..., 0]
        state["solid"] = lb.solid.to_numpy().astype(np.float64)[..., 0]
        state["rho1"] = lb.rho1.to_numpy().astype(np.float64)[..., 0]
        return state

    states = [capture(0)]
    for step in range(1, 5):
        lb.step()
        states.append(capture(step))
    summaries = []
    for state in states:
        row = _summary(state)
        row["interval"] = interval
        row["active"] = state["active"]
        for key in ("fixed", "fixed_dS", "rhos", "solid", "rho1"):
            row[key + "_sum"] = float(np.sum(state[key]))
        row["fixed_plus_active_gas"] = float(np.sum(
            state["fixed"] + state["species"]["B"]["sumg"]
        ))
        row["fixed_plus_all_gas"] = float(np.sum(state["fixed"] + state["rho"]))
        row["pending_all_phase_source"] = float(np.sum(
            state["fixed_dS"] + state["species"]["B"]["dS"]
        ))
        summaries.append(row)
    ledger = json.dumps(summaries, indent=2)
    (tmp_path / "solid_to_gas_pending_ledger.json").write_text(ledger, encoding="utf-8")
    print("SOLID_TO_GAS_PENDING_LEDGER\n" + ledger)

    initial = states[0]
    np.testing.assert_allclose(initial["fixed_dS"], 0, atol=0)
    np.testing.assert_allclose(initial["species"]["B"]["dS"], 0, atol=0)
    np.testing.assert_allclose(initial["drho"], 0, atol=0)
    # First step must not consume the source that it has just computed.
    np.testing.assert_allclose(states[1]["fixed"], initial["fixed"], atol=2e-7)
    np.testing.assert_allclose(
        states[1]["species"]["B"]["sumg"], initial["species"]["B"]["sumg"], atol=2e-7
    )
    assert np.max(states[1]["species"]["B"]["dS"]) > 1e-3
    consumed_fraction = -np.expm1(-1000.0 * lb.dt * interval)
    for state in states:
        values = state["species"]["B"]
        np.testing.assert_allclose(values["rho_S"], values["sumg"], rtol=3e-6, atol=3e-7)
        np.testing.assert_allclose(state["fixed_dS"] + values["dS"], 0, atol=2e-7)
        np.testing.assert_allclose(state["drho"], values["dS"], atol=2e-7)
        np.testing.assert_allclose(state["rhos"], state["fixed"], atol=2e-7)
        np.testing.assert_allclose(state["solid"] * state["rho1"], state["rhos"], atol=3e-7)
        np.testing.assert_allclose(
            state["fixed"] + values["sumg"],
            initial["fixed"] + initial["species"]["B"]["sumg"],
            rtol=4e-6, atol=5e-7,
        )
        np.testing.assert_allclose(
            state["fixed"] + state["rho"], initial["fixed"] + initial["rho"],
            rtol=4e-6, atol=5e-7,
        )
        np.testing.assert_allclose(state["inert"], initial["inert"], rtol=4e-6, atol=5e-7)
        assert np.min(state["fixed"]) > 0
        if state["step"]:
            # New kinetics must use the already-updated FIX concentration.
            np.testing.assert_allclose(
                state["fixed_dS"], -state["fixed"] * consumed_fraction,
                rtol=4e-6, atol=2e-7,
            )
    for old, new in zip(states, states[1:]):
        active = int(new["active"])
        np.testing.assert_allclose(
            new["fixed"], old["fixed"] + active * old["fixed_dS"], atol=3e-7
        )
        np.testing.assert_allclose(
            new["species"]["B"]["sumg"],
            old["species"]["B"]["sumg"] + active * old["species"]["B"]["dS"], atol=3e-7,
        )
        np.testing.assert_allclose(
            new["rho"], old["rho"] + active * old["drho"], rtol=3e-6, atol=3e-7
        )
        if not active:
            np.testing.assert_allclose(new["drho"], old["drho"], atol=0)
            np.testing.assert_allclose(new["fixed_dS"], old["fixed_dS"], atol=0)
            np.testing.assert_allclose(
                new["species"]["B"]["dS"], old["species"]["B"]["dS"], atol=0
            )
