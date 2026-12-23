"""ax must REJECT species property models it cannot consume, not swallow them..  ``SharedIOMixin`` implements the species property setters as

    specie = self.species[self.specieName.index(name)]
    specie.<attr> = value          # <-- assignment

On LBM_ax ``self.species`` is a list of one-shot ``_AxSpecieProxy`` objects,
so the assignment lands on a **discarded** proxy: the call returns cleanly
and nothing reaches the kernel.  Measured on the pre-fix tree:

    set_specie_diff_Schmidt("tar", 0.7)   -> returned silently, sp__D == [0.0]
    set_specie_capacity("tar", 1000, ...) -> returned silently
    set_specie_NASA7("tar", ...)          -> returned silently

``sp__D == 0`` is not a neutral state: the species then relaxes at
``tau = 3*D*dt/dx^2 + 0.5 = 0.5``, i.e. ``omega = 2``, while the config file
says ``Sc = 0.7``.  This is the same silent-degradation family the repo
already records for the lost ``"cond"`` property bridge and the lost
``conductivity_model`` switch on ax — and the same defect LBM2D closed in
``tests/scalar/test_lbm2d_scalar_model_resolution.py``. (R86 翻极性，不删腿): ``set_specie_diff_Schmidt`` is now IMPLEMENTED
on ax (``D = nu(Tref)/Sc`` resolved from the per-species viscosity record, see
``tests/axisym/test_ax_specie_viscosity_mixture.py`` L3).  Its rejection leg is
therefore replaced by a positive leg below; the four thermodynamic /
conductivity setters stay rejected because ax has no consumer for them.
The old failure mode is still pinned: the positive leg asserts ``sp__D``
actually moves off its zero initial value.

Legs:
  L1  each still-unsupported model raises ``NotImplementedError`` (not a silent
      return, not an ``AttributeError`` accident) and the message names the
      species and a usable alternative;
  L1c Schmidt is implemented and moves ``sp__D`` — and stays LOUD when the
      species has no viscosity record to divide by Sc;
  L2  the same config keys ARE accepted by LBM2D — so any remaining rejection
      is a documented format limitation, not a repo-wide hole;
  L3  zero blast radius on shipped configs: no ax config uses a species
      ``thermodynamic`` block (Schmidt is no longer refused, so it is no longer
      scanned here).
"""
from __future__ import annotations

import re

import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import STREAMING_MODEL


def _ax_solver() -> LBM2DAxialSolver:
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = LBM2DAxialSolver(6.0, 6.0, 6, 1.0, 1.0, "ax_prop_reject", isChemical=True)
    s.set_specie("tar", False, 100.0)
    return s


_UNSUPPORTED = [
    pytest.param(
        "set_specie_capacity", ("tar", 1000.0, "mole-based"),
        "thermodynamic", id="capacity"
    ),
    pytest.param(
        "set_specie_NASA7", ("tar", [300.0, 1300.0], [[0.0] * 7, [0.0] * 7]),
        "thermodynamic", id="nasa7"
    ),
    pytest.param(
        "set_specie_capacity_poly",
        ("tar", [1.0, 0.0, 0.0, 0.0, 0.0], "mole-based"),
        "thermodynamic", id="capacity_poly",
    ),
    pytest.param(
        "set_specie_conductivity", ("tar", 0.05), "conductivity", id="conductivity"
    ),
]


@pytest.mark.parametrize("method,args,config_key", _UNSUPPORTED)
def test_L1_unsupported_species_model_is_rejected_loudly(method, args, config_key):
    """Loud = NotImplementedError naming the species AND an alternative.

    An ``AttributeError`` ("no attribute set_specie_NASA7") is also loud but
    is an accident of method placement, not a decision — the message must
    therefore carry the format name and point somewhere usable.
    """
    s = _ax_solver()
    with pytest.raises(NotImplementedError) as exc:
        getattr(s, method)(*args)
    msg = str(exc.value)
    assert "LBM_ax" in msg, f"{method}: message does not name the format: {msg}"
    assert "tar" in msg, f"{method}: message does not name the species: {msg}"
    assert config_key in msg, (
        f"{method}: message does not name the config key ({config_key}): {msg}"
    )
    # "Points somewhere usable" — the allowed vocabulary is deliberately the
    # set of alternatives the messages actually offer (an explicit
    # diffusivity, the phase-capacity / phase-conductivity keys that DO work
    # on ax, or the other formats).  A message that only says "not
    # supported" fails this.
    assert any(
        alt in msg
        for alt in (
            "constant",
            "thermalPropertiesFluid",
            "thermalPropertiesSolid",
            "LBM2D",
            "LBM3D",
        )
    ), f"{method}: message offers no alternative: {msg}"


def test_L1b_rejection_happens_before_anything_is_silently_written():
    """A refused setter must not mutate the state it claims to own."""
    s = _ax_solver()
    before = list(s.sp__D)
    with pytest.raises(NotImplementedError):
        s.set_specie_capacity("tar", 1000.0, "mole-based")
    assert list(s.sp__D) == before, (
        f"sp__D changed across a refused call: {before} -> {s.sp__D}"
    )


def test_L1c_schmidt_is_now_implemented_and_moves_the_diffusivity():
    """R86 polarity flip: the silent-return bug stays pinned, but as
    "the value actually lands", not as "the call raises"."""
    import math

    s = LBM2DAxialSolver(6.0, 6.0, 6, 1.0, 1.0, "ax_schmidt_ok", isChemical=True)
    s.set_gas_state(101325.0, 296.8)
    s.set_specie("tar", False, 100.0)
    s.set_specie_viscosity_sutherland("tar", [1.67212e-06, 170.672],
                                      Tref=736.0, dynamic=True)
    assert s.sp__D == [0.0], "sanity: the diffusivity starts unresolved"
    s.set_specie_diff_Schmidt("tar", 0.7, Tref=736.0)
    got = s.sp__D[0]
    assert got > 0.0 and math.isfinite(got), (
        f"Schmidt left sp__D at {got!r} — the silent-return defect is back"
    )
    assert got == pytest.approx(296.8 * 736.0 * 1.67212e-06 * 736.0 ** 1.5
                                / (736.0 + 170.672) / 101325.0 / 0.7, rel=1e-6)


def test_L1d_schmidt_stays_loud_without_a_viscosity_record():
    s = _ax_solver()
    # No viscosity declared: D resolves from a missing record — raise, not D=0.
    with pytest.raises(ValueError) as exc:
        s.set_specie_diff_Schmidt("tar", 0.7, Tref=736.0)
    assert "tar" in str(exc.value)


def test_L2_the_same_keys_are_implemented_in_2d():
    """Parity statement: 2D implements these, so ax's refusal is a
    documented limitation rather than a repo-wide hole."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = LBM2DSolver(
        X=0.06, Y=0.06, Z=1e-4, dx=0.01, dt=0.001,
        name="species_props_2d", isChemical=True, isThermal=False,
        streaming_model=STREAMING_MODEL.AB,
    )
    s.set_specie("sp", False, 100.0)
    # No raise: 2D resolves D = nu/Sc from the species viscosity, and has
    # capacity / conductivity / polynomial consumers for species.
    s.set_specie_viscosity("sp", 1e-5 * 0.7)
    s.set_specie_diff_Schmidt("sp", 0.7)
    s.set_specie_capacity("sp", 1000.0, "mole-based")
    s.set_specie_capacity_poly("sp", [1.0, 0.0, 0.0, 0.0, 0.0], "mole-based")
    s.set_specie_conductivity("sp", 0.1)


def test_L3_no_shipped_ax_config_uses_these_model_types():
    """Zero blast radius: the refusals cannot break a shipped config.

    The corpus is ``config_corpus.shipped_configs()`` (git-tracked, recursive) and
    the format classifier is the **parsed** ``basic.dimension == 2`` without
    ``basic.axisym: true``.  Both halves used to be wrong: a non-recursive working
    tree glob both missed ``configs/studies/**`` and counted the gitignored scratch
    file ``configs/my_case.yaml`` as shipped, while the text regex
    ``^\\s*axisym:\\s*true`` does not match this repo's deliberately preserved
    column-aligned ``axisym    : true`` -- 11 ax configs were being bucketed as 2D
    (measured: 22 tracked files where the text and parsed classifiers disagree).
    Offender detection stays text-based on purpose: it is the conservative side.
    """
    from config_corpus import dimension, is_axial, load, shipped_configs

    offenders = []
    for path in shipped_configs():
        cfg = load(path)
        if not isinstance(cfg, dict) or is_axial(cfg) or dimension(cfg) != 2:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # NB: ``type: Schmidt`` is no longer scanned — ax implements it since
        # (see test_L1c).  The thermodynamic block is the remaining
        # ax refusal, so it is the one whose blast radius must stay zero.
        if re.search(r"(?m)^\s*thermodynamic:", text):
            offenders.append((path.name, "species thermodynamic block"))
        # NB: deliberately NOT scanning for a species `conductivity:` key —
        # that spelling also occurs under thermalPropertiesFluid/Solid, which
        # DO work on ax, so a flat regex would flag supported configs.
    assert not offenders, (
        f"LBM2D configs use models ax now refuses: {offenders} — re-baseline "
        "them before landing the rejection"
    )
