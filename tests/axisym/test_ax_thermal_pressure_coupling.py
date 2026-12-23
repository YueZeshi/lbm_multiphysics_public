"""``flowProperties.thermalPressure`` on LBM_ax: RETIRED , gates for the retirement.

User ruling: "TDW 取代 thermalPressure". The key is name-rejected on this format. The
successor named by that ruling, ``flowProperties.variableSoundSpeed`` (TDW: ``theta = T/TRef`` in the
D2Q9 weights so ``p = cs^2(theta) * rho``), was itself retired by user ruling on and
deleted from the solver; its retirement gate is ``tests/axisym/test_ax_variable_sound_speed.py``.
So on ax NEITHER key is available now: there is no temperature -> pressure -> flow carrier. The
refusal below stays, and its message no longer points at the retired carrier as if it were live.

THE KERNEL SIDE (the ``_thermal_T_ref`` field, ``_thermal_pressure_acc`` and its two ``a +=`` sites)
is still in the tree, and that is a MEASURED decision rather than an oversight -- see
``AxialLBMBase``'s comment at the field. Deleting it changes no arithmetic (a runtime ``T_ref > 0``
guard on a zero-initialised field adds an exact zero) yet the double-tree A/B on the 10-leg set moves
the thermal legs: ``TF_S`` by up to 2.1e-3 absolute (2.1e-5 relative, 30..275 f32 ulps) and the
velocity readout by 25..83 % of its own field maximum (5e-6 LU on the thermal-only leg, which sits on
the axis-row radial mode quantified below). Not bit-identical => not free; the deletion belongs in a
batch that is already re-archiving (AGENTS P7), where ``OMEGA_BGK_MAX`` and ``VELOCITY_LIMIT`` can go
through the same fused kernels in one cost.

2D/3D KEEP the key (TDW is an ax D2Q9 weight construction with no mirror there yet, and the ax-side
carrier was itself retired) -- that asymmetry is registered in
```` section 5, and those gates
live on in ``tests/flow/test_thermal_pressure_coupling.py``.

Why the route was wrong HERE, not merely superseded -- measured, and kept because these numbers are
the reason the retirement is physics rather than tidiness:

* The body force ``cs^2 grad(rho (1-theta))`` has NOTHING BALANCING IT. In lattice units it injects
  O(0.1) LU per step of velocity, so the flow reaches the compressible limit within tens of steps.
  Its physical magnitude is NOT absurd (a few m/s^2 on the production case -- the natural-convection
  order), which is exactly the point: thermal expansion in this problem is a VOLUME-SOURCE phenomenon
  (``div u = -(1/rho) Drho/Dt|_T``), and a body force is the right model only together with gravity
  (buoyancy ``rho g beta dT``) -- which this solver has neither (AGENTS: no gravity by default;
  Boussinesq ruled out by the user).
* Armed at the family's own density anchor (``TRef = P0/R = 341.25`` K) on the production config
  ``park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_ab1``: NON-FINITE within 250 steps
  (t = 1.25 s) while the switch-OFF twin survived 10 000. The in-repo fixture reproduced it in ~20
  steps and Darcy damping did not save it: porous=False died at step 20, porous=True at step 19.
  That was this module's ``xfail(strict=True)`` leg; it is gone rather than converted, because a key
  that can no longer be armed can never XPASS -- a strict xfail would have turned the retirement
  into a false red. Its measured content lives on in this docstring.
* Even a UNIFORM field was not clean on ax: the scalar broadcast/recovery round-trip leaves ~1e-16
  cell force and the pure-fluid axis-row radial mode amplifies any seed exponentially (OFF twin flat
  at 3e-9 over 130 steps; armed 1.6e-9 -> 9e-3 in 130). So the 2D/3D "uniform armed stays at
  machine zero" contract is NOT reachable on ax -- an A12-family ulp knife edge, recorded because it
  is the same mode the retired TDW carrier faced through ``s = cs^2/(2 r_lu)`` (tasks #12/#13).
* The ax domain is bounded in both directions (axis / wall / axial faces), so missing stencil links
  took the OWN-cell value = zero contribution from that link = zero-gradient extrapolation of the
  pressure force. No wrap: wrapping would pull the opposite medium into the interface force. That
  domain fact is format knowledge and is kept here for whoever mirrors such a carrier into 2D/3D.

The two behavioural contracts that mattered (uniform theta drives no flow; a hot/cold interface
drives flow hot -> cold) moved to the TDW gate, and were retired WITH the feature on:
``tests/axisym/test_ax_variable_sound_speed.py`` is now the RETIREMENT gate (R86 polarity flip), not
a feature gate. Their measured content stays in the historical design records listed above.
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

T_REF = 400.0

_AX_BC = {"left": "symmetric", "right": "wall", "up": "periodic",
          "down": "periodic"}

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "LBM"


@pytest.fixture(autouse=True)
def _serial_env(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)


def _cfg(thermal=True, fp_key=None, porous=False):
    cfg = build_case(
        dim=2, axisym=True, nx=16, ny=32, arch="cpu",
        bc=_AX_BC, body_force=[0.0, 0.0, 0.0],
        temperature=thermal, precision="f64",
        porous_media=porous,
    )
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9
    if fp_key is not None:
        cfg["flowProperties"]["thermalPressure"] = fp_key
    return cfg


def test_declaring_the_key_on_ax_is_refused_and_names_why_there_is_no_redirect():
    """A named rejection, plus its accept twin.

    A raise leg alone cannot tell "retired" from "broken", so the twin is the SAME fixture without
    the key: it must still load. That 2D/3D must still accept the key is pinned structurally in
    `test_the_2d_3d_route_is_untouched_by_the_ax_retirement` and behaviourally by
    tests/flow/test_thermal_pressure_coupling.py.

    The message may only mention ``variableSoundSpeed`` in order to say that IT TOO is retired
    : a rejection that redirects the user to a deleted carrier sends them in a circle,
    which is exactly the failure this leg pins against.
    """
    cfg = _cfg(fp_key={"TRef": T_REF})
    assert validate_config(cfg, dim=2) == 0
    with pytest.raises(ValueError, match="retired on LBM_ax") as exc:
        run_case(cfg, steps=0)
    msg = str(exc.value)
    assert "variableSoundSpeed" in msg, (
        "the message must still name the carrier that was the 2026-10-10 replacement, because that "
        "is the name the user's old config or note will use")
    assert "2026-10-21" in msg and "was itself retired" in msg, (
        "naming the TDW carrier WITHOUT saying it was retired on 2026-10-21 reads as a redirect to "
        f"a deleted key. Message:\n{msg}")
    assert "no temperature->pressure->flow carrier left" in msg, (
        "the message has to state the new fact: ax has no carrier now, so the user stops looking")

    lb = run_case(_cfg(), steps=0)
    assert float(lb._thermal_T_ref[None]) == 0.0, (
        "a keyless ax run must leave the retained arming field at zero -- that field is the whole "
        "residual risk of keeping the kernel block (see the module docstring), so it must be provably "
        "un-armed, not merely un-written by this config path")


def test_the_temperature_module_leg_is_now_preempted_by_the_retirement():
    """``thermalPressure`` + no temperature module used to raise ``module.temperature``.

    On ax the retirement check comes FIRST, which is the actionable order: "this key is gone" beats
    "enable a module" only so the next message can say the key is gone. Pinned so a reordering shows
    up here rather than in a config failing for the wrong reason.
    """
    cfg = _cfg(thermal=False, fp_key={"TRef": T_REF})
    with pytest.raises(ValueError, match="retired on LBM_ax"):
        run_case(cfg, steps=0)


def test_the_retained_kernel_side_is_registered_and_unreachable_from_the_corpus():
    """The kernel block is deliberately still there, so BOTH halves of that choice are pinned.

    Deleting it measured non-bit-inert (module docstring), so the guarantee has to come from the
    other direction: nothing in the shipped corpus can arm it, and the decision is written where the
    code is -- not only in a report. A retained-but-unreachable channel whose retention is
    undocumented is the A8/A9 shape (a key that reads as live); a retained channel whose retention IS
    documented plus corpus-checked is a registered residual.
    """
    import sys

    flow = _SRC / "LBM_ax" / "_flow.py"
    core = _SRC / "LBM_ax" / "_core.py"
    flow_text = flow.read_text(encoding="utf-8-sig")
    core_text = core.read_text(encoding="utf-8-sig")
    assert "def _thermal_pressure_acc" in flow_text, (
        "the kernel block disappeared -- then this module's whole 'retained by measurement' record "
        "is stale and the corpus leg below is guarding nothing")
    assert "DELIBERATELY STILL HERE" in core_text, (
        "the field is allocated without its reason attached: a reader will either delete it blind or "
        "re-arm it blind, and both are worse than the drift the deletion costs")

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from config_corpus import shipped_configs  # noqa: PLC0415  (single corpus口径)

    cfgs = list(shipped_configs())
    assert len(cfgs) >= 150, f"corpus read collapsed to {len(cfgs)} -- the count below means nothing"
    declaring = [str(p) for p in cfgs
                 if "thermalPressure" in (p.read_text(encoding="utf-8-sig"))]
    assert not declaring, (
        f"{len(declaring)} shipped config(s) declare the retired key, e.g. {declaring[:3]} -- they "
        "now fail at load, which is either an intentional re-archive event or a broken retirement; "
        "do not quietly un-retire the loader raise to make them pass")


def test_the_2d_3d_route_is_untouched_by_the_ax_retirement():
    """The refusal is format-scoped, and that scoping must be checkable without building a solver.

    Had the guard been written as a global refusal, 2D/3D would lose their ONLY temperature -> flow
    channel -- the cross-format damage shape this repo keeps paying for (AGENTS "一个 visco 符号四套
    ω", A24/A41).
    """
    loader = (_SRC / "config" / "_config_loader.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(loader)
    blocks = [n for n in ast.walk(tree)
              if isinstance(n, ast.If) and "thermal_p" in ast.unparse(n.test)]
    assert blocks, "the loader no longer branches on `thermal_p` -- this gate's map is stale"
    assert any(isinstance(n, ast.Raise) and "retired on LBM_ax" in ast.unparse(n)
               for node in blocks for n in ast.walk(node)), (
        "the retirement raise is not inside the thermalPressure block")
    assert any("strict_flow" in ast.unparse(node.test) for node in blocks), (
        "the ax-only scoping is gone from the block's own test: 2D/3D would be "
        "refused as well")


def test_the_retirement_leaves_the_keyless_ax_run_bounded():
    """Deleting a runtime-guarded block from the fused acceleration path is a statement-sequence
    change, so "archived legs untouched" has to be MEASURED, not asserted.

    The body force sat behind a RUNTIME guard (``T_ref > 0``), not a ``ti.static`` one, so archived
    legs did execute the branch test even with the key off. The bitwise half of the claim is the
    double-tree reading quoted in the commit (`ax_bitwise_ab.py` against the pre-retirement tree);
    this leg is the cheap in-repo half -- the keyless thermal case still runs, stays finite, and
    does not develop flow out of nothing.
    """
    lb = run_case(_cfg(), steps=20)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    assert np.isfinite(v).all() and np.isfinite(rho).all(), "post-retirement run went non-finite"
    assert float(np.abs(v).max()) < 1e-2, (
        f"a keyless case should not develop flow from nothing "
        f"(|v|max {float(np.abs(v).max()):.3e})")
