"""Gate for the LBM_ax property-bridge registration red line.

AGENTS ("LBM_ax 物性属性桥：setter 写入名必须逐字登记") records that ``TF``/``TS``
on LBM_ax are *properties* returning a throwaway ``_ScalarFieldProxy``, so an
attribute write whose name is not in ``_MODEL_ATTRS`` lands on an object that is
discarded immediately — no error, no warning. That hole let constant
conductivity and the whole ``conductivity_model`` switch be silently lost twice.

Today the line holds, but **not** because of the registration table: the only
shared-layer writes that are unregistered (``_D_phys``) survive purely because
LBM_ax overrides those setters (``AxialInput``). Delete one override and the
silent loss comes back. This module turns that invariant into a permanent,
JIT-free gate.

Legs (repo rule: every raise leg needs its same-family accept leg):
  * the real tree passes (accept);
  * a fabricated unregistered write IS reported (liveness — proves the gate has
    teeth rather than passing because it parses nothing);
  * the two MRO facts the gate leans on are pinned explicitly.
"""

import ast
import pathlib

import pytest

pytest.importorskip("taichi")

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.LBM_ax._core import _ScalarFieldProxy  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
# Layers whose code is shared by all three solver formats — only writes made
# here can ever reach the ax proxy. LBM2D/ and LBM3D/ have real ScalarField
# objects and are out of scope by construction.
SHARED_LAYERS = ("common", "config", "run", "util", "transport")
PROXY_FIELDS = ("TF", "TS")


def _shared_writes() -> list[tuple[str, int, str, str]]:
    """Every ``….TF.<name> = …`` / ``….TS.<name> = …`` write in shared layers.

    Returns ``(relpath, lineno, setter_name, written_attr)``.
    """
    out: list[tuple[str, int, str, str]] = []
    for layer in SHARED_LAYERS:
        root = REPO / "src" / "LBM" / layer
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = str(path.relative_to(REPO))
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.FunctionDef):
                    continue
                for node in ast.walk(fn):
                    if not isinstance(node, (ast.Assign, ast.AugAssign)):
                        continue
                    targets = (
                        node.targets if isinstance(node, ast.Assign) else [node.target]
                    )
                    for tgt in targets:
                        if (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Attribute)
                            and tgt.value.attr in PROXY_FIELDS
                            and isinstance(tgt.value.value, ast.Name)
                        ):
                            out.append((rel, node.lineno, fn.name, tgt.attr))
    return out


def _is_bridged(name: str) -> bool:
    return name in _ScalarFieldProxy._MODEL_ATTRS


def _setter_is_ax_overridden(setter: str) -> bool:
    """True when LBM_ax supplies its own implementation of ``setter``."""
    impl = getattr(LBM2DAxialSolver, setter, None)
    if impl is None or not hasattr(impl, "__qualname__"):
        return False
    return not impl.__qualname__.startswith("SharedIOMixin")


def _violations(writes) -> list[tuple[str, int, str, str]]:
    return [
        (rel, line, setter, name)
        for rel, line, setter, name in writes
        if not _is_bridged(name) and not _setter_is_ax_overridden(setter)
    ]


def test_gate_sees_the_writes_it_claims_to():
    """Liveness self-check: the scanner must find real proxy writes, and the
    registered ones must be recognised as bridged."""
    writes = _shared_writes()
    assert writes, "scanner found no TF/TS proxy writes at all — it is not working"
    names = {name for _, _, _, name in writes}
    # names known to go through the bridge table (they appear in _shared_io.py)
    assert {"capacity_model", "cm", "Pr", "thermal_diff"} <= names, names
    for bridged in ("capacity_model", "cm", "Pr", "thermal_diff", "cond", "Trange"):
        assert _is_bridged(bridged), bridged


def test_unregistered_write_is_reported_by_the_gate():
    """Raise leg: a setter that is neither ax-overridden nor registered must be
    caught. Built from source text so no production file has to be touched."""
    fake = 'class SharedIOMixin:\n    def set_fluid_mystery(self, v):\n        self.TF.never_registered_name = v\n'
    parsed = []
    tree = ast.parse(fake)
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
                    tgt = node.targets[0]
                    if isinstance(tgt.value, ast.Attribute) and tgt.value.attr in PROXY_FIELDS:
                        parsed.append(("fake.py", node.lineno, fn.name, tgt.attr))
    assert len(parsed) == 1, parsed
    bad = _violations(parsed)
    assert bad == [("fake.py", 3, "set_fluid_mystery", "never_registered_name")], bad


def test_ax_override_detection_matches_todays_measured_mro():
    """Pins the exact coupling the gate leans on.

    ``set_fluid_thermal_diff`` is the pair of writes that keep the gate green
    today *without* registration (they write ``_D_phys``). If someone deletes
    the ax override so the shared implementation runs again, this test names the
    setter instead of the physics silently changing.
    """
    assert _setter_is_ax_overridden("set_fluid_thermal_diff")
    assert _setter_is_ax_overridden("set_solid_thermal_diff")
    assert _setter_is_ax_overridden("set_fluid_Trange")
    # the shared implementation is what ax uses for capacity/conductivity —
    # those work because the names ARE registered
    assert not _setter_is_ax_overridden("set_fluid_capacity")
    assert _is_bridged("_D_phys") is False  # the coupling, documented as a fact


def test_no_shared_proxy_write_is_silently_dropped_on_ax():
    """The gate itself: zero unregistered-and-not-overridden proxy writes."""
    bad = _violations(_shared_writes())
    assert not bad, (
        "Shared-layer writes onto TF/TS that LBM_ax neither bridges nor "
        "overrides — on ax these land on the throwaway proxy and are lost "
        "silently. Register them in _ScalarFieldProxy._MODEL_ATTRS or keep an "
        "AxialInput override:\n"
        + "\n".join(f"  {rel}:{line} {setter}() -> .{name}" for rel, line, setter, name in bad)
    )
