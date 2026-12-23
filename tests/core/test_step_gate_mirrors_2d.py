"""The per-step schedule gate must read host mirrors, not device fields (2026-12-05).

`_step_ab/_step_aa/_step_et` (2D) and `step/_step_aa` (3D) test
`t_phys >= TF_delay/TS_delay/chemistry_field_delay` and bump
`_chem_step_counter` in Python every step.  A `field[None]` read (or a
read-modify-write) is a device→host copy that syncs the whole device
(~120 µs regardless of grid size), so those reads now come from host mirrors
(`_TF_delay_host`, `_TS_delay_host`, `_chem_delay_host`,
`_chem_step_counter_host`, `_chem_subcycle_host`) that the setters and the
checkpoint restore keep in lock-step with the fields.

Legs:
1. **Wiring** (2D solver): every setter moves the mirror and the field together.
2. **Scope 2D** (AST, has teeth): inside step() and the four _step_* dispatch
   arms no delay / counter / subcycle / clock field is *read* (`field[None]`
   on the RHS); the mirrors are read. step() is included because the old
   per-step device read lived there (``t_phys = self.t[None]``).
3. **Scope 3D** (AST, has teeth): same contract for `step` / `_step_aa` of the
   3D solver (R13: one role, one set of arithmetic — 3D must not regress to the
   device read while 2D is fixed).
   Kernels may keep reading the fields — they read device memory for free.
"""

import ast
from pathlib import Path

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NX, NY = 16, 8
DX, DT = 1e-3, 1e-4
T_REF, T_SCALE = 300.0, 100.0

_SRC = Path(__file__).resolve().parents[2] / "src" / "LBM"
_EVOLUTION_2D = _SRC / "LBM2D" / "_evolution.py"
_EVOLUTION_3D = _SRC / "LBM3D" / "_evolution.py"
# 2D: the per-step device read used to live in step() itself (``t_phys =
# self.t[None]``), so step() must be scanned too; _step_slbm is the fourth
# dispatch arm and is audited alongside the other three (R13: one role, all arms).
_STEP_METHODS_2D = ("step", "_step_ab", "_step_aa", "_step_et", "_step_slbm")
_STEP_METHODS_3D = ("step", "_step_aa")
_DEVICE_GATES = (
    "TF_delay",
    "TS_delay",
    "chemistry_field_delay",
    "_chem_step_counter",
    "chem_subcycle_interval",
    # The clock is a 0-D field too: reading it per step costs a device round trip
    # (~120 us idle, several hundred under load) and forces a sync. Step methods
    # must use ``time_lattice``; ``_advance_time`` owns the field write.
    "t",
)
_MIRRORS = (
    "_TF_delay_host",
    "_TS_delay_host",
    "_chem_delay_host",
    "_chem_step_counter_host",
    "_chem_subcycle_host",
)


def _thermal_case(is_chemical: bool = False) -> LBM2DSolver:
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name="gate_mirror",
        isThermal=True, isChemical=is_chemical,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.TF.set_BC(2, BC.fixedValue)
    s.TF.set_BC(3, BC.fixedValue)
    s.TF.set_BC(0, BC.periodic)
    s.TF.set_BC(1, BC.periodic)
    s.TF.set_s_BC_value(2, T_REF + T_SCALE)
    s.TF.set_s_BC_value(3, T_REF)
    s.set_TF_delay(0.0)
    s.init_simulation()
    return s


def test_setters_keep_mirror_and_field_together():
    s = _thermal_case(is_chemical=True)
    s.set_TF_delay(0.25)
    s.set_TS_delay(0.5)
    s.set_chemistry_delay(0.75)
    s.set_chemistry_subcycle(3)
    assert s._TF_delay_host == 0.25 and s.TF_delay[None] == 0.25
    assert s._TS_delay_host == 0.5 and s.TS_delay[None] == 0.5
    assert s._chem_delay_host == 0.75 and s.chemistry_field_delay[None] == 0.75
    assert s._chem_subcycle_host == 3 and s.chem_subcycle_interval[None] == 3


def _assert_no_device_gate_reads(path: Path, methods: tuple) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = 0
    violations = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in methods:
            continue
        found += 1
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Subscript) or not isinstance(sub.value, ast.Attribute):
                continue
            attr = sub.value.attr
            is_none_index = isinstance(sub.slice, ast.Constant) and sub.slice.value is None
            if attr in _DEVICE_GATES and is_none_index and isinstance(sub.ctx, ast.Load):
                violations.append((node.name, attr, sub.lineno))
    assert found == len(methods), (
        f"只有 {found}/{len(methods)} 个 step 方法被扫到（{path.name}）——门没读到东西（NO TEETH）"
    )
    assert not violations, (
        f"{path.parent.name} 的 step 方法仍在读设备上的 gate 字段（每读一次 ~120 µs，且强制设备同步）： "
        + ", ".join(f"{fn}:{attr}@{line}" for fn, attr, line in violations)
    )
    source = path.read_text(encoding="utf-8")
    used = [m for m in _MIRRORS if source.count(f"self.{m}") > 0]
    assert len(used) >= 4, f"{path.parent.name} 镜像只被用到 {used}——门没读到东西（NO TEETH）"


def test_2d_step_methods_read_mirrors_not_device_fields():
    _assert_no_device_gate_reads(_EVOLUTION_2D, _STEP_METHODS_2D)


def test_3d_step_methods_read_mirrors_not_device_fields():
    _assert_no_device_gate_reads(_EVOLUTION_3D, _STEP_METHODS_3D)


def test_3d_setters_keep_mirror_and_field_together():
    from LBM.LBM3D import LBM3DSolver

    s = LBM3DSolver(
        NX * DX, NY * DX, NY * DX, dx=DX, dt=DT,
        name="gate_mirror_3d", isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    assert s._TF_delay_host == 0.0 and s._TS_delay_host == 0.0
    assert s._chem_subcycle_host == 1 and s._chem_step_counter_host == 0
    s.set_TF_delay(0.25)
    s.set_TS_delay(0.5)
    s.set_chemistry_delay(0.75)
    s.set_chemistry_subcycle(3)
    assert s._TF_delay_host == 0.25 and s.TF_delay[None] == 0.25
    assert s._TS_delay_host == 0.5 and s.TS_delay[None] == 0.5
    assert s._chem_delay_host == 0.75 and s.chemistry_field_delay[None] == 0.75
    assert s._chem_subcycle_host == 3 and s.chem_subcycle_interval[None] == 3

def _assert_chem_active_published(path: Path, methods: tuple) -> None:
    """`_chem_active` is a 0-D device field every scalar kernel reads.

    Writing it from Python is a read-modify-write round trip per step; the
    publish helper writes it only when the value changes.  Inside the step
    bodies there must be no raw `self._chem_active[None] = ...`, and the
    publish helper must actually be called (otherwise the AST leg has no
    subject and would pass vacuously).
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    found = 0
    violations = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in methods:
            continue
        found += 1
        for sub in ast.walk(node):
            targets = []
            if isinstance(sub, ast.Assign):
                targets = list(sub.targets)
            elif isinstance(sub, ast.AugAssign):
                targets = [sub.target]
            for tgt in targets:
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.value, ast.Attribute)
                    and tgt.value.attr == "_chem_active"
                    and isinstance(tgt.slice, ast.Constant)
                    and tgt.slice.value is None
                ):
                    violations.append((node.name, sub.lineno))
    assert found == len(methods), (
        f"只有 {found}/{len(methods)} 个 step 方法被扫到（{path.name}）——门没读到东西（NO TEETH）"
    )
    assert not violations, (
        "step 方法仍在直接写 _chem_active（每步一次设备往返），应改走 _publish_chem_active： "
        + ", ".join(f"{fn}@{line}" for fn, line in violations)
    )
    assert source.count("_publish_chem_active(") >= 2, (
        f"{path.name} 里 _publish_chem_active 调用 {source.count('_publish_chem_active(')} 处 < 2——"
        "门没读到东西（NO TEETH）"
    )


def test_2d_step_methods_publish_chem_active_through_the_mirror():
    _assert_chem_active_published(_EVOLUTION_2D, _STEP_METHODS_2D)


def test_chem_active_mirror_is_seeded_with_the_field():
    s = _thermal_case(is_chemical=True)
    assert s._chem_active[None] == 1
    assert s._chem_active_host == 1
    s._publish_chem_active(0)
    assert s._chem_active[None] == 0 and s._chem_active_host == 0
    # Unchanged value: no device write needed, mirror and field stay in step.
    s._publish_chem_active(0)
    assert s._chem_active[None] == 0 and s._chem_active_host == 0
    s.sync_chem_active_to_device()
    assert s._chem_active[None] == 0 and s._chem_active_host == 0
