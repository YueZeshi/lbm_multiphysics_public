"""模块开关必须是真 bool：None 流进 ``ti.static()`` 只会得到一行读不出来的 TaichiTypeError。

Role: 钉住 2D/3D/ax 三格式在 ``__init__`` 里把 ``isThermal/isChemical/isPoro/isRadiation``
      强制成 ``bool``，并跑一次「只开温度、不开多孔」的 3D 冒烟（2026-11-22 之前它会死在
      ``Invalid constant scalar data type: <class NoneType>``，错误行指向内核里某个 ``ti.static``）。
Callers: pytest（快道 ``-m "not slow"`` 只跑 AST 腿；慢道跑真编译腿）。

为什么：``module.temperature: true`` 而 ``module.porous_media`` 缺省是**合法的**算例（纯流体加热
通道，无固相）。2D 自 ``LBM2D/_core.py:762-765`` 起就一直 ``bool(...) if ... is not None else False``；
3D 与 ax 直接 ``self.temperature = isThermal``，缺省键给的是 ``None`` ⇒ ``self.radiation = None``
⇒ 内核里 ``ti.static(self.radiation)`` 编译期炸在无关的一行上（R16 的静默地雷）。
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "2d": ROOT / "src/LBM/LBM2D/_core.py",
    "3d": ROOT / "src/LBM/LBM3D/_core.py",
    "ax_core": ROOT / "src/LBM/LBM_ax/_core.py",
    "ax_init": ROOT / "src/LBM/LBM_ax/__init__.py",
}
FLAGS = ("temperature", "chemistry", "poro", "radiation")


def _assignments(path):
    """``{flag: [value-source, ...]}`` for ``self.<flag> = ...`` statements."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {flag: [] for flag in FLAGS}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Attribute):
                continue
            if not (isinstance(target.value, ast.Name) and target.value.id == "self"):
                continue
            if target.attr in out:
                out[target.attr].append(ast.get_source_segment(path.read_text(encoding="utf-8"), node.value))
    return out


PARAMS = ("isThermal", "isChemical", "isPoro", "isRadiation")


@pytest.mark.parametrize("label", sorted(FILES))
def test_every_format_coerces_the_module_flags_to_bool(label):
    """A bare ``self.radiation = isRadiation and isThermal`` leaves ``None`` in place."""
    found = _assignments(FILES[label])
    assert set(found) == set(FLAGS)
    offenders = []
    for flag, values in found.items():
        assert values, f"{label}: {flag} is never assigned in __init__"
        for src in values:
            # 只有「把入口参数直接赋出去」才是缺陷；字面量、self.* 重算、bool(...) 都安全。
            if any(p in src for p in PARAMS) and "bool(" not in src:
                offenders.append((flag, src))
    assert not offenders, (
        f"{label}: module flags assigned straight from the ctor params -> {offenders}; "
        "None reaches ti.static()"
    )


def test_the_scan_reads_all_four_flag_sites_in_all_three_formats():
    """Teeth for the parametrised leg: a rename that empties the scan must fail here."""
    counts = {label: sum(len(v) for v in _assignments(path).values()) for label, path in FILES.items()}
    assert min(counts.values()) >= 4, counts
    assert len(counts) == 4


@pytest.mark.slow
def test_temperature_without_porous_steps_in_3d():
    """The 12-cubed smoke: temperature on, porous off, two steps. Used to die at ti.static(None)."""
    import taichi as ti

    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    n, dx, dt = 8, 1.0e-3, 1.0e-3
    s = LBM3DSolver(
        X=n * dx, Y=n * dx, Z=n * dx, dx=dx, dt=dt, name="temp_no_poro",
        isThermal=True, isChemical=None, isPoro=None, isRadiation=None,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    assert s.temperature is True
    assert s.chemistry is False, "chemistry=None must collapse to False, not stay None"
    assert s.poro is False, "poro=None must collapse to False, not stay None"
    assert s.radiation is False, "radiation=None must collapse to False, not stay None"
    s.set_fluid_Trange([250.0, 2300.0])
    s.set_solid_Trange([250.0, 2300.0])
    s.init_simulation()
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    s.TF.S.fill((305.0 - s.TF.v_ref) / s.TF.v_scale)
    s.TS.S.fill((305.0 - s.TS.v_ref) / s.TS.v_scale)
    s.init_kernel()
    for _ in range(2):
        s.step()
    ts = s.TS.S.to_numpy()
    assert ts.size > 0
    assert (ts == ts).all(), "TS went NaN in the first two steps"
