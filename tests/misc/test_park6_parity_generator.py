"""park6 3D「新口径」（parity）孪生胎的契约门：把 2026-11-14 打通的那五处 ax 物理钉住。

为什么需要这道门：`configs/park6_3d_2026-11-01/T879_park6_3d.yaml`（战役胎）是被迫降级的版本——
它没有 `gasState`、没有 `pressureEvolution`、没有 `capacityDensity`、粘性走 kinematic、入口挂在
`down`（y 法向）= 闭炉。这五处是**逐条量过**的（README §7.25.20/21/22/23/25），一旦有人把它们当成
「3D 跑不动的东西」重新删回战役口径，读数会静默回到旧账上：既没有报错，也没有任何有限性检查变红。

判据（每条都点名读数，读不到即红）：
  * `parity/T879_park6_3d_parity.yaml` 存在且能被 `LBM.config.load_config` 载入（分母 = 1 个文件，
    不是「扫到几个算几个」）；
  * `flowProperties.gasState` 与 ax 源配置**逐字相同**（P0/T_ref 一致；R 由惰性组分推导，ax 也如此）；
  * `flowProperties.viscosity.basis == dynamic`（有 gasState 才能这么写，R16 会替我们守）；
  * `basic.pressureEvolution is True`、`thermalPropertiesFluid.capacityDensity == physical`；
  * `boundaryCondition.forward` 是 `inlet` 且速度 +z（R91 的符号腿会一起守）、`back` 是
    `outlet_pressure`、`left/right/down/up` 四面是 `wall`；
  * `outlet_flux` 采样器的 `face` 是 `z+`（跟着出口走，不是 `y+`）；
  * 负腿：**战役胎**仍然没有以上任何一项（证明 `--parity` 不是空开关）；
  * 漂移腿：仓库里的 parity 配置必须等于生成器现算的结果（手改会被抓）。

道次：快道（只读配置 + 生成器纯函数，不编译内核、不建求解器）。
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import yaml

from LBM.config import load_config

ROOT = pathlib.Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts" / "experiments" / "build_park6_3d.py"
AX_SOURCE = ROOT / "configs" / "park6_ofaligned_2026-10-29" / "T879_park6.yaml"
PARITY_DIR = ROOT / "configs" / "park6_3d_2026-11-01" / "parity"
CAMPAIGN = ROOT / "configs" / "park6_3d_2026-11-01" / "T879_park6_3d.yaml"
TEMPS = (633, 688, 736, 783, 831, 879)


def _parity(temp: int) -> pathlib.Path:
    return PARITY_DIR / f"T{temp}_park6_3d_parity.yaml"



def _generator():
    """Import the generator by path (it lives outside the installed package)."""
    assert GENERATOR.is_file(), f"generator missing: {GENERATOR}"
    script_dir = str(GENERATOR.parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    spec = importlib.util.spec_from_file_location("build_park6_3d", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(path: pathlib.Path) -> dict:
    assert path.is_file(), f"config missing: {path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data, f"config is empty: {path}"
    return data


def _ax_source(temp: int) -> pathlib.Path:
    return ROOT / "configs" / "park6_ofaligned_2026-10-29" / f"T{temp}_park6.yaml"


@pytest.mark.parametrize("temp", TEMPS)
def test_parity_leg_carries_the_ax_physics(temp: int) -> None:
    cfg = _load(_parity(temp))
    ax = _load(_ax_source(temp))
    flow = cfg["flowProperties"]

    assert flow.get("gasState") == ax["flowProperties"]["gasState"], (
        "parity leg must keep the ax gasState verbatim "
        f"(ax={ax['flowProperties']['gasState']}, parity={flow.get('gasState')})"
    )
    assert flow["viscosity"]["basis"] == "dynamic"
    assert cfg["basic"].get("pressureEvolution") is True
    assert cfg["thermalPropertiesFluid"].get("capacityDensity") == "physical"


@pytest.mark.parametrize("temp", TEMPS)
def test_parity_leg_carries_the_matching_darcy(temp: int) -> None:
    """The twin must carry the darcy of the ax leg it is compared against.

    The campaign source configs sit on the ax CAMPAIGN 6e10 m^-2 book, which 3D
    cannot run at all (no volumetric outlet for the porous mass source: devlog
    2026-11-01 「缺陷⑤」; the generated 3D twin went NaN at ~9 s, step 3627, while
    the ax legs ran).  The ax leg this parity set is measured against is
    `configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_narrow.yaml`
    (darcy 1e7), so the twin carries 1e7.
    """
    cfg = _load(_parity(temp))
    ax = _load(_ax_source(temp))
    zones = cfg["initialCondition"]["solid"]
    poro = [z for z in zones.values() if isinstance(z, dict) and "darcy" in z]
    assert poro, "no solid zone declares darcy -- the leg would be vacuous"
    for z in poro:
        assert float(z["darcy"]) == pytest.approx(1.0e7), z["darcy"]

    # Teeth: the value really changed, i.e. the ax source is NOT already 1e7.
    ax_darcy = [
        float(z["darcy"])
        for z in ax["initialCondition"]["solid"].values()
        if isinstance(z, dict) and "darcy" in z
    ]
    assert ax_darcy and all(v != pytest.approx(1.0e7) for v in ax_darcy), ax_darcy


@pytest.mark.parametrize("temp", TEMPS)
def test_parity_leg_runs_the_same_gas_conductivity_law_as_ax(temp: int) -> None:
    """The twin must run ax's Eucken k(T), not the campaign's quartic stand-in.

    The archived campaign twins replaced ax's ``eucken`` with a quartic
    polynomial fitted to ``kappa(T)/rho_g(T)`` because 2D/3D had no Eucken arm
    (``config/_case_factory.py`` refused it).  That stand-in returns
    **0.178 W/(m·K)** at 879 K against ax's 0.060 — 2.75x too conductive, priced
    at +47.3 K on the solid surface (README §8.4).  Since 2026-11-15 2D/3D own
    the real arm (``common/_thermal_base.py::eucken_conductivity``), so the
    parity twin carries ``type: eucken`` + the dynamic Sutherland book + the gas
    state the law needs (``Cv = cp - R``).
    """
    cfg = _load(_parity(temp))
    ax = _load(_ax_source(temp))
    cond = cfg["thermalPropertiesFluid"]["conductivity"]
    ax_cond = ax["thermalPropertiesFluid"]["conductivity"]

    # Teeth: the ax leg really books eucken, else this leg would pin nothing.
    assert str(ax_cond["type"]).lower() == "eucken", ax_cond
    assert str(cond["type"]).lower() == "eucken", cond

    fp = cfg["flowProperties"]
    assert str(fp["viscosity"]["basis"]).lower() == "dynamic", fp["viscosity"]
    gas = fp["gasState"]
    assert float(gas["referencePressure"]) > 0.0, gas
    assert float(gas["referenceTemperature"]) > 0.0, gas
    # `eucken` multiplies a DYNAMIC mu by Cv = cp - R; both inputs come from the
    # gas state, so the solver refuses the combination without it.
    assert ax["flowProperties"]["gasState"]["referencePressure"] == pytest.approx(
        float(gas["referencePressure"])
    )


@pytest.mark.parametrize("temp", TEMPS)
def test_parity_leg_puts_the_throughflow_on_the_tube_axis(temp: int) -> None:
    cfg = _load(_parity(temp))
    bcs = cfg["boundaryCondition"]
    ax = _load(_ax_source(temp))["boundaryCondition"]

    assert bcs["forward"]["flow"]["type"] == "inlet"
    vz = float(bcs["forward"]["flow"]["velocity"][2])
    assert vz > 0.0, f"forward is the z- face: the inlet must flow +z, got {vz}"
    assert vz == pytest.approx(float(ax["down"]["flow"]["velocity"][1])), (
        "the axial inlet speed must be the ax leg's axial speed"
    )
    assert bcs["back"]["flow"]["type"] == "outlet_pressure"
    for face in ("left", "right", "down", "up"):
        assert bcs[face]["flow"]["type"] == "wall", face

    faces = {
        item.get("face")
        for item in cfg["sampling"]["items"]
        if item.get("type") == "outlet_flux"
    }
    assert faces == {"z+"}, f"outlet_flux must follow the outlet face, got {faces}"


def test_campaign_twin_still_switches_the_ax_physics_off() -> None:
    """Negative leg: the flag must do something (R70 -- both arms must differ)."""
    cfg = _load(CAMPAIGN)
    assert "gasState" not in cfg["flowProperties"]
    assert cfg["flowProperties"]["viscosity"]["basis"] == "kinematic"
    assert "pressureEvolution" not in cfg["basic"]
    assert "capacityDensity" not in cfg["thermalPropertiesFluid"]
    bcs = cfg["boundaryCondition"]
    # 战役胎在 2026-11 的 3D 进出门收口（c66e5cc4）之后与 parity 腿同一套面序：
    # forward=z- 是入口、back=z+ 是出流、其余四面是壁。旧版这里断言 down 是 inlet
    # （2D 口径的遗留），3D 的 down 早已是 y- 壁 ⇒ 改成钉住当前契约，仍然有牙：
    # 战役胎一旦改成别的面序（或漏掉 off 开关以外的差异）本腿就红。
    assert bcs["forward"]["flow"].get("type") == "inlet"
    assert bcs["back"]["flow"].get("type") == "outlet_pressure"
    for face in ("left", "right", "down", "up"):
        assert bcs[face]["flow"].get("type") == "wall", face


def test_parity_config_loads_through_the_real_loader() -> None:
    for temp in TEMPS:
        loaded = load_config(str(_parity(temp)), plain=True)
        assert loaded["flowProperties"]["gasState"], temp


@pytest.mark.parametrize("temp", TEMPS)
def test_parity_legs_are_resumable(temp: int) -> None:
    """A 150 s leg cannot run in one process here (R92 stops it at 83 C after ~30 min).

    So every parity leg must (a) write checkpoints often enough to bound a chunk, and
    (b) keep them in its own run directory -- a shared directory would let a chunk of
    one temperature resume from another temperature's file (R70 needs a live arm).
    """
    cfg = _load(_parity(temp))
    ckpt = cfg["outputControl"]["checkpoint"]
    assert ckpt["enabled"] is True
    interval = float(ckpt["interval"])
    assert interval <= 30.0, (
        f"T{temp} parity leg writes a checkpoint only every {interval:g} s; the "
        "thermal watchdog kills a process at ~30 min of load, so chunks must be "
        "short enough to finish inside that budget"
    )
    assert str(temp) in ckpt["path"], ckpt["path"]
    assert f"T{temp}" in cfg["sampling"]["output_dir"], cfg["sampling"]["output_dir"]



@pytest.mark.parametrize("temp", TEMPS)
def test_checked_in_parity_config_is_what_the_generator_produces(temp: int) -> None:
    """Drift guard: a hand edit to any generated file must not pass unnoticed."""
    module = _generator()
    cfg, rec = module.build(temp, parity=True)
    assert rec["changes"], "generator recorded no changes -- the manifest would be empty"
    expected = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=200)
    actual = _parity(temp).read_text(encoding="utf-8")
    assert actual == expected, (
        f"configs/park6_3d_2026-11-01/parity/{_parity(temp).name} is not what "
        f"scripts/experiments/build_park6_3d.py --parity --temperature {temp} emits; "
        "regenerate it instead of hand-editing (R50)"
    )
