"""零 JIT 门：耦合普查仪器、mu(T) 接线扫描、量级表仪器各自的牙（默认道）。

三条职责，全是本仓「绿灯不等于对」那一类：

1. **普查的读数方向**。 修复后 ax 的 ``viscosity/tau from T`` 必须 **LIVE** 且证据
   唯一指向单点访问器 ``_mu_lu``；``buoyancy rho(T)*g`` 三格式必须 **DEAD**（这是
   记载本体，不是漏检）。两条都要能被篡改翻面——一个不能翻面的普查，其 DEAD 与
   「模式看不见」同形（AGENTS：「某格式某角色行数为 0 在复核仪器解析力之前不构成缺位证据」）。
2. **接线扫描必须能失败**。 ``ax_mu_of_temperature_wiring.py --check`` 是「流体核
   不得直读 ``visco``」的常驻门；它自己的活性由 ``--probe``（摘掉 ``_mu_lu`` 豁免）
   与本文件的注入探针（往流体核里塞一条直读）双向钉住。
3. **量级表复现既有记载**。 ``acoustic_limit`` 的压强容量比必须落在 AGENTS 记载的
   ~1.5e7 上（同一物理量的独立重算）；理想气体密度给解析锚点；读数对所声明的
   粘度必须有正确方向的响应。
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(name: str):
    path = ROOT / "scripts" / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"cannot load instrument {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tampered_ax_tree(tmp_path: pathlib.Path, edits) -> pathlib.Path:
    """Copy src/LBM/LBM_ax into tmp and apply (old, new) text patches to _flow.py."""
    dst = tmp_path / "LBM_ax"
    shutil.copytree(ROOT / "src" / "LBM" / "LBM_ax", dst)
    shutil.rmtree(dst / "__pycache__", ignore_errors=True)
    flow = dst / "_flow.py"
    text = flow.read_text(encoding="utf-8")
    for old, new in edits:
        assert old in text, f"tamper anchor missing from _flow.py: {old!r}"
        text = text.replace(old, new, 1)
    flow.write_text(text, encoding="utf-8")
    return tmp_path


# ── 1. census verdicts, both directions ────────────────────────────────────
def test_census_reports_ax_mu_of_T_live_and_pointing_at_one_accessor():
    mod = _load("ax_thermal_flow_coupling_census")
    data = mod.census()
    table = mod.role_table(data)
    ax = table["viscosity/tau from T"]["ax"]
    assert ax, ("ax is reported blind to T in its viscosity path -- the _mu_lu "
                "wiring is not where the census looks, so the parity fix would be "
                "unverifiable")
    assert {h["fn"] for h in ax} == {"_mu_lu"}, (
        f"mu(T) must be read at exactly one place; found "
        f"{sorted({h['fn'] for h in ax})}")
    assert not table["buoyancy rho(T)*g"]["ax"], (
        "ax gained a gravity/buoyancy read -- update the design doc's verdict "
        "before trusting the recorded 'no buoyancy anywhere' claim")


def test_census_can_be_blinded(tmp_path):
    """Remove the T read from _mu_lu and the ax cell must go DEAD.

    The tamper deletes the whole temperature evaluation, not one operand: a
    first version of this probe replaced only the TF_S term and the census went
    on reporting LIVE off TF_v_ref -- a weak probe, not a weak census, but only
    the probe could tell them apart.
    """
    mod = _load("ax_thermal_flow_coupling_census")
    base = _tampered_ax_tree(tmp_path, [
        # `_mu_lu` 的 Sutherland 分支
        ("(self.LBM.TF_v_ref\n"
         "                 + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale)",
         "300.0"),
        # 混合分支（缩进更深，所以是另一条锚点）。只改第一条时混合分支仍在读 T，
        # 普查报 LIVE 是**对的**——那时是探针过期，不是普查没牙。
        ("(self.LBM.TF_v_ref\n"
         "                     + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale)",
         "300.0"),
    ])
    data = {"ax": mod.scan_format(mod.FORMATS["ax"], base=str(base))}
    table = mod.role_table(data)
    assert not table["viscosity/tau from T"]["ax"], (
        "NO TEETH: the census still calls ax LIVE after its only mu(T) read was "
        "deleted -- every DEAD in the table would be decoration")


def test_census_can_be_inflated(tmp_path):
    """Inject a gravity read and the buoyancy cell must go LIVE (pattern bites)."""
    mod = _load("ax_thermal_flow_coupling_census")
    base = _tampered_ax_tree(tmp_path, [(
        "        a = self._ext_acc()\n        if ti.static(self.LBM._has_ibm):",
        "        a = self._ext_acc()\n        a = a + self.LBM.gravity\n"
        "        if ti.static(self.LBM._has_ibm):",
    )])
    data = {"ax": mod.scan_format(mod.FORMATS["ax"], base=str(base))}
    table = mod.role_table(data)
    assert table["buoyancy rho(T)*g"]["ax"], (
        "the buoyancy role never fires, not even on an injected rho*g read -- "
        "its DEAD cell means nothing")


# ── 2. the wiring scan is a gate, not a comment ────────────────────────────
def test_wiring_check_and_probe_both_pass():
    mod = _load("ax_mu_of_temperature_wiring")
    assert mod.check() == 0, "a flow kernel still reads visco directly"
    assert mod.probe() == 0, "the wiring scan cannot fail -- it is not a gate"


def test_wiring_scan_fails_on_a_direct_visco_read(tmp_path):
    mod = _load("ax_mu_of_temperature_wiring")
    flow = tmp_path / "_flow.py"
    text = (ROOT / "src" / "LBM" / "LBM_ax" / "_flow.py").read_text(encoding="utf-8")
    # The anchor is the Darcy drag's viscosity read inside `_acceleration`.
    # It used to be `nu = self._mu_lu(i, j) / ti.max(rho, EPS)`; the `/rho` was
    # removed on (visco is kinematic -- see
    # tests/axisym/test_ax_viscosity_is_kinematic.py), so the anchor is the
    # undivided form now.
    anchor = "            nu = self._mu_lu(i, j)"
    assert anchor in text
    flow.write_text(text.replace(anchor,
                                 "            nu = self.LBM.visco",
                                 1), encoding="utf-8")
    bad = mod.offenders(str(flow))
    assert any(name == "_acceleration" for name, _ in bad), (
        f"injected a direct visco read into _acceleration and the scan reported "
        f"{bad} -- the gate is blind")


# ── 3. the scale table reproduces the recorded calibers ────────────────────
def test_scales_ideal_gas_anchor_and_monotonicity():
    mod = _load("ax_nonisothermal_scales")
    # analytic anchor: rho = p/(R/M * T)
    r_spec = 8.314462618 / 0.028
    assert abs(mod.rho_ideal(305.0) - 101325.0 / (r_spec * 305.0)) < 1e-9
    rows = mod.property_ladder([305.0, 600.0, 900.0], 1.5e-5)
    assert [r["rho_kg_m3"] for r in rows] == sorted(
        [r["rho_kg_m3"] for r in rows], reverse=True)
    assert rows[2]["nu_m2_s"] > rows[0]["nu_m2_s"] > 0.0
    assert rows[2]["mu_Pa_s"] > rows[0]["mu_Pa_s"]


def test_scales_capacity_ratio_lands_on_the_recorded_number():
    """AGENTS records the ax pressure-capacity gap as ~1.5e7; recompute it here.

    The recorded value came from the darcy-6e10 NaN probe; this instrument derives
    it from sound speeds alone, so agreement is an independent cross-check of the
    claim that the lattice cannot carry rho(T).
    """
    mod = _load("ax_nonisothermal_scales")
    a = mod.acoustic_limit(dx=1e-3, dt=5e-3, T=688.0)
    assert 7e6 < a["capacity_ratio"] < 3e7, (
        f"capacity ratio {a['capacity_ratio']:.3e} off the recorded 1.5e7 band")
    assert a["drho_over_rho_lattice_for_reference_dp"] > 1e3, (
        "the lattice should need a >1000x density change to carry the reference "
        "pressure drop -- if that stops being true the two-density split argument "
        "in the design doc must be revisited")


def test_scales_responds_to_the_declared_viscosity():
    """Teeth: a 10x different declared nu must move the nu/declared column by 10x."""
    mod = _load("ax_nonisothermal_scales")
    a = mod.property_ladder([688.0], 1.5e-5)[0]
    b = mod.property_ladder([688.0], 1.5e-4)[0]
    assert abs(a["nu_over_declared"] / b["nu_over_declared"] - 10.0) < 1e-9


def test_scales_reads_the_production_config(tmp_path=None):
    mod = _load("ax_nonisothermal_scales")
    cfg_path = str(ROOT / "configs" /
                   "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml")
    nums = mod.config_numbers(mod.read_config(cfg_path))
    assert nums["nu_declared"] == pytest.approx(1.5e-5)
    assert nums["u_in"] == pytest.approx(0.01)
    assert nums["dx"] == pytest.approx(1e-3) and nums["dt"] == pytest.approx(5e-3)
    assert nums["tube_l"] == pytest.approx(0.3), (
        "the 300 mm furnace-tube rule (2026-09-30) is not reflected in what the "
        "instrument reads -- it would size the expansion term for the wrong domain")
