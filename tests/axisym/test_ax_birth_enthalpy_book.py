"""The birth-enthalpy companion is an ENERGY-CLOSURE term, and it is OFF in the corpus.

Scope: axisymmetric + AB streaming + BGK only.

Why this gate exists
--------------------
The mass that leaves the solid carries its enthalpy with it: the solid's stored
energy is ``C_s T_s`` with ``C_s = cp_s(T, Y) rhos(t)``, so a shrinking ``C_s``
removes ``T_s dC_s/dt`` per unit volume from the solid book.  Two independent
audits agreed that this is the largest single channel in a 736 K pyrolysis cell
(measured t ~ 210 s: -4.2e5 W/m3 at the centre, -4.1e6 W/m3 at the shell), and
that with ``pyroMassSourceEnthalpy: false`` the enthalpy is neither put into the
gas nor reported anywhere -- it is deleted from the system.

What is pinned here
-------------------
1. The gas credit is the MIXING increment ``(T_s - T_f) drho / rho``, not the
   historical ``T_s drho / rho`` (which credited the newborn gas as if it arrived
   at 0 K and self-accelerated to NaN on the 736 K leg).  Checked as an exact
   energy identity, then as a source-text assertion so a revert fails.
2. The divisor is ``_rho_phys`` -- the SAME kg/m3 book the numerator's ``drho``
   is counted in.  Pairing a real-density divisor with a lattice increment was the
   b340dc07 fault that amplified the term 2.16x at 736 K.
3. The constructor default is ON, and the share of the corpus that pins it OFF is
   measured and printed (a silent default flip is exactly the case that later
   reads as "the archive does not reproduce").
4. **Physical consistency of the temperature book** (added, user
   request: "关于 OF 那边做温度修正的地方，我们需要物理一致性检查").  The
   companion is the OpenFOAM ``heatUpGas`` channel, so its discrete form has to
   close the gas energy book on OUR grid: the credit must vanish at thermal
   equilibrium, the volumetric divisor must stay on the same mass basis as
   ``drho``, the explicit form's truncation in ``drho/rho`` must be bounded, and
   -- the part that decides whether a temperature comparison may be quoted --
   the *comparison legs themselves* must declare whether they carry the channel
   at all.  The census is pinned as a signed ledger below.

Audit:  (B2/B3).
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"


def _read(rel):
    return (SRC / rel).read_text(encoding="utf-8")


def test_the_credit_is_the_mixing_increment_not_the_absolute_enthalpy():
    text = _read("LBM_ax/_chemical.py")
    assert "(T_ts - T_tf) * drho_final" in text, (
        "the gas credit must be the mixing increment (T_s - T_f) drho: the "
        "newborn mass arrives at the SOLID's temperature and the gas already in "
        "the cell sits at T_f, so only the difference costs energy (OpenFOAM's "
        "heatUpGas = cp (T_s - T_f) mdot)."
    )
    assert not re.search(r"T_ts\s*\*\s*drho_final\s*/\s*\(\s*denom", text), (
        "the retired absolute form T_s drho / rho is back: it credits the newborn "
        "gas as if it arrived at 0 K, which does not vanish at equilibrium (27.9 K "
        "of fictitious pore-gas heating on the 736 K leg) and self-accelerates."
    )
    assert "denom = ti.max(self.LBM._rho_phys(i, j), EPS)" in text, (
        "the divisor must be the physical gas density -- the same kg/m3 book the "
        "numerator's drho_final is counted in (audit D3, commit b340dc07)."
    )


def test_the_mixing_increment_conserves_energy_exactly():
    """dT = (T_s - T_f) drho / rho_new  ==>  C rho_new T_new = C rho_old T_f + C drho T_s."""
    cp, rho_old, drho = 1054.0, 0.5, 2.0e-3
    T_f, T_s = 600.0, 750.0
    rho_new = rho_old + drho
    dT = (T_s - T_f) * drho / rho_new
    T_new = T_f + dT

    e_after = cp * rho_new * T_new
    e_before = cp * rho_old * T_f + cp * drho * T_s
    assert e_after == pytest.approx(e_before, rel=1e-14)

    # The retired absolute form does NOT close: it credits drho * T_s on top of a
    # cell that already holds T_f, i.e. it double-counts drho * T_f of energy.
    dT_bad = T_s * drho / rho_new
    e_bad = cp * rho_new * (T_f + dT_bad)
    assert e_bad - e_before == pytest.approx(cp * drho * T_f, rel=1e-12)


def test_the_default_is_on():
    text = _read("LBM_ax/_core.py")
    assert re.search(r"self\._pyro_mass_enthalpy = True", text), (
        "the companion's constructor default must stay ON: with it OFF the "
        "enthalpy carried away by the lost mass is deleted from the system."
    )


def test_the_corpus_share_that_pins_it_off_is_measured():
    """Print (and bound) how many legs opt out -- the leak's scope, not a guess."""
    pinned_off = 0
    ax_legs = 0
    for path in list((ROOT / "configs").rglob("*.yaml")) + list(
        (ROOT / "benchmarks").rglob("*.yaml")
    ):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:  # pragma: no cover - unreadable file is not our subject
            continue
        if re.search(r"^\s*endTime\s*:", text, re.M):
            ax_legs += 1
        if re.search(r"^\s*pyroMassSourceEnthalpy:\s*false\s*$", text, re.M):
            pinned_off += 1
    print(f"\n[birth-enthalpy] legs={ax_legs} pinned_off={pinned_off}")
    assert ax_legs > 100, "the corpus scan lost its denominator -- the gate is blind"
    assert pinned_off > 0, (
        "no leg pins the companion off any more: either the archive was rewritten "
        "or the key was renamed; revisit README B3 either way"
    )
    assert pinned_off < ax_legs, "every leg pins it off -- the default is dead weight"


# ── 4. Physical consistency of the temperature book  ────────────
# User request: "改代码 关于 of 那边做温度修正的地方 我们需要物理一致性检查
# 这样我们才知道我们是否合适把结果说明".  The OF-side temperature correction is
# OpenFOAM's ``heatUpGas`` credit, which our companion reproduces; these legs
# check that our discrete implementation closes the same energy book.

_COMPARISON_FAMILIES = {
    # Families whose legs are quoted against the OpenFOAM ax reference in
    # tests/docs/experiments/ (TGA conversion + probe temperatures).
    "baseline_band": ("benchmarks/park3_ax/baseline_band_2026-10-24", "*.yaml"),
    "conv_879": ("benchmarks/park3_ax/conv_879_2026-10-24", "*.yaml"),
    # The leak family was archived under leak_test_2026-10-24 (dc1e5/1e6 legs were
    # superseded by dc1e7/1e8/6e11/6e12); keep the tag but point at the real corpus.
    "leak_low": ("benchmarks/park3_ax/leak_test_2026-10-24", "*.yaml"),
    "configs_park3": ("configs", "park_macro_ax_m3_T879*.yaml"),
}


def _comparison_census() -> dict[str, list[str]]:
    """tag -> list of legs that PIN the companion OFF (comment-safe parse)."""
    import re as _re

    pat = _re.compile(r"^\s*pyroMassSourceEnthalpy:\s*(\w+)", _re.M)
    out: dict[str, list[str]] = {}
    for tag, (rel, pattern) in _COMPARISON_FAMILIES.items():
        off = []
        for path in sorted((ROOT / rel).glob(pattern)):
            text = path.read_text(encoding="utf-8", errors="replace")
            m = pat.search(text)
            if m and m.group(1).lower() == "false":
                off.append(f"{rel.split('/')[-1]}/{path.name}")
        out[tag] = off
    return out


def test_the_credit_vanishes_at_thermal_equilibrium():
    """``T_s == T_f`` 时必须给零 credit：这正是 MIXING 形式相对旧式 ``T_s drho/rho``
    的唯一判据差别，也是“气体在平衡态自我加热”那条诊断的解析根基。"""
    rho_old, drho, T = 0.5, 2.0e-3, 640.0
    dT_mixing = (T - T) * drho / (rho_old + drho)
    assert dT_mixing == 0.0
    # 旧式在平衡态仍凭空造温：640 K 档一次注入就是 ~2.5 K 的伪加热
    dT_retired = T * drho / (rho_old + drho)
    assert dT_retired > 2.0, (
        "the retired absolute form must still be visibly non-vanishing at "
        "equilibrium; if this bound trips the diagnostic has drifted"
    )


def test_the_volumetric_divisor_keeps_mass_and_energy_in_one_book():
    """``drho`` 记的是「每总体积」的质量，而气体密度是「每气体体积」的量；
    ``fluidCapacityVolumetric`` 打开时容量簿乘 (1-eps)，credit 的分母必须同乘，
    否则同一节里质量和能量走了两本账（ / audit D3 那一类回归）。"""
    text = _read("LBM_ax/_chemical.py")
    credit = text[text.index("if ti.static(self.LBM._fluid_capacity_volumetric)"):]
    head = credit[:600]
    assert "denom = denom * ti.max(1.0 - self.LBM.solid[i, j], EPS)" in head, (
        "the birth-enthalpy divisor lost its (1-eps) factor while the volumetric "
        "capacity book still applies it -- mass and energy now sit in two books"
    )
    assert "/ (denom * self.LBM.TF_v_scale)" in text, (
        "the credit must be normalised by TF_v_scale like every other TF_dS term"
    )


def test_the_explicit_credit_closes_the_energy_book_to_first_order():
    """我们的 credit 是显式一阶式 ``dT = (T_s-T_f) drho / rho_old``；
    精确混合给 ``/(rho_old+drho)``。两者之差与能量闭合余项都要钉住：
    ⇒ 换成精确式时必须同时更新这条腿与报告口径，不能悄悄改。"""
    cp, rho_old, T_f, T_s = 1054.0, 0.5, 600.0, 750.0

    # (a) truncation identity at a magnitude where float cancellation is nil
    drho_big = 2.0e-3
    dT_code = (T_s - T_f) * drho_big / rho_old
    dT_exact = (T_s - T_f) * drho_big / (rho_old + drho_big)
    rel_trunc = (dT_code - dT_exact) / dT_exact
    assert rel_trunc == pytest.approx(drho_big / rho_old, rel=1e-8), (
        "the explicit form is no longer first order in drho/rho_old"
    )

    # (b) energy closure at the per-cell injection magnitude of the 879 K legs
    drho = 1.0e-6
    eps = 0.4                          # 孔隙率：气体体积簿 = (1-eps) * 总体积
    m_gas = rho_old * (1.0 - eps)
    e_before = cp * m_gas * T_f + cp * drho * T_s
    e_after = cp * (m_gas + drho) * (T_f + (T_s - T_f) * drho / m_gas)
    rel_residual = (e_after - e_before) / e_before
    # first-order closure ⇒ the residual is O((T_s-T_f) drho^2 / m_gas^2)
    assert abs(rel_residual) < 5.0e-5, (
        "the first-order credit no longer closes the gas energy book at the "
        f"per-step injection magnitude of the comparison legs ({rel_residual:.2e})"
    )


def test_the_tga_comparison_legs_pin_the_companion_off_a_signed_ledger():
    """**这是「能不能把温度结果拿出来讲」的签署行。**

    与 OpenFOAM ax 参考做温度对比的腿（六温度 baseline_band、conv_879 加密族、
    leak_low 族）目前**全部**把生焓伴生项钉成 OFF：按本文件开头的审计，OFF 时
    那部分焓「既不给气相也不报告，直接从系统里删掉」（736 K 格实测 -4.2e5 W/m3
    芯部、-4.1e6 W/m3 壳层）。OpenFOAM 侧则用 ``heatUpGas`` 把它记进气相账。
    ⇒ 我们的温度曲线与 OF 不是同一本账，任何“温度差”结论都必须先声明这一点。

    这条门把现状签成 ledger：谁翻 key（把某个对比腿改成 ON）就必须同时更新这里
    与报告的温度比较口径，而不是让一个静默的配置差异替我们“解释”残差。
    """
    census = _comparison_census()
    total = sum(len(v) for v in census.values())
    for tag, (rel, pattern) in _COMPARISON_FAMILIES.items():
        files = sorted((ROOT / rel).glob(pattern))
        assert files, f"{tag}: no legs found under {rel}/{pattern} -- gate is blind"
        print(f"[birth-enthalpy][{tag}] legs={len(files)} pinned_off={len(census[tag])}")
        for name in census[tag]:
            print(f"    pinned_off: {name}")

    expected_off = {
        "baseline_band": [
            f"baseline_band_2026-10-24/ax_T{T}_baseline_band.yaml"
            for T in (633, 688, 736, 783, 831, 879)
        ],
        "conv_879": [
            "conv_879_2026-10-24/ax_T879_conv_coarse.yaml",
            "conv_879_2026-10-24/ax_T879_conv_dt_only.yaml",
            "conv_879_2026-10-24/ax_T879_conv_fine.yaml",
        ],
        "leak_low": [
            "leak_test_2026-10-24/ax_T879_leak_dc1e7.yaml",
            "leak_test_2026-10-24/ax_T879_leak_dc1e8.yaml",
            "leak_test_2026-10-24/ax_T879_leak_dc6e11.yaml",
            "leak_test_2026-10-24/ax_T879_leak_dc6e12.yaml",
        ],
        "configs_park3": [
            "configs/park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml"
        ],
    }
    assert census == expected_off, (
        "the birth-enthalpy state of the TGA comparison legs moved away from the "
        "signed ledger -- update this ledger AND the temperature-comparison "
        f"statement in tests/docs/experiments/park_macro_tga_scan_2026-10-25.md; "
        f"measured={census}"
    )
    # teeth: the ledger must describe real legs, not an empty dict
    assert total == 14, f"ledger covers {total} legs, expected 14 (6+3+4+1)"
