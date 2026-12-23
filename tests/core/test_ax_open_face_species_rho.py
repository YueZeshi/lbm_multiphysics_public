"""F3 门：ax 的 directed-open z 面入流槽物种补偿必须带 rho 因子。

被测量：`src/LBM/LBM_ax/_step_sources.py` 里四处（z-max/z-min × 主分支/轴行）
`phi += rho * self.LBM.w5[q] * ( ... sp_S ... )`。

量纲：`phi` 是 kg/m³（物种体积浓度），`sp_S` 是质量分数 Y，参考实现
`_open_z_scalar_missing` 写的是 `r*w_q*phi*factor`（phi 也是 kg/m³）。所以补偿项必须是
`rho*w_q*Y*factor`；少了 rho 就是"按质量分数当浓度"注入。

有牙：源里只要出现不带 rho 的 `phi += self.LBM.w5[<q>] * (`，本门即红。
"""

from __future__ import annotations

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src/LBM/LBM_ax/_step_sources.py"

pytestmark = [pytest.mark.flow, pytest.mark.regression]

ARMED = ("phi += rho * self.LBM.w5[4] * (", "phi += rho * self.LBM.w5[2] * (")
BARE = ("phi += self.LBM.w5[4] * (", "phi += self.LBM.w5[2] * (")


def test_four_open_face_species_slots_carry_rho() -> None:
    text = SRC.read_text(encoding="utf-8")
    assert len(text) > 10_000, "source census read nothing"

    for armed in ARMED:
        assert text.count(armed) == 2, (
            f"expected 2 sites of {armed!r} (z-max + z-min, main + axis branch), "
            f"found {text.count(armed)}"
        )

    for bare in BARE:
        assert text.count(bare) == 0, (
            f"un-scaled open-face compensation still present: {bare!r} — phi is kg/m3 "
            f"but sp_S is a mass fraction, so the injected slot must carry rho"
        )


def test_reference_closure_writes_concentration_not_fraction() -> None:
    """The sibling closure this one mirrors must still multiply by r (kg/m3 basis).

    If `_open_z_scalar_missing` ever changes to a per-mass basis, this gate's
    premise dies and it must be re-derived rather than silently kept green.
    """
    text = SRC.read_text(encoding="utf-8")
    marker = "r * self.LBM.w5[q_miss] * phi * self._open_z_face_factor(e_z, u)"
    assert marker in text, "reference closure changed: re-derive the rho-factor premise"
