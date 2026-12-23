"""test_ax_rhos_refresh_reach.py — `rhos` 刷新必须到达「没声明演化区」的腿（ 登记项 §7.1）

**要守的是什么**：`_ab_refresh_rhos`（env `DSH_AX_REFRESH_RHOS`，默认 ON）声称让
`rhos` 跟随固相 FIX 账本 `Σ(solid FIX)`。核内那一行写在 `if env:` 里，而
`env = _evo_mask > 0`；`_evo_mask` **只**由 `set_porosity_evolution` /
`set_darcy_udf` 写，也就是只在配置声明了 `porosityEvolution` / `darcyUdf`
（`app.py:1156` / `:1172`）时才非零。`ax_ofcp_T688_*` 全家族两个键都没有
⇒ 刷新每步都在跑却什么都不写，三本固相侧热账（LTNE 交换 / 反应热 / 出生焓）
除的仍是初值：t=1201 s 实测 `rhos/Σ(solid FIX)` = 4.01…4.56（定义上应为 1.0）。

**本门先于修复存在**：字段上的这条判据在修复前为红（活体探针读数
`_evo_mask>0 cells = 0`、`rhos moved: False`、`Sum fell by 1.42857`）。

判据三根柱子（按仓规「活性腿」）：
  1. **活性腿**：敲掉 30 % 固相 FIX 物种后步进 ⇒ `rhos` 必须**跟着动**。
     「不动的场」是本缺陷本身，所以「没动」必须红；同时打印/断言固相和**确实**
     掉了，否则「rhos 没动」是空转绿。
  2. **口径腿**（免 JIT）：有演化区声明时，多区 `mask` 的并集语义**不得**被这条
     默认包络吃掉——`set_porosity_evolution` 传的 per-zone `mask` 仍是权威。
  3. **默认腿**：`DSH_AX_REFRESH_RHOS=0` 时**不得**凭空长出包络（逃生舱保持惰性），
     否则这条 flag 就成了「不改物理」的谎称。

⛔ 本门与 `tests/axisym/test_ax_evo_refresh_device.py` 的 oracle 腿**同族但不重叠**：
那条腿的夹具**显式声明**了 `porosityEvolution` + `darcyUdf`（`_base_cfg`），
所以它的 `_evo_mask` 从来不为空 ⇒ 它**结构上覆盖不到**这条 reach limit（该文件
在 的报告里被点名，见 §5「该 oracle 的 else 分支按 poro_evo 门 rhos」）。
"""

import numpy as np
import pytest
from ruamel.yaml import YAML

CAMPAIGN_CFG = "configs/ax_ofcp_T688_rhosfix.yaml"


def _cfg(path=CAMPAIGN_CFG, end_time=0.02, drop_keys=True):
    """The campaign fixture, made cheap.  Never rmtree a campaign output dir."""
    cfg = YAML(typ="safe").load(open(path, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = end_time
    out = cfg.setdefault("outputControl", {})
    for key in ("vtk", "snapshot"):
        if key in out:
            out[key]["interval"] = 10**9
            if "clear" in out[key]:
                out[key]["clear"] = False
    if drop_keys:
        cfg.pop("sampling", None)
    return cfg


def _solid_fix_indices(lb):
    """FIX-species indices whose species is tagged ``is_solid`` (the kernel's loop)."""
    idx, fix_k = [], 0
    for sp in lb.species_objs:
        if sp.FIX:
            if getattr(sp, "is_solid", False):
                idx.append(fix_k)
            fix_k += 1
    return idx


def _rho_sol(lb, idx):
    total = None
    for k in idx:
        a = lb.sp_FIX_S[k].to_numpy()
        total = a if total is None else total + a
    return total


def _run(cfg):
    from LBM.app import run_case

    lb = run_case(cfg)
    return lb, (
        lb.solid.to_numpy(),
        lb.rhos.to_numpy(),
        lb._evo_mask.to_numpy(),
    )


@pytest.mark.slow
class TestRhosRefreshReachesNoEvolutionZoneConfig:
    """Pillar 1 — liveness.  The campaign leg declares NEITHER key."""

    def test_refresh_reaches_a_config_with_no_evolution_zone(self):
        cfg = _cfg()
        # The reach limit's precondition, asserted rather than assumed: this
        # family declares neither key, so no setter ever populates _evo_mask.
        part = cfg["initialCondition"]["solid"]["particle"]
        assert not part.get("porosityEvolution"), "fixture drifted: poro_evo now set"
        assert not part.get("darcyUdf"), "fixture drifted: darcyUdf now set"

        lb, _ = _run(cfg)
        assert lb._ab_refresh_rhos is True
        assert not lb.poro_evo and not lb.darcy_udf_on

        solid = lb.solid.to_numpy()
        env = solid > 0
        assert env.any(), "fixture must have a solid envelope to convert"
        idx = _solid_fix_indices(lb)
        assert idx, "fixture has no is_solid FIX species"

        rhos0 = lb.rhos.to_numpy().copy()
        s0 = _rho_sol(lb, idx)
        # rhos/Sum == 1 at t=0: the seed and the FIX book agree by construction.
        np.testing.assert_allclose(
            np.median(rhos0[env] / np.maximum(s0[env], 1e-30)), 1.0, rtol=1e-5
        )

        a = lb.sp_FIX_S[idx[0]].to_numpy()
        a[env] *= 0.7  # inject a conversion
        lb.sp_FIX_S[idx[0]].from_numpy(a.astype(np.float32))
        for _ in range(2):
            lb.step()

        rhos2 = lb.rhos.to_numpy()
        s2 = _rho_sol(lb, idx)
        fell = float(np.median(s0[env] / np.maximum(s2[env], 1e-30)))
        assert fell > 1.0 + 1e-6, (
            "INVALID measurement: the solid-FIX sum did not fall, so "
            "'rhos did not move' would be vacuous"
        )
        assert not np.array_equal(rhos0, rhos2), (
            "the rhos refresh does NOT reach a config that declares no "
            "evolution zone: _evo_mask stays empty, rhos stays frozen while the "
            "solid burns down, and the three solid-side heat books keep dividing "
            "by the initial value"
        )
        # The write must equal the FIX book, not merely move.
        np.testing.assert_allclose(rhos2[env], s2[env], rtol=1e-5)


class TestRhosRefreshMaskSourceContract:
    """Pillars 2 and 3 — zero-JIT scoping contracts."""

    def test_declared_evolution_zone_mask_still_wins(self):
        """A per-zone ``mask`` handed to the setter stays authoritative.

        The fallback envelope must only fill a mask that NO setter populated;
        if it OR-ed over a declared zone it would rewrite wall/plug cells that
        carry no wood — the exact defect ``_evo_mask`` was introduced to prevent
        (see ``_evolution_udf._evo_take_mask``).

        Tested at the SETTER level with an explicitly restricted zone, because
        the shipped fixtures declare ``zone: None`` (whole envelope) and so
        cannot tell "declared subset" from "the fallback envelope" — the first
        version of this leg asserted ``mask != solid`` and was red on an
        UNFIXED tree for the boring reason that the declared zone legitimately
        covers every solid cell (measured: 1006 == 1006).  A second version
        called the setter a second time on a loaded solver and was red for a
        different boring reason: ``_evo_mask`` OR-ACCUMULATES across setter
        calls (by design, for multi-zone cases), so the loader's full envelope
        was still in the mask (1006 -> 1556).  Both were defects of the
        CRITERION, not of the code; the leg below therefore clears the mask
        first so the restricted zone is the only contributor.
        """
        from LBM.app import run_case

        cfg = _cfg("configs/park_macro_ax_m3_688_zukrad_sep.yaml", end_time=0.001)
        part = cfg["initialCondition"]["solid"]["particle"]
        part["porosityEvolution"] = True
        lb = run_case(cfg)

        solid = lb.solid.to_numpy() > 0
        n_solid = int(solid.sum())
        assert n_solid > 2, "fixture needs a solid envelope"
        # Restrict the zone to a proper subset of the envelope, as a multi-zone
        # case (thin biomass layer + wall + plugs) would.  Clear the loader's
        # whole-envelope mask first so this zone is the only contributor.
        rows = np.where(solid.any(axis=1))[0]
        keep = np.zeros_like(solid)
        keep[rows[0], :] = True
        lb._evo_mask.from_numpy(np.zeros_like(lb._evo_mask.to_numpy()))
        assert not (lb._evo_mask.to_numpy() > 0).any()

        lb.set_porosity_evolution(1050.0, mask=keep)
        mask = lb._evo_mask.to_numpy() > 0
        assert mask.any()
        np.testing.assert_array_equal(mask, keep)
        assert int(mask.sum()) < n_solid, (
            "a RESTRICTED zone must stay restricted; the no-zone fallback "
            "envelope has swallowed a DECLARED evolution zone's own mask — "
            "multi-zone scoping is broken"
        )

    @pytest.mark.parametrize("flag", ["0", "1"])
    def test_mask_source_follows_the_flag(self, flag, monkeypatch):
        """`DSH_AX_REFRESH_RHOS=0` must NOT grow an envelope (escape hatch)."""
        from LBM.app import run_case

        monkeypatch.setenv("DSH_AX_REFRESH_RHOS", flag)
        cfg = _cfg()
        lb = run_case(cfg)
        n_mask = int((lb._evo_mask.to_numpy() > 0).sum())
        assert lb._ab_refresh_rhos == (flag == "1")
        if flag == "0":
            assert n_mask == 0, (
                "the escape hatch still populates the mask — turning the flag "
                "off would no longer be behaviourally inert"
            )
        else:
            assert n_mask > 0, (
                "the fix must give the campaign legs a mask source; with the "
                "flag ON the refresh still cannot write rhos there"
            )

    def test_no_solid_specie_means_no_specie_to_sum(self):
        """The third guard's CONTRACT — and an honest note that it is
        future-proofing, not a live fix.

        ``refresh_evolution_fields`` writes ``self.rhos[i, j] = rho_sol`` where
        ``rho_sol`` sums ``sp_fix_is_solid[k]``.  A porous-solid case with no
        ``type: solid`` specie has ``rho_sol == 0``, so arming the envelope
        there would write ``rhos = 0`` inside the solid.

        **Measured caveat, deliberately NOT hidden :** no shipped ax
        config can currently demonstrate the harm, so this leg is NOT offered
        as "the guard fixed a live bug".  The census
        (``scripts/experiments/ax_rhos_refresh_reach_census.py``) finds 11
        configs with porous solid and no solid specie; of those, 9 are
        ``temperature: false`` on ax, where ``common/_shared_io.add_rho_solid``
        returns early so ``rhos`` is **already 0** and the refresh writes 0
        over 0 -- measured byte-identical with and without the mask armed.  The
        2 thermal ones are 3D (``axisym`` false/None), where this ax-only
        method is not called at all.  => The guard's value is that the NEXT
        config in that shape (thermal + porous + no solid specie) is refused
        instead of silently zeroing a heat-capacity denominator; there is no
        shipped leg whose digits it protects today.

        What this leg therefore pins is the CONTRACT, which is observable
        without relying on any outcome: with nothing to sum, the method
        refuses, and the solver's own ``sp_fix_is_solid`` is the evidence.
        """
        from LBM.app import run_case

        cfg = _cfg("configs/vv_sphere_flow_solid.yaml", end_time=4e-5)  # 4 steps
        lb = run_case(cfg)
        assert not any(lb.sp_fix_is_solid), (
            "fixture must have no is_solid FIX species to sum"
        )
        assert lb.seed_rhos_refresh_envelope() is False, (
            "the guard must refuse to arm the envelope where there is no solid "
            "specie to sum -- the refresh would write rhos = 0"
        )
        assert not (lb._evo_mask.to_numpy() > 0).any()
        for _ in range(2):
            lb.step()
        assert np.isfinite(lb.rhos.to_numpy()).all()
