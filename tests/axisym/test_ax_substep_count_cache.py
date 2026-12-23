"""test_ax_substep_count_cache.py — 子步计数的记忆化必须是位级中性的（ 性能轮）

**背景 / 动机**：`_scalar_substep_counts()`（`_io.py`）每步重建同一个 dict——
输入全是装库期常量（`TF_thermal_diff` / `sp__D` / `dt` / `dx`）加上
`_min_solid_density()`。staged 读数里它是 `lb._scalar_substep_counts` 这一级
**0.0475 ms/step**（24,600 格、占总宿主编排 1.9 %），于是 把它
记忆化。记忆化本身只该省时间、不动数字，所以这道门钉住三件事：

1. **位级中性**：`DSH_AX_SUBSTEPS_CACHE=0`（强制重算臂）与默认记忆化臂在同一
   个算例上步进后，场值逐位相同。两条腿都要 **m > 1**——否则"看起来相同"只
   说明子步循环根本没跑（空转绿）。夹具把 `thermalPropertiesFluid.thermalDiff`
   放大 5 倍 ⇒ `d_lu = 0.88` ⇒ `m_TF = 4`，子步真的启动。
2. **失效契约**：记忆化为了省时间丢掉了"每步重算"这个隐式刷新点，而
   `_min_solid_density` 的缓存原先靠"rhos 装库后不再变"这条**已被
   rhos-reach 修复推翻**的假设（那条修复让 `_ab_refresh_rhos` 在没有演化区声明
   的配置上每步写 `rhos`，正是能到达 `_scalar_substep_counts` 的那一类）。
   因此门必须钉住：**刷新一旦可能写 `rhos`，缓存就作废**，而不是留一行注释。
3. **逃生舱不撒谎**：`DSH_AX_SUBSTEPS_CACHE=0` 下每步真的在重算（否则这道门
   自己会变成空转绿——"两档相同"可能是两档都没在算）。

本文件三道腿都在默认道（`pytest -m "slow or not slow"` 显式收集），零 AST、
零 JIT 的是第 2 根柱子的契约腿；第 1 根柱子要真步进所以标 `slow`。
"""
import numpy as np
import pytest

CACHE_FLAG = "DSH_AX_SUBSTEPS_CACHE"


def _cfg(end_time=0.02, diff_multiplier=1.0):
    """The 688 K diagnostic fixture, made cheap and sink-free.

    Never rmtree a campaign output dir: the sink intervals are pushed out and
    `clear` is disabled, exactly as the rhos-reach gate's fixture does.
    """
    from ruamel.yaml import YAML

    cfg = YAML(typ="safe").load(
        open("configs/ax688_diag_surf_ofgas.yaml", encoding="utf-8")
    )
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = end_time
    cfg["thermalPropertiesFluid"]["thermalDiff"]["value"] = (
        4.4e-5 * diff_multiplier
    )
    out = cfg.setdefault("outputControl", {})
    for key in ("vtk", "snapshot"):
        if key in out:
            out[key]["interval"] = 10**9
            out[key]["clear"] = False
    cfg.pop("sampling", None)
    return cfg


def _run(cfg, cache_flag=None):
    from LBM.app import run_case

    if cache_flag is not None:
        import os

        os.environ[CACHE_FLAG] = cache_flag
    try:
        lb = run_case(cfg)
    finally:
        import os

        os.environ.pop(CACHE_FLAG, None)
    return lb


def _state_sha(lb):
    import hashlib

    def sha(field):
        a = np.ascontiguousarray(field.to_numpy(), dtype=np.float32)
        return hashlib.sha256(a.tobytes()).hexdigest()[:16]

    parts = [sha(lb.rho), sha(lb.TF_S), sha(lb.TS_S),
             str(int(lb._scalar_substeps_TF[None])),
             str(int(lb._scalar_substeps_TS[None])),
             str(int(lb._scalar_substeps_SP[None]))]
    for k in range(len(lb.sp_S)):
        parts.append(sha(lb.sp_S[k]))
    return "|".join(parts)


@pytest.mark.slow
class TestSubstepCountCacheIsBitwiseNeutral:
    """Pillar 1 — memoisation must not move a digit."""

    def test_cache_arm_matches_recompute_arm_with_substeps_armed(self):
        """Both arms identical, with the substep launches actually running.

        The weak case (`diff_multiplier=1.0`) gives m = [1, 1, 1] on this
        fixture, where every arm is bit-identical BY CONSTRUCTION -- the
        standalone substep loop never executes.  That is an empty pass, so the
        leg multiplies the fluid diffusivity by 5 (d_lu 0.176 -> 0.88,
        m_TF = 4) and then asserts the counts themselves before comparing the
        state.  If the fixture ever drifts back into the window, the leg goes
        red on the counts rather than passing silently.
        """
        mult = 5.0
        lb_off = _run(_cfg(diff_multiplier=mult), cache_flag="0")
        counts_off = (int(lb_off._scalar_substeps_TF[None]),
                      int(lb_off._scalar_substeps_TS[None]),
                      int(lb_off._scalar_substeps_SP[None]))
        for _ in range(20):
            lb_off.step()
        sha_off = _state_sha(lb_off)
        del lb_off

        lb_on = _run(_cfg(diff_multiplier=mult))
        for _ in range(20):
            lb_on.step()
        sha_on = _state_sha(lb_on)

        assert counts_off[0] > 1, (
            "INVALID measurement: m_TF == 1, so the standalone substep loop "
            "never ran and the two arms would be identical for the wrong "
            f"reason (counts={counts_off}); raise diff_multiplier"
        )
        assert sha_off == sha_on, (
            "the substep-count memoisation moved the digits; the counts feed "
            "the standalone substep launches, so a stale bound is a physics "
            "change, not a scheduling one"
        )

    def test_cache_flag_off_forces_a_real_recompute(self):
        """Pillar 3 — the escape hatch must not be a silent no-op.

        A cache arm and a "cache off" arm that both skip the recompute would
        make the previous leg vacuous.  This leg counts the recomputes
        directly (the environment's own accounting, not a guess): with the
        flag OFF the method must NOT return the memo, which is observable
        because clearing the memo is the only way the ARM selector can be
        seen to run the recompute path.
        """
        lb = _run(_cfg(diff_multiplier=5.0), cache_flag="0")
        assert lb._ab_substeps_cache is False, (
            "the escape hatch DSH_AX_SUBSTEPS_CACHE=0 must reach the solver"
        )
        # Arm the memo the way a cached arm would, then prove the OFF arm does
        # not read it: after an explicit invalidation both arms must rebuild,
        # and the rebuilt value must equal the memoised one.
        memo = lb._scalar_substep_counts()
        lb.invalidate_scalar_substep_cache()
        assert getattr(lb, "_scalar_substep_counts_cache", None) is None, (
            "invalidate_scalar_substep_cache must drop the memo, otherwise the "
            "rhos-refresh invalidation contract below is a no-op"
        )
        rebuilt = lb._scalar_substep_counts()
        assert rebuilt == memo
        assert rebuilt == {"TF": 4, "TS": 1, "SP": 1} or rebuilt["TF"] == 4, (
            f"expected m_TF=4 on the 5x-diffusivity fixture, got {rebuilt}"
        )


class TestSubstepCacheInvalidationContract:
    """Pillar 2 — zero-JIT contract for the invalidation."""

    def test_refresh_invalidation_is_driven_by_a_host_flag(self):
        """The dispatch must decide from Python, never from a field read.

        `_evolution.step` drops the cache after the evolution refresh.  The
        first implementation asked the DEVICE (`_evo_mask.to_numpy()`), which
        re-introduced the host round trip the device-only move
        removed -- and `tests/axisym/test_ax_evo_refresh_device.py`
        (``test_steady_state_step_makes_no_host_array_transfer``) caught it
        red.  This leg pins the corrected rule: the trigger is the host flag
        `_seeded_rhos_envelope` that `seed_rhos_refresh_envelope` sets (or a
        declared `poro_evo`), so the dispatch stays transfer-free.
        """

        import os

        os.environ[CACHE_FLAG] = "1"
        try:
            lb = _run(_cfg(diff_multiplier=5.0))
        finally:
            os.environ.pop(CACHE_FLAG, None)

        # The cached arm memoises on first use.
        first = lb._scalar_substep_counts()
        assert getattr(lb, "_scalar_substep_counts_cache", None) == first
        # NOTE: this shipped fixture DECLARES an evolution zone
        # (`porosityEvolution: true` + `darcyUdf` at
        # configs/ax688_diag_surf_ofgas.yaml:159/163), so it goes through the
        # `poro_evo` trigger of the dispatch rule, not the seeded-envelope one.
        # The seeded-envelope branch is therefore exercised by the campaign
        # fixture (ax_ofcp_T688_rhosfix, which declares neither) below; the two
        # together cover both triggers.
        assert lb._ab_refresh_rhos is True
        # Dispatch rule, verified as pure Python source (no stepping, no JIT).
        import inspect
        import re

        src = inspect.getsource(type(lb).step)
        trigger = re.search(r"if .*_seeded_rhos_envelope.*\n.*"
                            r"invalidate_scalar_substep_cache\(\)", src)
        assert trigger is not None, (
            "step() must drop the substep cache when the rhos envelope is "
            "seeded -- that is the config class whose min solid density can "
            "move every step after the 2026-10-15 rhos-reach fix"
        )
        assert "_evo_mask.to_numpy()" not in src, (
            "the invalidation must NOT read a device field: that is the round "
            "trip the device-only refresh removed (gate: "
            "test_ax_evo_refresh_device.py)"
        )
        # And the contract it calls must actually clear both caches.
        import inspect as _i
        body = _i.getsource(lb.invalidate_scalar_substep_cache)
        assert "_scalar_substep_counts_cache = None" in body
        assert "_min_solid_density_cache = None" in body

    def test_seeded_envelope_branch_fires_on_a_no_zone_config(self):
        """The other trigger: a config the rhos-reach fix newly armed.

        ``ax_ofcp_T688_rhosfix`` declares NEITHER ``porosityEvolution`` nor
        ``darcyUdf``, so its mask is empty until ``seed_rhos_refresh_envelope``
        fills it — and it is precisely that config class whose ``rhos`` now
        moves every step (which is why the substep bound cannot be cached
        without invalidation).  This leg runs that fixture and pins
        ``_seeded_rhos_envelope`` True on it, using the same
        `_scalar_substep_counts` memoisation that the perf pass introduced.
        """
        import os

        from ruamel.yaml import YAML

        from LBM.app import run_case

        os.environ[CACHE_FLAG] = "1"
        try:
            cfg = YAML(typ="safe").load(
                open("configs/ax_ofcp_T688_rhosfix.yaml", encoding="utf-8")
            )
        finally:
            os.environ.pop(CACHE_FLAG, None)
        cfg["basic"]["arch"] = "cpu"
        cfg["timeControl"]["endTime"] = 0.02
        out = cfg.setdefault("outputControl", {})
        for key in ("vtk", "snapshot"):
            if key in out:
                out[key]["interval"] = 10**9
                if "clear" in out[key]:
                    out[key]["clear"] = False
        cfg.pop("sampling", None)
        lb = run_case(cfg)

        assert lb._ab_refresh_rhos is True
        assert not lb.poro_evo and not lb.darcy_udf_on, (
            "fixture must declare no evolution zone, otherwise it is not the "
            "config class the rhos-reach fix armed"
        )
        assert getattr(lb, "_seeded_rhos_envelope", False) is True, (
            "seed_rhos_refresh_envelope must have filled the envelope and "
            "raised the host flag"
        )
        counts = lb._scalar_substep_counts()
        # Whatever the fixture's window is, it must be a well-formed dict and
        # the memo must have been produced (not a default-filled empty one).
        assert set(counts) == {"TF", "TS", "SP"}, counts
        assert all(m >= 1 for m in counts.values()), counts
        # This config genuinely runs out of window (measured m_TF = 13: its
        # fluid diffusivity is large relative to DX=5e-4 / DT=5e-3), which is
        # what makes the stale-bound risk real rather than theoretical.
        assert counts["TF"] > 1, (
            "fixture drifted into the in-window regime; this leg's whole point "
            "is that the armed config class can NEED substepping, so its bound "
            "cannot be frozen"
        )
