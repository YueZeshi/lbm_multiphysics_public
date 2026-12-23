"""test_ax_evo_refresh_device.py — 转化驱动场刷新是 device-only（）。

**为什么这个文件被重写**：宿主 numpy 的刷新路径在 被删除
（生产网格 5.21 ms/步 = 55.8 %，14 次数组往返，代价是逐位相同的结果；
）。原来那条门是「numpy 后端 vs
kernel 后端逐位一致」——**被比较的一边被删掉之后，这条门就变成自己比自己**：
读数照样是绿的，但已经没有牙了。所以判据换成了三根不会随实现消失的柱子：

  1. **oracle 门（逐位）**：oracle 是**测试内重写的 numpy 实现**，按 device
     核的语句顺序、同样的 f32 运算。它不复用任何产品代码路径——删掉产品
     路径不会让这条门失明。
  2. **零往返门（可迁移）**：稳态步进期间 to_numpy/from_numpy 计数必须为 0。
     这条门与物理无关、与 oracle 无关，且**可以原样搬去 2D/3D**。
  3. **负向门**：宿主刷新入口不存在；未知 backend 仍被显式拒绝。

另留三条行为门：X=0 逐位回 loader 种子、包络外不写、refreshInterval 节流。
"""

import numpy as np
import pytest
from ruamel.yaml import YAML

EPS = 1e-12  # mirrors LBM.util.constant.EPS without importing the solver


def _base_cfg():
    cfg = YAML(typ="safe").load(
        open("configs/park_macro_ax_m3_688_zukrad_sep.yaml", encoding="utf-8")
    )
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = 0.001  # 1 步
    out = cfg.setdefault("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 10**9
        out["vtk"]["clear"] = False  # 不得 rmtree 归档腿的输出目录
    if "snapshot" in out:
        out["snapshot"]["interval"] = 10**9
    cfg.pop("sampling", None)
    part = cfg["initialCondition"]["solid"]["particle"]
    part["porosityEvolution"] = True
    part["darcyUdf"] = "1/((1-X)/2.5e6 + X/1.25e4)"
    return cfg


def _moved_cfg():
    """Fixture that makes the refresh do real work, deterministically.

    Why not "just wait for the chemistry": in this fixture wood, intermediate
    and char are ALL tagged ``is_solid``, so the closed reaction chain
    conserves the solid-phase mass and ``solid = rho_sol/rho_matrix`` is
    *legitimately* static — 30 steps at the production rate constants leave
    solid / rhos / coefDarcy bitwise identical to step 1 (measured).  A bitwise
    oracle comparison on a frozen field is a vacuous green, and that is exactly
    what the pre- gate was doing (it froze the chemistry outright, so it
    only ever proved the X=0 branch).

    So the conversion is *injected* instead of waited for: freeze the reactions
    (nothing perturbs the FIX densities during the measured step) and knock a
    slice off one is_solid FIX species by hand.  Then one step drives the whole
    refresh (solid down -> X up -> Darcy up) with nothing else moving.
    """
    cfg = _base_cfg()
    cfg["chemicalProperties"]["reactions"] = []
    return cfg


def _knock_conversion(lb, frac=0.7):
    """Remove ``1 - frac`` of one is_solid FIX species inside the envelope."""
    mask = lb._evo_mask.to_numpy() > 0
    assert mask.any(), "fixture must have an evolution envelope"
    fix_k = 0
    for sp in lb.species_objs:
        if sp.FIX:
            if getattr(sp, "is_solid", False):
                f = lb.sp_FIX_S[fix_k]
                a = f.to_numpy()
                a[mask] *= frac
                f.from_numpy(a.astype(np.float32))
                return
            fix_k += 1
    raise AssertionError("no is_solid FIX species to convert")


def _run(cfg):
    from LBM.app import run_case

    lb = run_case(cfg)
    # Snapshot INSIDE this run's taichi lifetime — the next run_case re-inits
    # the runtime and destroys these fields.
    return lb, (
        lb.solid.to_numpy(),
        lb.rhos.to_numpy(),
        lb.coefDarcy.to_numpy(),
    )


def _rho_sol(lb):
    """Σ is_solid FIX species density (the kernel's ti.static loop, in numpy)."""
    rho_sol = None
    fix_k = 0
    for sp in lb.species_objs:
        if sp.FIX:
            if getattr(sp, "is_solid", False):
                term = lb.sp_FIX_S[fix_k].to_numpy()
                rho_sol = term if rho_sol is None else rho_sol + term
            fix_k += 1
    assert rho_sol is not None, "fixture has no is_solid FIX species"
    return rho_sol


def _oracle(lb, rho_sol, solid, rhos, coef_darcy, rho_matrix, solid0, mask):
    """Recompute the refresh in numpy, in the device kernel's statement order.

    poro_evo first (solid + rhos), THEN darcy on the UPDATED solid — that
    ordering is load-bearing; reading the pre-update solid silently lags the
    physics by one sub-step.  float32 throughout, matching the kernel.
    """
    if lb.poro_evo:
        out_solid = np.where(
            mask, np.minimum(rho_sol / np.maximum(rho_matrix, EPS), 1.0), solid
        ).astype(np.float32)
        out_rhos = np.where(mask, rho_sol, rhos).astype(np.float32)
    else:
        out_solid, out_rhos = solid, rhos
    if lb.darcy_udf_on:
        X = np.clip(
            1.0 - out_solid / np.maximum(solid0, EPS), 0.0, 1.0
        ).astype(np.float32)
        dc_si = lb.TS_darcy_udf_np(X, np.maximum(1.0 - out_solid, EPS))
        out_dc = np.where(
            mask, (dc_si * lb.dx**2).astype(np.float32), coef_darcy
        ).astype(np.float32)
    else:
        out_dc = coef_darcy
    return {"solid": out_solid, "rhos": out_rhos, "coefDarcy": out_dc}


# ── 门 1：逐位 oracle（oracle 住在测试里） ──────────────────────────────────
def test_device_refresh_matches_numpy_oracle():
    """device 刷新 vs 测试内 numpy oracle:逐位，**在真正发生转化的状态上**。"""
    from LBM.app import run_case

    lb = run_case(_moved_cfg())          # 1 step: seed + first refresh
    _knock_conversion(lb)                # inject a conversion
    lb.step()                             # the refresh now has real work
    solid, rhos, dc = lb.solid.to_numpy(), lb.rhos.to_numpy(), lb.coefDarcy.to_numpy()

    mask = lb._evo_mask.to_numpy() > 0
    assert mask.any(), "fixture must have an evolution envelope"
    exp = _oracle(lb, _rho_sol(lb), solid, rhos, dc,
                  lb.rho_matrix.to_numpy(), lb.solid0.to_numpy(), mask)
    # solid / rhos: pure arithmetic on f32 fields -> bitwise.
    for name, got in (("solid", solid), ("rhos", rhos)):
        np.testing.assert_array_equal(
            got, exp[name], err_msg=f"{name} differs from the numpy oracle"
        )
    # coefDarcy: the UDF is evaluated by the f32 ti.func on device and by the
    # float64 numpy twin here, so the last bit can differ.  Measured on this
    # fixture: 1 ulp (rel ~9e-8) once X != 0.  NOTE: the pre- gate
    # claimed BITWISE equality of the two backends — that claim only ever held
    # on the X=0 branch, where the formula degenerates to an exact constant.
    # Do not tighten this to bitwise without also making the UDF evaluation
    # precision-identical on both sides.
    # spacing must be taken in the FIELD's precision (f32): casting to f64
    # first would shrink the tolerance by ~9 orders of magnitude.
    tol = np.spacing(np.abs(dc[mask])).astype(np.float64)
    got_dc = dc[mask].astype(np.float64)
    want_dc = exp["coefDarcy"][mask].astype(np.float64)
    assert np.all(np.abs(got_dc - want_dc) <= tol), (
        f"coefDarcy off by more than 1 ulp: max rel "
        f"{float(np.max(np.abs(got_dc - want_dc) / np.abs(want_dc))):.3e}"
    )


def test_oracle_has_teeth():
    """活性腿：这条门必须**读到东西**，并且**能拒绝一个错的刷新**。

    (a) 读到了东西：刷新后的场必须离开 solid0（= loader 种子固相分数），
        否则上面那条逐位比较是在拿自己比自己——冻结场上的绿。
    (b) 能拒绝：人为滞后一步（darcy 用「刷新前」的 solid）必须被 oracle 判负。
    """
    from LBM.app import run_case

    lb = run_case(_moved_cfg())
    _knock_conversion(lb)
    lb.step()
    solid, rhos, dc = lb.solid.to_numpy(), lb.rhos.to_numpy(), lb.coefDarcy.to_numpy()
    mask = lb._evo_mask.to_numpy() > 0
    rm, s0 = lb.rho_matrix.to_numpy(), lb.solid0.to_numpy()

    # (a) the refresh actually moved something: it is no longer sitting on
    #     solid0, which IS the loader-seed solid fraction.
    assert not np.array_equal(solid[mask], s0[mask]), (
        "fields did not move off solid0: the bitwise oracle comparison would "
        "be vacuous"
    )

    # (b) a one-sub-step lag must be rejected
    exp = _oracle(lb, _rho_sol(lb), solid, rhos, dc, rm, s0, mask)
    stale_solid = np.where(mask, s0, solid).astype(np.float32)
    X = np.clip(1.0 - stale_solid / np.maximum(s0, EPS), 0.0, 1.0)
    dc_si = lb.TS_darcy_udf_np(X, np.maximum(1.0 - stale_solid, EPS))
    stale_dc = np.where(
        mask, (dc_si * lb.dx**2).astype(np.float32), dc
    ).astype(np.float32)
    assert not np.array_equal(stale_dc, exp["coefDarcy"]), (
        "oracle cannot distinguish pre- from post-porosity-update darcy -- "
        "the gate would be blind to a one-sub-step lag"
    )


# ── 门 2：稳态步进零主机往返（可迁移到 2D/3D） ─────────────────────────────
def test_steady_state_step_makes_no_host_array_transfer():
    """N 步稳态步进期间 to_numpy/from_numpy 调用数必须为 0。

    这是 "device-only" 的可执行定义：不依赖 oracle、不依赖物理，换个格式也
    成立。打补丁时必须按**实际场类**逐个 patch —— ScalarField 自己重定义了一份
    to_numpy，只 patch 基类 Field 记录到的恒为 0（假绿）。
    """
    import sys

    from LBM.app import run_case

    lb = run_case(_moved_cfg())
    for _ in range(3):  # 越过首步播种
        lb.step()

    fmod = sys.modules["taichi.lang.field"]
    counts = {"to": 0, "from": 0}
    classes = [c for c in fmod.ScalarField.__mro__ if isinstance(c, type)]
    # Capture the originals FIRST: restoring by reading a base class' __dict__
    # after patching it would restore OUR wrapper (which delegates to
    # Field.to_numpy -> NotImplementedError) and poison every later test.
    saved = {(c, k): c.__dict__[k]
             for c in classes for k in ("to_numpy", "from_numpy") if k in c.__dict__}
    for (cls, kind), orig in saved.items():
        key = "to" if kind == "to_numpy" else "from"

        def wrapper(self, *a, _o=orig, _k=key, **k):
            counts[_k] += 1
            return _o(self, *a, **k)

        setattr(cls, kind, wrapper)
    try:
        for _ in range(5):
            lb.step()
        assert counts["to"] == 0, f"steady-state step made {counts['to']} to_numpy calls"
        assert counts["from"] == 0, f"steady-state step made {counts['from']} from_numpy calls"
        # 活性：仪器本身能数到东西（否则上面的 0 可能只是没挂上）
        lb.solid.to_numpy()
        assert counts["to"] == 1
    finally:
        for (cls, kind), orig in saved.items():
            setattr(cls, kind, orig)


# ── 门 3：负向（路径不可能被静默恢复） ─────────────────────────────────────
def test_host_refresh_path_is_absent():
    """求解器上不存在 backend 开关（device-only 单路径）。"""
    from LBM.LBM_ax import LBM2DAxialSolver

    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0)
    assert not hasattr(s, "evo_refresh_backend"), (
        "the backend switch is back; the step path may branch again"
    )
    assert callable(s.refresh_evolution_fields)


def test_refresh_api_validation():
    """未知 backend / 非法 interval 显式拒绝；'numpy' 走弃用垫片仍可用。"""
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    with pytest.raises(ValueError, match="kernel"):
        s.set_evolution_refresh_backend("cuda")
    with pytest.raises(ValueError, match=">= 1"):
        s.set_evolution_refresh_interval(0)
    with pytest.warns(DeprecationWarning, match="device-only"):
        s.set_evolution_refresh_backend("numpy")
    s.set_evolution_refresh_backend("kernel")
    s.set_evolution_refresh_interval(10)
    assert s.evo_refresh_interval == 10


# ── 行为门（沿用） ────────────────────────────────────────────────────────
def test_x0_refresh_reproduces_loader_seeds_bitwise():
    """X=0(无反应):刷新后逐位回 loader 种子值——演化链与静态加载的一致性。"""
    seed_cfg = _base_cfg()
    for k in ("porosityEvolution", "darcyUdf"):
        seed_cfg["initialCondition"]["solid"]["particle"].pop(k, None)
    seed_solid, seed_rhos, seed_dc = _run(seed_cfg)[1]
    env = seed_solid > 0
    assert env.any()

    cfg = _base_cfg()
    for k in ("darcyUdf",):
        cfg["initialCondition"]["solid"]["particle"].pop(k, None)
    solid, rhos, dc = _run(cfg)[1]
    np.testing.assert_array_equal(solid[env], seed_solid[env])
    np.testing.assert_array_equal(rhos[env], seed_rhos[env])
    np.testing.assert_array_equal(
        dc[env], seed_dc[env],
        err_msg="X=0 refresh diverged from the loader seed")


def test_refresh_kernel_leaves_envelope_untouched():
    """包络外(solid0=0):coefDarcy/rhos 恒为初始 0,刷新不得写入。"""
    solid, rhos, dc = _run(_base_cfg())[1]
    outside = solid == 0
    assert outside.any()
    np.testing.assert_array_equal(dc[outside], 0.0)
    np.testing.assert_array_equal(rhos[outside], 0.0)


def test_refresh_interval_throttle_runs_stable():
    """refreshInterval=4:8 步轨迹稳定有限(节流路径可用)。"""
    cfg = _base_cfg()
    cfg["initialCondition"]["solid"]["particle"]["refreshInterval"] = 4
    cfg["timeControl"]["endTime"] = 0.008
    lb, fields = _run(cfg)
    for field in fields:
        assert np.isfinite(field).all()
    assert lb.evo_refresh_interval == 4
