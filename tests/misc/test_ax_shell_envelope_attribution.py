"""活性门：壳面「亏空」归因判决（纯 numpy，零 JIT，零场分配）。

WHAT THIS GATE PINS
===================
`data/benchmark/ax_macro_tga_legs/h300_shell_envelope_/` 的判决是三条
可反驳的陈述，每条都可能被后来的改动悄悄推翻，所以钉在这里：

1. **配置探针 = 表面最冷点**。 h300 家族拿 `TS_surface` (0,162)（+z 背风顶极）
   与 Park 的一支表面热电偶对比，差值被读成「壳面亏空 65 K」。 本门要求该探针
   在**每一个**时刻都落在最外圈最冷格上（≤ 10 K），且它比外圈**平均**低
   55–70 K @ t = 100 s —— 即那条「亏空」在模型内部被完整复现为探针几何偏移。
2. **极向展布是真的**。 外圈按 30° 极角桶的均温差在 t = 50 s 超过 150 K，且最冷桶
   恒为 0–30°、最热桶恒在 120–180°（迎风/背风不对称，不是噪声）。
3. **同口径重比后表面不亏、核部仍亏**。 外圈平均与 Park 表面值在 t = 200 / 250 s
   相差 ≤ 5 K；而球心在 t = 250 s 比实验高 50 K 以上 —— 这一条是**开放问题的
   钉子**：它今天还是红的，谁把它修掉时门会变红提醒更新判决。

外加两条与判决无关、但正是本轮仪器自身栽过跟头的活性腿（见文件末尾说明）。

NO tmp_path ON PURPOSE
======================
`tmp_path` 在本机是 `%TEMP%` PermissionError 家族的一员（setup 阶段就挂，
见 AGENTS），所以本模块不写任何临时文件：所有腿要么读版本控制里的归档 JSON，
要么在内存里造合成场。
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data" / "benchmark" / "ax_macro_tga_legs" / "h300_shell_envelope_2026-10-04"


def _load(name: str):
    path = ROOT / "scripts" / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"cannot load instrument {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ENV = _load("ax_shell_envelope_vs_reference")


def _rows() -> dict:
    f = ARCHIVE / "shell_envelope.json"
    assert f.exists(), (
        f"missing {f} -- the attribution rests on an archived reading, not on a "
        "number typed into a README"
    )
    data = json.loads(f.read_text(encoding="utf-8"))
    return {round(float(r["t_s"]), 6): r for r in data["instances"]}


def _checks() -> dict:
    data = json.loads((ARCHIVE / "shell_envelope.json").read_text(encoding="utf-8"))
    return data["self_checks"]


# ── the archived self-checks must all have passed when it was produced ──────
def test_archived_self_checks_all_passed():
    checks = _checks()
    assert checks, "archive carries no self-check block"
    bad = [k for k, v in checks.items() if not v]
    assert not bad, f"the archived reading was produced with failing self-checks: {bad}"


def test_archive_covers_the_transient():
    rows = _rows()
    for t in (0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0):
        assert t in rows, f"archive lost the t={t} s instant"


# ── 1. the config probe IS the coldest point of the surface ────────────────
def test_config_probe_sits_on_the_coldest_surface_cell():
    for t, r in _rows().items():
        assert abs(r["TS_probe_0_162_K"] - r["ring_min_K"]) <= 10.0, (
            f"t={t}: TS_surface(0,162) = {r['TS_probe_0_162_K']:.1f} K is no longer "
            f"the coldest outer-ring cell ({r['ring_min_K']:.1f} K) -- the probe "
            "stopped being a worst-case reading, so the comparison it drives "
            "changed meaning"
        )


def test_the_65K_deficit_is_reproduced_as_a_probe_offset():
    """The whole point: the historic 'shell is 65 K cold' number equals the
    offset between the leeward-pole probe and the surface MEAN."""
    rows = _rows()
    for t, lo, hi in ((50.0, -85.0, -60.0), (100.0, -75.0, -50.0)):
        off = rows[t]["TS_probe_0_162_K"] - rows[t]["ring_mean_K"]
        assert lo <= off <= hi, (
            f"t={t}: probe-minus-mean = {off:.1f} K, outside [{lo}, {hi}] -- the "
            "offset that used to be read as a model defect has moved"
        )


# ── 2. the polar spread is real and windward/leeward ordered ───────────────
def test_polar_spread_is_large_early():
    rows = _rows()
    assert rows[50.0]["polar_spread_K"] > 150.0, (
        f"t=50 s spread {rows[50.0]['polar_spread_K']:.1f} K -- the 200 K-scale "
        "surface asymmetry is the reason a single probe cannot stand for the "
        "surface; if it collapsed, re-open the probe question from scratch"
    )


def test_leeward_pole_is_always_the_cold_bucket():
    for t, r in _rows().items():
        if r["polar_spread_K"] <= 10.0:
            continue
        buckets = {k: v for k, v in r["polar_mean_K"].items()}
        coldest = min(buckets, key=buckets.get)
        hottest = max(buckets, key=buckets.get)
        assert coldest.startswith("0-"), f"t={t}: coldest bucket {coldest}"
        assert int(hottest.split("-")[0]) >= 120, f"t={t}: hottest bucket {hottest}"


# ── 3. like-for-like: surface matches, core does not ──────────────────────
def test_experiment_surface_is_inside_our_envelope_during_the_transient():
    rows = _rows()
    for t in (50.0, 100.0, 150.0, 200.0, 250.0, 300.0):
        r = rows[t]
        assert r["ring_min_K"] <= r["exp_surface_K"] <= r["ring_max_K"], (
            f"t={t}: Park surface {r['exp_surface_K']:.1f} K is outside our "
            f"[{r['ring_min_K']:.1f}, {r['ring_max_K']:.1f}] envelope"
        )


def test_surface_mean_matches_the_experiment_in_the_comparable_window():
    rows = _rows()
    for t in (200.0, 250.0):
        d = rows[t]["ring_mean_K"] - rows[t]["exp_surface_K"]
        assert abs(d) <= 5.0, (
            f"t={t}: outer-ring mean minus Park surface = {d:+.1f} K -- the "
            "like-for-like match this attribution rests on has moved"
        )


def test_core_is_still_hot_against_the_experiment():
    """The OPEN item, pinned so it cannot be forgotten: the surface is fine,
    the interior is not."""
    rows = _rows()
    assert rows[250.0]["TS_probe_center_K"] - rows[250.0]["exp_center_K"] > 50.0, (
        "the particle core is no longer >50 K above the experimental core at "
        "t=250 s -- if this leg now passes, the core finding was closed and "
        "h300_shell_envelope_2026-10-04/README.md section 3 must be rewritten"
    )


# ── the radiative channel is checked against a closed form, not against us ──
def test_radiative_budget_matches_the_stefan_boltzmann_closed_form():
    r = _rows()[0.0]
    eps = 0.70  # the declared emissivityUdf below 450 K
    expect = eps * 5.67e-8 * (688.0**4 - 305.0**4)
    got = r["q_rad_W_m2"]
    assert abs(got - expect) / expect < 0.01, (
        f"t=0: P_rad/A = {got:.0f} W/m2 vs the closed form {expect:.0f} W/m2 -- "
        "if the S/V convention or the analyticSphere area moved, the surface "
        "energy claim in the README has to be re-derived"
    )


# ── the solid gains ~1.6-1.85x the energy its own dS sources deposit ───────
def _budget(t: int) -> dict:
    f = ARCHIVE / f"budget_radonly_t{t}s.json"
    assert f.exists(), f"missing {f} -- the solid-energy finding rests on an archived reading"
    return json.loads(f.read_text(encoding="utf-8"))


def test_radiation_site_matches_the_closed_form():
    """The radiation dS site is exact: what it deposits equals eps*sigma*(Ta^4-Ts^4)
    integrated over the true sphere area.  This is the leg that says the missing
    energy is NOT a radiation-accounting error."""
    b = _budget(50)
    rel = abs(b["src_TSdS_W"] - b["P_rad_closed_W"]) / b["P_rad_closed_W"]
    assert rel < 0.01, (b["src_TSdS_W"], b["P_rad_closed_W"])
    assert b["area_identity_rel"] < 1e-6, b["area_identity_rel"]


def test_solid_gains_more_than_its_sources_deposit():
    """THE measurement behind ledger A2, pinned.

    Over 200 audited steps with radiation as the only source, the solid's stored
    energy rises by 1.6-1.85x the energy that enters its TS_dS.  The per-step
    scatter is <1 %, so it is systematic, and it falls as the field smooths, so
    it tracks the gradient.

    WHAT IT IS (established; this leg's first wording called it an
    open defect, which was wrong): NOT a transport non-conservation.  The mode-20
    closure conserves SUM r*phi, not SUM rho*cp*T*dV; with PLIC cut cells rhos
    spans ~6..630, so transporting temperature between cells of different rhos
    changes the enthalpy sum while leaving the transport invariant untouched.
    That is archived ledger A2 and its registered xfail leg
    `test_ax_radiation_closure.py::test_radiation_energy_budget_closes_in_physical_enthalpy`
    (1.13..1.32 on a small fixture; production reads 1.61..1.85).  Proven by two
    neighbouring gates: transport conservation on a gradient
    (tests/axisym/test_ax_ts_gradient_energy_conservation.py, ~1e-8 per step)
    and source application at ratio 1.0000 (same file)."""
    ratios = {t: _budget(t)["ratio_dE_over_sources"] for t in (10, 50, 200)}
    for t, r in ratios.items():
        assert 1.5 < r < 2.0, (
            t,
            r,
            "the solid-energy ratio left the A2 band -- re-derive section 2 of "
            "the archive README before trusting anything here",
        )
        assert _budget(t)["per_step_dE_ptp_J"] < 0.02 * abs(
            _budget(t)["dE_solid_J"] / _budget(t)["audit_steps"]
        ), (
            t,
            "the per-step scatter is no longer small: the ratio is noise, not a systematic factor",
        )
    assert ratios[10] > ratios[50] > ratios[200], (
        ratios,
        "the excess no longer decreases as the field smooths -- the "
        "rhos-weighted interpretation in README section 2 is no longer "
        "supported by these three instants",
    )


# ── activity legs: the instrument must be shown to bite ────────────────────
def test_emissivity_udf_is_evaluated_not_ignored():
    expr = "0.7 + 0.22*min(max((T-450)/100,0),1)"
    T = np.array([305.0, 449.0, 450.0, 500.0, 550.0, 700.0])
    got = ENV.emissivity_udf(expr, T)
    assert np.allclose(got, [0.70, 0.70, 0.70, 0.81, 0.92, 0.92]), got
    # a formula outside the whitelist must raise, not be exec'd
    try:
        ENV.emissivity_udf("__import__('os').getcwd()", T)
    except ValueError:
        pass
    else:
        raise AssertionError("emissivity_udf accepted a non-whitelisted formula")


def test_skin_and_conduction_estimator_have_teeth():
    """The estimator that measures the conductive power across the surface
    returned 0.00 W on its first version (a 1.2 mm distance band is ~1.2 cells
    at DX = 1 mm, so its inner faces mostly did not exist).  These legs are the
    teeth: the skin must be a non-empty one-cell boundary of a real blob, and a
    blob with a monotonically decreasing radial profile must return a POSITIVE
    inward power that matches the hand-recomputed sum.

    Note the sign discipline: the profile has to decrease outwards.  The first
    version of this leg used an increasing one and the estimator answered 0.0,
    which is correct physics (the boundary would be the cold side) -- the leg
    was the thing that was wrong, not the instrument."""
    nr, nz = 41, 41
    dx = 1.0e-3
    ii = (np.arange(nr) + 0.5) * dx
    jj = (np.arange(nz) + 0.5) * dx
    RI, JI = np.meshgrid(ii, jj, indexing="ij")
    c_i, c_j = 20.5 * dx, 20.5 * dx
    rad = np.sqrt((RI - c_i) ** 2 + (JI - c_j) ** 2)
    solid = rad <= 5.0 * dx
    n_solid = int(solid.sum())
    assert 60 < n_solid < 120, f"fixture is not a blob: {n_solid} cells"

    skin = ENV.solid_skin(solid)
    assert skin.any(), "skin is empty on a blob"
    assert skin.sum() < n_solid / 2, f"skin too thick: {skin.sum()}/{n_solid}"
    # the definition itself: every skin cell has a non-solid 4-neighbour
    outside = ~solid

    def shift(a, axis, k):
        out = np.zeros_like(a)
        if k == 1:
            out[1:] = a[:-1]
        else:
            out[:-1] = a[1:]
        return out

    touching = (
        shift(outside, 0, 1) | shift(outside, 0, -1) | shift(outside, 1, 1) | shift(outside, 1, -1)
    )
    assert np.array_equal(skin, solid & touching)

    interior = solid & ~skin
    ts = 700.0 - 8000.0 * rad  # hot in the middle, cold at the surface
    kappa = 0.25
    got, n_faces = ENV.conductive_into_interior(ts, skin, solid, dx, kappa)
    assert n_faces > 0, "no faces selected -- the mask has no teeth"
    # hand-recomputation over BOTH face families the estimator sums
    r_i = (np.arange(nr) + 0.5) * dx
    m_r = interior[:-1, :] & skin[1:, :]
    r_face = (np.arange(nr - 1) + 1.0) * dx
    m_z = interior[:, :-1] & skin[:, 1:]
    expect = float(
        np.sum(kappa * (ts[:-1, :] - ts[1:, :]) * ((2.0 * np.pi * r_face)[:, None] * dx) * m_r)
        + np.sum(kappa * (ts[:, :-1] - ts[:, 1:]) * ((2.0 * np.pi * r_i * dx)[:, None]) * m_z)
    )
    assert abs(got - expect) < 1e-12 * max(1.0, abs(expect))
    assert got > 0.0, "a centre-hot blob must give a positive inward power"
    # physical magnitude, stated from the faces themselves: the power must be
    # kappa * (a temperature difference of order the blob's own) times the face
    # area.  Checking it against an area computed by hand (rather than a guessed
    # blob radius) is what keeps the bound meaningful -- the first version of
    # this bracket guessed a 5 mm radius for a blob centred at r = 20 mm and was
    # 200x off, which is how a bound gets silently weakened.
    a_r = float(np.sum(((2.0 * np.pi * r_face)[:, None] * dx) * m_r))
    a_z = float(np.sum(((2.0 * np.pi * r_i * dx)[:, None]) * m_z))
    dt_span = float(ts[interior].max() - ts[skin].min())
    # The faces sample the MIDDLE of the profile, so their area-weighted mean
    # dT is a fraction of the total span (~0.16 here).  The bracket is 0.02x to
    # 2x of kappa*span*A on purpose: its only job is to catch a UNIT error
    # (a missing 2*pi is a factor 6.3, a dx-vs-dx^2 slip is a factor 1000), and
    # a tighter bracket would only encode this fixture's profile shape.
    scale = kappa * dt_span * (a_r + a_z)
    assert 0.02 * scale < got < 2.0 * scale, (got, scale)

    # and the estimator must NOT be a constant: inverting the gradient with the
    # SAME geometry flips the sign.  (The first version of this leg flipped the
    # array along axis 0 instead -- on a blob that is not centred in the window
    # the reversal also moves the blob, so it read 0.0 rather than a sign.)
    cold_core = 300.0 + 8000.0 * rad
    got_rev, _ = ENV.conductive_into_interior(cold_core, skin, solid, dx, kappa)
    assert got_rev < 0.0 < got


def test_reference_reader_survives_the_banner_header():
    """The reference CSVs put their column names on a '#' line that also holds
    trailing prose; genfromtxt(names=True) silently eats the first DATA row
    instead (it raised ValueError on the second column before this existed)."""
    ex = ENV.read_ref(ENV.EXP_CSV)
    of = ENV.read_ref(ENV.OF_CSV)
    for need, arr in (
        ("T_surface_K", ex),
        ("T_center_K", ex),
        ("Ts_solid_surface_K", of),
        ("Ts_solid_center_K", of),
    ):
        assert need in arr.dtype.names, f"{need} lost from the reference read"
    assert len(ex) > 10 and np.isfinite(ex["T_surface_K"]).all()
    assert len(of) > 100 and np.isfinite(of["Ts_solid_surface_K"]).all()


def test_park_surface_trace_starts_above_the_particle_initial_temperature():
    """A convention fact the whole comparison depends on: Park's 'surface'
    trace reads 432 K at t = 0 while the sphere is initialised at 305 K.
    Whatever that column is, it is not a same-clock solid-surface reading --
    so it can never be differenced against one of our cells without saying so."""
    ex = ENV.read_ref(ENV.EXP_CSV)
    assert ex["T_surface_K"][0] > 400.0
    assert ex["T_center_K"][0] < 320.0
    assert math.isclose(float(ex["T_surface_K"][0] - ex["T_center_K"][0]), 126.0, abs_tol=2.0)
