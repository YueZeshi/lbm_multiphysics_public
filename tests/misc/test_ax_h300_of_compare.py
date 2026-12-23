"""活性门：h300 温度扫描对比仪器 + ax 腿的 te 判据口径（纯 Python，零 JIT）。

四条职责，每条都是「绿不等于对」那一类的病：

1. **te<p> 的读数方向**。 本家族的约定是 `te<p> = 木素存量降到 p% m0`（te10 即
   烧掉九成那个时刻），与 OF 锚点表的 `te_wood_0XX` 同判据。
   `ax_thermochem_leg_matrix.anchors_from` 一度写成 `1 - p/100`，于是把旗舰腿的
   te10 报成 156 s 而归档发表值是 403 s（2.6 倍）；**te50 在两种写法下是同一个
   数**，所以它一边复现了归档的 276.5 s 一边把 te10 报错。⇒ 门跑解析可算的线性
   衰减序列，并要求**两支提取器互等** + `te10 > te50 > te90`（错式给反序）。
2. **产率温度计反演必须复现发表读数**。 §25.1 的 char/char1 → T_eff 六+一点，
   这是仪器自己的判据，不是被测量。
3. **s 不变量必须真的免疫 char1 尾巴**（沿「char1→0.65char」方向扰动）。
4. **matched-time 规则**：未写 `leg_<tag>.json` 的在飞腿不得被当数据读；
   `read_csv` 必须同时吃我们采样器的「注释横幅 + 真表头」和 OF 入库件的
   「表头写在 # 行里」两种形状 —— 后者曾让整个 OF 侧解析为空。
"""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load(name: str):
    path = ROOT / "scripts" / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"cannot load instrument {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 1. te 判据方向 + 两支提取器互等 ────────────────────────────────────────
def _synth_leg_dir(tmp_path: pathlib.Path, window: float = 300.0,
                   step: float = 10.0, m0: float = 1.0,
                   decay_time: float | None = None, tag: str = "synth") -> pathlib.Path:
    """Linear wood decay: crossing times are then EXACT under linear
    interpolation, so a wrong caliber shows up as a wrong number rather than a
    tolerance argument.  window=decay_time=300 gives te90/te50/te10 = 30/150/270 s;
    a decay_time longer than the window leaves the late crossings uncrossed,
    which must read as None rather than as an extrapolation."""
    tau = decay_time if decay_time else window
    d = tmp_path / f"sampling_matrix_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    t = np.arange(0.0, window + step / 2, step)
    series = {
        "wood_S_global_integral": m0 * (1.0 - t / tau),
        "intermediate_S_global_integral": 0.02 * m0 * np.ones_like(t),
        "char_S_global_integral": 0.10 * m0 * np.ones_like(t),
        "tar_S_global_integral": 0.01 * m0 * np.ones_like(t),
        "syngas_S_global_integral": 0.005 * m0 * np.ones_like(t),
        "TS_center_point": 600.0 * np.ones_like(t),
    }
    banner = f'#,"LBM simulation: {tag}, dx=0.001, dt=0.005, nx=1, ny=1, nz=1"\n'
    for stem, v in series.items():
        rows = "\n".join(f"{ti:.6e},{vi:.10e}" for ti, vi in zip(t, v, strict=True))
        (d / f"{stem}.csv").write_text(banner + f"t (s),{stem}\n{rows}\n", encoding="utf-8")
    return d


@pytest.mark.parametrize("kwargs,expected", [
    ({"window": 300.0}, {"te90_s": 30.0, "te50_s": 150.0, "te10_s": 270.0}),
    ({"window": 200.0, "decay_time": 600.0},
     {"te90_s": 60.0, "te50_s": None, "te10_s": None}),
])
def test_te_readings_are_crossings_of_the_wood_fraction(kwargs, expected, tmp_path):
    d = _synth_leg_dir(tmp_path, **kwargs)
    matrix = _load("ax_thermochem_leg_matrix").anchors_from(d)
    for key, want in expected.items():
        got = matrix[key]
        if want is None:
            assert got is None, f"{key} must report None when the window never " \
                                f"reaches it, never an extrapolation (got {got})"
        else:
            assert got == pytest.approx(want, abs=1e-9), key
    # the wrong `1 - p/100` caliber reverses this order AND moves the numbers,
    # so either symptom reddens the legs above or this one
    if all(v is not None for v in expected.values()):
        assert matrix["te90_s"] < matrix["te50_s"] < matrix["te10_s"]


def test_both_anchor_extractors_share_one_te_definition(tmp_path):
    """Two instruments, one anchor: they must not be free to disagree."""
    d = _synth_leg_dir(tmp_path, window=300.0)
    a = _load("ax_thermochem_leg_matrix").anchors_from(d)
    b = _load("ax_thermochem_leg_anchors").anchors(d)
    for key in ("te10_s", "te50_s", "te90_s"):
        assert a[key] == pytest.approx(b[key], rel=0, abs=1e-9), key


def test_te_caliber_matches_the_published_OF_anchor_table():
    """Our side's te10 applied to the OpenFOAM series must land on the number
    anchors.csv published for it -- the caliber, not the physics, is what this
    pins."""
    import sys

    cmp_mod = _load("ax_h300_of_compare")
    o = cmp_mod.of_series(688, "of3d")
    te10 = cmp_mod.crossing(o["t"], o["wood"] / o["m0"], 0.10)
    sys.path.insert(0, str(ROOT / "data"))
    from reference import load_park_macro_tga_anchors

    published = load_park_macro_tga_anchors(688, "of3d")[(688, "of3d")]["te_wood_010"]
    assert te10 == pytest.approx(float(published), abs=0.15), \
        f"te10 caliber drifted: recomputed {te10:.2f} vs anchors.csv {published}"


# ── 2/3. 产率温度计反演 ────────────────────────────────────────────────────
def test_teff_inversion_reproduces_report_25_1_readings():
    c = _load("ax_h300_of_compare")
    # report §25.1: LBM 688 K leg, char 0.187 / char1 0.062 -> s 0.34969 -> 615.3 K
    assert c.s_invariant(0.187, 0.062) == pytest.approx(0.34969, abs=2e-5)
    assert c.teff_from_s(c.s_invariant(0.187, 0.062)) == pytest.approx(615.3, abs=0.3)
    published_park = {633: 566.0, 688: 588.3, 736: 613.5,
                      783: 627.7, 831: 643.3, 879: 660.8}
    for level, char in c.PARK_CHAR_YIELD.items():
        got = c.teff_from_s(c.s_invariant(char, 0.0))
        assert got == pytest.approx(published_park[level], abs=0.3), level


def test_s_invariant_is_immune_to_char1_tail_decay():
    """Exactly the property §25 leans on: further char1 -> 0.65 char + 0.35 gas
    changes neither the extrapolated yield nor s."""
    c = _load("ax_h300_of_compare")
    char, char1, delta = 0.187, 0.062, 0.02
    y0 = char + 0.65 * char1
    s0 = c.s_invariant(char, char1)
    y1 = (char + 0.65 * delta) + 0.65 * (char1 - delta)
    s1 = c.s_invariant(char + 0.65 * delta, char1 - delta)
    assert y1 == pytest.approx(y0, rel=0, abs=1e-15)
    assert s1 == pytest.approx(s0, rel=0, abs=1e-15)
    assert c.teff_from_s(s1) == pytest.approx(c.teff_from_s(s0), abs=1e-9)


def test_teff_refuses_out_of_range_branch_fractions():
    c = _load("ax_h300_of_compare")
    assert c.teff_from_s(0.0) is None and c.teff_from_s(1.0) is None
    assert math.isfinite(c.teff_from_s(0.35))


# ── 4. 读数通道 ────────────────────────────────────────────────────────────
def test_read_csv_handles_both_header_shapes(tmp_path):
    c = _load("ax_h300_of_compare")
    ours = tmp_path / "ours.csv"
    ours.write_text('#,"LBM simulation: x, dx=1, dt=1, nx=1, ny=1, nz=1"\n'
                    "t (s),wood_S\n0.0,1.0\n1.0,0.5\n", encoding="utf-8")
    of = tmp_path / "of.csv"
    of.write_text("# time_s, m_total_kg, m_wood_kg\n"
                  "# m0 = 1 kg\n5,1.0,1.0\n6,1.0,0.25\n", encoding="utf-8")
    t, cols = c.read_csv(ours)
    assert list(t) == [0.0, 1.0] and list(cols["wood_S"]) == [1.0, 0.5]
    t, cols = c.read_csv(of)
    assert list(t) == [5.0, 6.0], "header inside a '#' banner must still be found"
    assert list(cols["m_wood_kg"]) == [1.0, 0.25]


def test_in_flight_leg_is_not_read_as_data(tmp_path, monkeypatch):
    """The sampler appends CSVs while the run is live; reading one would pull
    t_match down to the last flush and silently produce a mixed-instant table."""
    c = _load("ax_h300_of_compare")
    (tmp_path / "_tmp").mkdir()
    # leg_series reads ROOT/_tmp/sampling_matrix_<tag> -- the same layout the
    # harness writes, so patching ROOT is enough to exercise the guard.
    _synth_leg_dir(tmp_path / "_tmp", window=300.0, tag="liveleg")
    monkeypatch.setattr(c, "ROOT", tmp_path)
    assert c.leg_series("liveleg") is None, "leg without a finished JSON is not data"
    (tmp_path / "_tmp" / "leg_liveleg.json").write_text(
        json.dumps({"tag": "liveleg", "anchors": {}}), encoding="utf-8")
    got = c.leg_series("liveleg")
    assert got is not None and got["m0"] == pytest.approx(1.0)
    assert len(got["wood"]) == 31, "activity check: the series really was read"


def test_four_point_slopes_reproduce_the_published_25_2_claim():
    """§25.2's headline sentence is a fit over exactly four levels, so the
    instrument must reproduce BOTH numbers of that pair before it is allowed to
    quote a fifth.  This is also the guard against the six-point fit (which
    differs by ~0.04 K/K because T_eff(T_furnace) curves) being passed off as
    the same quantity."""
    c = _load("ax_h300_of_compare")
    entries = c.build_levels(list(c.LEVELS), ["base"])
    by: dict[str, dict[int, float]] = {}
    for e in entries:
        for r in e["rows"]:
            if r.get("T_eff_K"):
                by.setdefault(r["leg"], {})[e["level_K"]] = r["T_eff_K"]

    def four(leg):
        return [(lvl, te) for lvl, te in sorted(by[leg].items()) if lvl in c.POINTS_25]

    f_lbm, f_park = c.fit_slope(four("LBM/178mm")), c.fit_slope(four("Park/exp"))
    assert f_lbm["n"] == 4 and f_park["n"] == 4
    assert f_lbm["slope_K_per_K"] == pytest.approx(0.2015, abs=0.005), f_lbm
    assert f_lbm["intercept_K"] == pytest.approx(478.6, abs=3.0), f_lbm
    assert f_park["slope_K_per_K"] == pytest.approx(0.368, abs=0.012), f_park
    # the claim itself: our front half-tracks the furnace, the experiment does not
    assert f_park["slope_K_per_K"] - f_lbm["slope_K_per_K"] > 0.1


def test_of_reference_slope_is_computed_not_copied():
    """The sweep's whole verdict is that OF's own slope sits near ours, so that
    number must come from the入库 series through this instrument."""
    c = _load("ax_h300_of_compare")
    entries = c.build_levels(list(c.LEVELS), ["base"])
    pts = [(e["level_K"], r["T_eff_K"]) for e in entries for r in e["rows"]
           if r["leg"] == "OF/of3d" and r.get("T_eff_K")
           and e["level_K"] in c.POINTS_25]
    f = c.fit_slope(pts)
    assert f["n"] == 4
    # 0.190 K/K published in the sweep report, and strictly below Park's 0.368:
    # the shallow front response is a shared model property, not an LBM defect.
    assert f["slope_K_per_K"] == pytest.approx(0.190, abs=0.01), f
    assert f["slope_K_per_K"] < 0.30


def test_of_series_present_for_every_swept_level():
    """A level with no reference series would silently vanish from the slope
    fit, and the fit is the deliverable."""
    c = _load("ax_h300_of_compare")
    for level in c.LEVELS:
        for src in ("of3d", "ofax"):
            o = c.of_series(level, src)
            assert o is not None, f"{level} K / {src} missing from data/reference"
            assert np.isfinite(o["wood"]).all() and o["m0"] > 0


def test_archived_sweep_rereads_and_reproduces_the_reported_numbers():
    """归档必须自洽到能复述本扫描自己的发表读数 —— 以「原始序列已不可得」为前提。

    **契约（2026-10-31 正式重新界定，这段是边界而不是备忘）**

    本归档 = 12 份 ``leg_<tag>.json`` 摘要 + 1 份 ``h300_compare_full.json`` 汇总表，
    **没有** ``sampling_matrix_<tag>/`` 原始序列目录。它们从未入库
    （`git log --all --diff-filter=A -- "*sampling_matrix_h300T*"` 在任何 ref 上都查不到），
    而跑这次扫描的码树 ``a4f2e018`` 也已不在库中（`git cat-file -e a4f2e018` 报
    Not a valid object name，`rev-list --all` 搜不到）⇒ **补跑无法复原原始序列**，
    只会得到今天这棵树的另一组数。

    因此这条腿不再声称「从原始序列复演」，改盯三件归档撑得住的事：

      1. **一条腿都不缺**。缺腿只会让表变短、不会变红，所以必须专门盯
         —— 这是它作为覆盖性腿的原职。
      2. **每份摘要都是自洽的运行记录**：``tag`` 与文件名一致、窗口 1200 s、
         炉温在 right/down/Tambient **三处一起**注入（README 明写缺一个就是混合炉温）、
         eq15 支恰好且仅有 ``emissivityUdf`` 这一条额外 override、
         ``te90 < te50 < te10 < 窗口``。
      3. **两份归档件在共有读数上逐位一致**（摘要 ``anchors`` vs 汇总表 ``rows``
         的 te90/te50/te10）—— 任一份被悄悄改写都会红。

    ``T_eff_K`` 与 ``export_closure`` 是由原始序列**反演/积分**出来的，摘要里没有，
    所以这里对它们只能做「归档值仍在」的记录核对，**不构成复演**；反演通道本身由合成腿
    ``test_teff_inversion_reproduces_report_25_1_readings`` 与
    ``test_s_invariant_is_immune_to_char1_tail_decay`` 守。

    ⇒ **仍然不许「修」成空断言。** 若哪天有人真的把 ``sampling_matrix_*`` 补进来了，
    正确做法是把第 2/3 步换回 ``leg_series`` 复演，并同步改本段契约与归档 README。
    """
    c = _load("ax_h300_of_compare")
    archive = c.ARCHIVE_DIR
    legs = [(level, branch, f"h300T{level:g}{branch}")
            for level in c.LEVELS for branch in ("base", "eq15")]

    # 1. 覆盖性：缺腿只会让表变短，不会变红，所以必须专门盯。
    missing = [tag for _, _, tag in legs if not (archive / f"leg_{tag}.json").is_file()]
    assert not missing, f"archived sweep lost legs: {missing}"

    # 2. 每份摘要都要是自洽的运行记录。
    anchors: dict[str, dict] = {}
    for level, branch, tag in legs:
        summary = json.loads((archive / f"leg_{tag}.json").read_text(encoding="utf-8"))
        assert summary["tag"] == tag, f"{tag}: summary calls itself {summary['tag']}"
        assert summary["seconds"] == pytest.approx(1200.0), f"{tag}: window drifted"
        for key in ("boundaryCondition.right.thermalFluid.value",
                    "boundaryCondition.down.thermalFluid.value",
                    "radiationProperties.Tambient"):
            assert f"{key}={float(level)}" in summary["overrides"], (
                f"{tag}: 炉温必须三处一起注入，缺 {key} 就是混合炉温")
        udf = [o for o in summary["overrides"] if "emissivityUdf" in o]
        assert (len(udf) == 1) is (branch == "eq15"), (
            f"{tag}: eq15 支的定义就是恰好一条 emissivityUdf override")
        a = summary["anchors"]
        for k in ("te10_s", "te50_s", "te90_s", "wood_m0_kg"):
            assert math.isfinite(float(a[k])), f"{tag}: {k} 非有限"
        assert a["te90_s"] < a["te50_s"] < a["te10_s"] < summary["seconds"], \
            f"{tag}: te 顺序或窗口不自洽"
        anchors[tag] = a

    # 3. 两份归档件在共有读数上逐位一致。
    consolidated = json.loads(
        (archive / "h300_compare_full.json").read_text(encoding="utf-8"))
    rows = {(e["level_K"], r["leg"]): r
            for e in consolidated["levels"] for r in e["rows"]}
    for level, branch, tag in legs:
        row = rows[(level, f"LBM/{branch}")]
        for k in ("te10_s", "te50_s", "te90_s"):
            assert row[k] == pytest.approx(anchors[tag][k], abs=1e-6), \
                f"{tag}: 摘要与汇总表在 {k} 上不一致（{anchors[tag][k]!r} vs {row[k]!r}）"

    # 4. 报告引用的读数必须仍在归档里。前两条来自原始摘要，后两条是记录核对。
    assert anchors["h300T879base"]["te10_s"] == pytest.approx(170.6, abs=0.5)
    assert anchors["h300T633base"]["te10_s"] == pytest.approx(674.1, abs=0.5)
    assert rows[(688, "LBM/base")]["T_eff_K"] == pytest.approx(619.7, abs=0.5)
    assert rows[(879, "LBM/base")]["export_closure"] == pytest.approx(0.984, abs=0.005)

    # 5. §25.2 的四点拟合仍能从归档表复算（算的是归档值，不碰原始序列）。
    pairs = [(lvl, rows[(lvl, "LBM/base")]["T_eff_K"]) for lvl in c.POINTS_25]
    f = c.fit_slope(pairs)
    assert f["n"] == 4 and f["slope_K_per_K"] == pytest.approx(0.1699, abs=0.004), f
