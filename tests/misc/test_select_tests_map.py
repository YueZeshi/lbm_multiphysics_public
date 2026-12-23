"""Gate for scripts/select_tests.py — the map must not grow silent holes.

This selector exists so a change runs the lanes it can break instead of the whole
suite. Its own failure mode is therefore *under*-selection, which is invisible by
construction (a passing short run looks identical to a passing full run). These
tests are the reason that cannot rot quietly:

* every test module on disk must be reachable by some lane;
* every source file under src/ must be matched by some rule (an unmatched path
  falls back to the FULL lane, so a violation here is loud, not silently cheap —
  but a *stale* rule that matches a moved file too generously would be silent,
  hence the per-area assertions below);
* direction probes both ways: a narrow change must NOT pull unrelated lanes, and
  a shared change MUST pull every consuming format.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts")

import pytest_lanes as tl  # noqa: E402
import run_tests_serialized as rts  # noqa: E402
import select_tests as st  # noqa: E402


def _targets(paths: list[str]) -> tuple[list[str], str, bool]:
    per_file, forced, _ = st.classify(paths)
    lanes = {l for v in per_file.values() for l in v if l in st.LANES}
    if forced:
        lanes = set(st.LANES)
    return st.resolve_lanes(lanes), st.marker_for("daily"), bool(forced)


def test_every_test_module_is_reachable_by_some_lane() -> None:
    """A test directory no lane names would never run under the selector."""
    orphans = st.unreferenced_tests()
    assert not orphans, f"these test modules are unreachable by any lane: {orphans}"


def test_no_lane_is_dead_weight() -> None:
    """Every lane must be triggerable by at least one rule, or it is a hole."""
    triggered = {lane for _, lanes in st.SOURCE_RULES for lane in lanes}
    dead = set(st.LANES) - triggered
    assert not dead, f"lanes no source rule can ever select: {sorted(dead)}"
    assert all(st.LANES[l] for l in st.LANES), "empty lane entry"


def test_lane_names_in_rules_all_exist() -> None:
    unknown = {lane for _, lanes in st.SOURCE_RULES for lane in lanes
               if lane not in st.LANES}
    assert not unknown, f"rules reference undefined lanes: {sorted(unknown)}"


def test_format_only_change_does_not_pull_other_formats(tmp_path: Path) -> None:
    """ax 改动只拉 ax + config 道；把整套 3D 拉进来就失去了分层的意义。"""
    targets, _, forced = _targets(["src/LBM/LBM_ax/_flow.py"])
    assert not forced
    assert "tests/axisym" in targets
    for unrelated in ("tests/dpm", "tests/reference"):
        assert unrelated not in targets, f"{unrelated} should not follow an ax edit"
    # 3D 的专属目录不存在（flow/scalar 共用），但至少不能整目录拉 dpm。
    assert "tests/core" in targets       # config/loader lane is shared by design


def test_shared_base_change_fans_out_to_every_format() -> None:
    """`同一缺陷类要改两遍` 是本仓最常重演的 bug 类 ⇒ 共享改动必须三格式齐跑。"""
    targets, _, _ = _targets(["src/LBM/common/_reaction_base.py"])
    assert {"tests/axisym", "tests/flow", "tests/scalar"} <= set(targets)
    # floors (OMEGA_SCALAR_MAX / TAU_MIN / VELOCITY_LIMIT) feed all three too
    t2, _, _ = _targets(["src/LBM/util/constant.py"])
    assert {"tests/axisym", "tests/flow", "tests/scalar"} <= set(t2)


def test_unmapped_source_path_forces_the_full_lane() -> None:
    """不认识的源码路径 ⇒ 宁可全跑，也不许猜一个小集合（本仓「不静默降级」）。"""
    targets, _, forced = _targets(["src/LBM/brand_new_subsystem/kernel.py"])
    assert forced, "unmapped src path must escalate to the full lane"
    assert len(targets) >= 6


def test_docs_only_change_selects_nothing() -> None:
    per_file, forced, _ = st.classify(
        ["CONTRIBUTING.md", "docs/audit/x.md", "tests/docs/experiments/y.md",
         "src/LBM/LBM_ax/_flow.py"])           # one real file keeps it non-empty
    assert per_file["CONTRIBUTING.md"] == []
    assert not forced
    docs_only, _, _ = st.classify(["README.md", "docs/design/z.md"])
    lanes = {l for v in docs_only.values() for l in v}
    assert not lanes, "docs must not select any solver lane"


def test_directory_target_dedupes_files_inside_it() -> None:
    """`tests/axisym` + `tests/axisym/foo.py` 会让该模块跑两遍，白付一次 JIT。"""
    targets, _, _ = _targets([
        "src/LBM/LBM_ax/_io.py",
        "tests/axisym/test_ax_thermochem_clamp_gates.py",
    ])
    dirs = [t for t in targets if (ROOT / t).is_dir()]
    dupes = [t for t in targets
             if any(t != d and t.startswith(d.rstrip("/") + "/") for d in dirs)]
    assert not dupes, f"both a dir and a file under it were selected: {dupes}"


def _in_lane(expr: str, *, slow: bool, sweep: bool) -> bool:
    """Evaluate a pytest `-m` expression on one (slow, sweep) test.

    The lane expressions are boolean algebra over marker names only, and pytest's
    grammar for that subset is Python's — so `eval` with two names bound is an
    exact semantics check, not an approximation. That is what lets the gate below
    catch the real defect (two lanes with identical semantics) instead of
    string-equality drift.
    """
    return bool(eval(expr, {"__builtins__": {}}, {"slow": slow, "sweep": sweep}))


def test_lane_table_semantics_are_pinned() -> None:
    """道表的**语义**（谁包含谁），不是它的字面量。

    `all` 与 `every` 曾经无从区分：想「复跑一条慢红」只能手写恒真式
    `-m "slow or not slow"`，而恒真式无法表达「不要 sweep」，于是 45 min 的
    ladder 腿一起被拉进来（已实测踩过）。四个象限钉死，改表就必然红。
    """
    L = tl.LANES
    expect = {
        (False, False): {"fast", "all", "every"},        # 普通测试
        (True, False): {"daily", "all", "every"},        # 慢测试
        (False, True): {"fast", "sweep", "every"},       # sweep 但没标 slow
        (True, True): {"sweep", "every"},                # 既是 slow 又是 sweep
    }
    for (slow, sweep), want in expect.items():
        got = {name for name, expr in L.items()
               if _in_lane(expr, slow=slow, sweep=sweep)}
        assert got == want, \
            f"slow={slow} sweep={sweep}: lanes {sorted(got)} != {sorted(want)}"

    # 这两条是收敛的全部理由，单独点名（只改表不改语义时会先在这里红）。
    assert not _in_lane(L["all"], slow=False, sweep=True), \
        "`all` 必须排除 sweep，否则它和 `every` 没有区别"
    assert _in_lane(L["every"], slow=False, sweep=True), \
        "`every` 必须包含 sweep —— 它就是恒真式的合法名字"


def test_sweep_tests_are_a_subset_of_the_slow_tests() -> None:
    """`fast = not slow` 会把「sweep 但没标 slow」的腿算进去。

    今天这个象限是空的（唯一的 sweep 模块同时是 module-level slow），所以
    `make test-fast` 不会意外跑到 ladder。这个空集是**约定不是定理**——标记一改
    就没了——所以让 pytest 自己判：既然 sweep ⊆ slow，`sweep and not slow`
    必须一条都收不到（exit 5 = no tests collected）。
    """
    sweep_files = sorted(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("test_*.py")
        if "pytest.mark.sweep" in p.read_text(encoding="utf-8", errors="replace")
        and "__pycache__" not in p.parts
    )
    assert sweep_files, "一个 sweep 模块都没有了？marker 约定已变，重看道表"
    p = subprocess.run(
        [sys.executable, "-m", "pytest", *sweep_files,
         "--collect-only", "-q", "-m", "sweep and not slow"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=ROOT,
    )
    assert p.returncode == 5, (
        "sweep 但没标 slow 的测试出现了 ⇒ `fast = not slow` 会跑到 ladder 腿。"
        "要么给它加 slow、要么把 fast 改成 `not slow and not sweep`。\n"
        + (p.stdout or "")[-800:]
    )


def test_lane_names_match_the_places_that_spell_them() -> None:
    """道名是三处共用的词汇：pyproject 基线、Makefile 目标、runner 的 --lane。"""
    import tomllib

    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ini = cfg["tool"]["pytest"]["ini_options"]

    assert "not slow" in ini["addopts"], ini["addopts"]
    assert "no:xdist" in ini["addopts"], ini["addopts"]
    assert tl.LANES["fast"] == "not slow", \
        "addopts 的基线就是 fast 道；改一个必须改另一个"

    # 表里用到的 marker 名必须都已注册，否则 -m 静默选空集（看着像"全过了"）。
    markers = {m.split(":")[0].strip() for m in ini["markers"]}
    used = {w for e in tl.LANES.values() for w in e.split()} - {"and", "or", "not"}
    assert used <= markers, f"lane 表用了未注册的 marker: {used - markers}"

    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    # 只看生效的行：注释里引用旧写法（说明为什么废弃）是正当的。
    code = "\n".join(line.split("#", 1)[0] for line in makefile.splitlines())
    named = set(re.findall(r"--lane\s+(\w+)", code))
    assert named, "Makefile 里一个 --lane 都没了？"
    assert named <= set(tl.LANES), f"Makefile 用了未定义的道: {named - set(tl.LANES)}"

    # 反向：不许再把表达式手写进 Makefile 的 recipe。
    handwritten = re.findall(r"-m\s+[\"'](slow[^\"']*|not slow|sweep)[\"']", code)
    assert not handwritten, \
        f"Makefile 又手写 marker 表达式了：{handwritten} —— 改用 --lane"

    assert rts.pytest_lanes is tl, "runner 必须直接用这张表，不要复制一份"
    assert st.marker_for("full") == tl.LANES["every"], \
        "`--tier full` 是 every 的历史别名，不能各自定义"


def test_check_map_cli_reports_zero_orphans() -> None:
    """同一判据的 CLI 出口（`--check-map`）必须与库函数一致。"""
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "select_tests.py"),
                        "--check-map"], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "0 orphan" in p.stdout


def test_runner_plan_dedupes_and_defaults() -> None:
    """`plan_modules` 是纯函数 ⇒ 多目标、目录+成员去重、缺省全量都能不跑测试就判。"""
    solo = rts.plan_modules(["tests/dpm"])[0]
    both = rts.plan_modules(["tests/dpm", "tests/dpm/test_dpm_checkpoint.py"])[0]
    assert solo and both, "the dpm lane vanished from discovery"
    assert [str(p) for p in solo] == [str(p) for p in both], \
        "a directory plus a file inside it must not run that module twice"
    union = rts.plan_modules(["tests/dpm", "tests/misc"])[0]
    assert len(union) == len(solo) + len(rts.plan_modules(["tests/misc"])[0])
    assert len(rts.plan_modules([])[0]) == len(rts.plan_modules(["tests"])[0]), \
        "omitting the path must still mean the whole tests/ tree"
    assert rts.plan_modules(["tests/no_such_lane_xyz"])[1] == ["tests/no_such_lane_xyz"]


def test_runner_accepts_the_selectors_multi_target_command() -> None:
    """分层的出口是 `select_tests.py --run`，它一次交多个目标。

    实测的回归：runner 的 `path` 曾是 `nargs="?"`，多目标下 argparse 直接
    `unrecognized arguments` / exit 2 ⇒ 「选了却没跑」，而且退出码与「测试失败」
    (1) 和「无用例」(5) 都不同，日志里像是一次异常快的绿。这里按 stderr 的
    文本口径把它钉住：坏路径必须由本脚本自己点名，而不是被 argparse 拦在门外。
    """
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_tests_serialized.py"),
         "tests/dpm", "tests/no_such_file_xyz.py"],
        capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 2, p.stdout + p.stderr
    assert "unrecognized arguments" not in p.stderr, \
        "the runner rejects multi-target command lines again"
    assert "tests/no_such_file_xyz.py" in p.stderr, p.stderr


@pytest.mark.parametrize("broken_rule", ["narrow", "broad"])
def test_the_map_itself_is_bidirectional(broken_rule: str) -> None:
    """双向篡改探针：规则收到匹配不上任何东西、或宽到匹配一切，判据都要红。

    仓规（报告 §13.2）：只配单向的门，会在口径失去指向性之后继续报「看着对」。
    """
    original = list(st.SOURCE_RULES)
    try:
        if broken_rule == "narrow":
            # 把所有源码规则换成一条永不匹配的 ⇒ 任何改动都被判为 unmapped
            st.SOURCE_RULES[:] = [(r"^src/NEVER_MATCHES_THIS/$", ("ax",))]
            targets, _, forced = _targets(["src/LBM/LBM_ax/_flow.py"])
            assert forced, "窄到不匹配任何文件时，必须escalate成全量而不是静默少跑"
        else:
            # 一条匹配一切的规则 ⇒ 「ax 改动不该拉 dpm」必须变红
            st.SOURCE_RULES.insert(0, (r"^src/", tuple(st.LANES)))
            targets, _, _ = _targets(["src/LBM/LBM_ax/_flow.py"])
            assert "tests/dpm" in targets, "宽到匹配一切时本判据应能观测到过度选择"
    finally:
        st.SOURCE_RULES[:] = original
