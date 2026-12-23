"""`tests/config_corpus.py` 的门 —— 「在役语料」这个口径本身必须有牙。

这里测的不是某个配置对不对，而是**谁来定义「全部在役配置」**。三条红
（`test_yaml_units_si` / `test_ax_species_property_rejection::L3` /
`test_fluid_radiation_surface_parity::L4`）都是同一支本地未跟踪残件
`configs/my_case.yaml` 造成的：它们按工作树 glob 读，而 reachability 那族按
`git ls-files` 读。两份口径各自的错向相反（工作树 = 多算未跟踪、非递归 = 少算
`configs/studies/**`），所以必须有一枚门钉住「只有一份定义」。

零 Taichi、零场分配、默认道。
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest
from config_corpus import shipped_configs, shipped_relpaths

_ROOT = Path(__file__).resolve().parents[2]


# ─────────────────────────── 分母与递归可见性 ───────────────────────────

def test_the_tracked_corpus_has_a_denominator():
    paths = shipped_configs(root=_ROOT)
    assert len(paths) >= 200, (
        f"跟踪集只读到 {len(paths)} 份配置 —— 分母掉下 200 通常意味着 git 视角"
        "变了或扫描集为空；空普查不能出绿色读数")


def test_nested_study_configs_are_visible():
    """非递归 glob 曾静默看不见 configs/studies/** —— 那正是它漏掉主力腿的地方。"""
    rel = shipped_relpaths(root=_ROOT)
    nested = {r for r in rel if r.count("/") >= 2}
    assert len(nested) >= 20, (
        f"递归集里只有 {len(nested)} 份嵌套配置：configs/studies/** 又不可见了")
    assert any(r.startswith("configs/studies/ax_bed_sweep/") for r in nested), (
        "本支恢复的 11 条灵敏性腿不在跟踪集里：它们要么被删，要么没提交")


# ─────────────────────────── 口径本身有牙 ───────────────────────────

def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=corpus-test",
                    "-c", "user.email=corpus@test.invalid", *args],
                   cwd=str(repo), check=True, capture_output=True)


def test_untracked_is_invisible_and_nested_is_visible(tmp_path):
    """隔离 git 仓库里同时验两个方向：未跟踪必须看不见，嵌套跟踪必须看得见。

    拿真仓库做这件事会往 configs/ 里落临时文件，而串行快道正在并发扫 configs/ ——
    所以用 tmp_path 自建仓库，判据更强（口径可证），且不污染语料。
    """
    (tmp_path / "configs" / "studies").mkdir(parents=True)
    (tmp_path / "configs" / "tracked_top.yaml").write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "configs" / "scratch.yaml").write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "configs" / "studies" / "tracked_nested.yaml").write_text(
        "a: 1\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "configs/tracked_top.yaml", "configs/studies")
    _git(tmp_path, "commit", "-q", "-m", "corpus fixture")

    rel = shipped_relpaths(root=tmp_path)
    assert rel == {"configs/tracked_top.yaml", "configs/studies/tracked_nested.yaml"}, (
        f"读到的集合是 {sorted(rel)} —— 未跟踪的 scratch.yaml 混进来了，"
        "或者嵌套跟踪项被非递归口径吞掉了")


def test_an_unusable_corpus_raises_instead_of_reported_green(tmp_path):
    """git 用不了 / 集合为空 ⇒ 响亮抛出，不许静默退回工作树 glob。"""
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "only_on_disk.yaml").write_text("a: 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        shipped_configs(root=tmp_path, subdir="configs")   # 无 .git 仓库
    _git(tmp_path, "init", "-q")
    with pytest.raises(RuntimeError):
        # 仓库可用但没有任何跟踪项：读不到东西就不是判据
        shipped_configs(root=tmp_path, subdir="configs")


# ─────────────────────── 防止第二份口径重新长出来 ───────────────────────

_RETIRED_ENUMERATORS = {"tests/core/test_yaml_units_si.py",
                        "tests/core/test_fluid_radiation_surface_parity.py",
                        "tests/axisym/test_ax_species_property_rejection.py",
                        "tests/core/test_ax_fixture_operating_point.py",
                        "tests/core/test_ax_unwired_knob_seals.py"}


def _calls_shipped_configs(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fname = (getattr(node.func, "id", None)
                     or getattr(node.func, "attr", None))
            if fname in {"shipped_configs", "shipped_relpaths"}:
                return True
    return False


def test_the_rewritten_gates_use_the_single_corpus_definition():
    """被改写的四道门必须走同一个口径，且不许再自带 configs 的 glob。

    只查「用了 helper」会漏掉同文件里另一处 glob —— 那正是 A38 的形状（一个判据
    两份抄本，改了一份）。所以两条判据同时上。种回腿：把 helper 调用摘掉必须被抓到
    （见 test_the_positive_leg_has_teeth）。
    """
    for rel in _RETIRED_ENUMERATORS:
        path = _ROOT / rel
        assert path.is_file(), f"{rel} 不见了：改判据之前先确认对象还在"
        assert _calls_shipped_configs(path), (
            f"{rel} 不再调用 shipped_configs() —— 口径又要分叉了")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fname = (getattr(node.func, "id", None)
                         or getattr(node.func, "attr", None))
                if fname in {"glob", "rglob", "listdir", "iterdir"}:
                    args = [a.value for a in node.args
                            if isinstance(a, ast.Constant)]
                    if any(isinstance(a, str) and ".yaml" in a for a in args):
                        pytest.fail(
                            f"{rel}:{node.lineno} 仍自带 *.yaml 的目录枚举："
                            "工作树口径会把未跟踪残件算进在役集")


def test_the_positive_leg_has_teeth(tmp_path):
    """把 helper 调用从副本里摘掉，探测器必须说「没调用」—— 否则正向腿是恒真。"""
    src = (_ROOT / "tests/core/test_yaml_units_si.py").read_text(encoding="utf-8")
    stripped = src.replace("shipped_configs(", "_retired_glob_scan(")
    assert stripped != src, "锚点没命中：正向腿此刻测的东西没有内容"
    probe = tmp_path / "copy.py"
    probe.write_text(stripped, encoding="utf-8")
    assert not _calls_shipped_configs(probe), "摘掉 helper 之后仍被认成「在用语料口径」"
