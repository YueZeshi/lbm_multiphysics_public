"""vtk 落盘节奏的门：`interval` 的口径是**物理秒**，越界=永不落场。

病灶记在 AGENTS R53：家族从 dt=1 时代继承了 10000/20000/100000/150000，而
`exportInterval = int(interval/lb.dt)` 只在 `tLattice % exportInterval == 0` 落盘
⇒ DT=1e-3 的腿上那是 1 万～15 万**秒** ≫ endTime ⇒ 除 step-0 外一个场都不写。
代价已经付过一次：对标跑完才发现「结论无法事后复核」。

本门钉四件事：
  1. 语料（**三种格式一起**，不是只有 ax）里不再有**意外**越界：跟踪集、递归、按解析值判；
  2. 刻意的「这腿不要场」（本仓写法 interval >= 1e6）不许被工具吃掉 —— 这是一条
     保护性负腿，没有它，任何把越界一律改小的自动化都会在下次触碰时摧毁那些腿的意图；
  3. 判据本身有牙（种一份越界的必须被点到）；
  4. 运行期的提示函数（`LBM.config._vtk_cadence.vtk_cadence_advice`）给出可执行替换值，
     且对「帧序列」与「刻意不落场」两种合法写法都不误报 —— 光有语料门不够，新写的
     临时配置不经过 git 语料，必须在加载时也被点名。

修工具 = `scripts/experiments/fix_vtk_interval_cadence.py`（幂等、文本外科、
改完重新判定一次）。顺带纠正一条被当成阻塞前提的记载：P7 重跑**不**被这条阻塞，
te/char/T_eff 读的是 `*_S_global_integral.csv` 采样序列而不是 VTK 场 —— 修 interval
买的是「跑完之后还能复核」。

零 Taichi、默认道。
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest
from config_corpus import load, shipped_configs
from ruamel.yaml import YAML

from LBM.config._vtk_cadence import vtk_cadence_advice

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "fix_vtk_interval_cadence.py"
_yaml = YAML(typ="safe")
SUPPRESSION = 1e6


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("fix_vtk_interval_cadence", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_cfg(path: pathlib.Path):
    cfg = load(path)
    return cfg if isinstance(cfg, dict) else None


def _run_and_interval(cfg: dict) -> tuple[float | None, float | None]:
    """独立第二实现（不复用工具的谓词）：(run_seconds, vtk interval)。"""
    tc = cfg.get("timeControl") or {}
    dt = tc.get("DT")
    if not isinstance(tc, dict) or dt is None:
        return None, None
    dt = float(dt)
    if tc.get("endTime") is not None:
        run = float(tc["endTime"])
    elif tc.get("steps") is not None:
        run = float(tc["steps"]) * dt
    else:
        return None, None
    oc = (cfg.get("outputControl") or {}).get("vtk") or {}
    if not isinstance(oc, dict) or oc.get("interval") is None:
        return None, None
    return run, float(oc["interval"])


def test_the_tool_sees_a_real_denominator(tool):
    paths = tool.tracked_configs()
    recounted = [p for p in shipped_configs()
                 if _run_and_interval(_read_cfg(p) or {})[0] is not None]
    assert len(paths) >= 100, (
        f"只读到 {len(paths)} 份带 timeControl+vtk.interval 的配置：语料口径断了"
        "（空普查不能出绿色读数）")
    assert len(paths) == len(recounted), (
        "工具的过滤器与语料解析读到的集合不一致"
        f"（工具 {len(paths)} vs 语料 {len(recounted)}）")


def test_no_accidental_over_long_interval_remains():
    """判据用**独立写法**重述一遍，不复用工具的谓词。

    这里要的就是第二份实现：工具说「0 个越界」时，另一个口径必须也数出 0。
    （同一判据的抄本会各自漂移是台账 A38；但「工具自证」和「语料自证」是两回事，
    后者才能抓住工具本身的失明。）
    """
    overruns = []
    for path in shipped_configs():
        run, interval = _run_and_interval(_read_cfg(path) or {})
        if run is None or interval is None:
            continue
        if run and interval > run and interval < SUPPRESSION:
            overruns.append((path.name, interval, run))
    assert not overruns, (
        f"{len(overruns)} 份配置的 vtk interval 比整趟 run 还长 ⇒ 除 step-0 外"
        f"永不落场（R53 的病灶复活）：{overruns[:5]}")


def test_deliberate_suppression_is_respected(tool):
    """负腿：本仓「这腿不要场」的写法必须**不被**工具改写。

    没有这条，任何「越界一律改小」的自动化都会在下次运行时摧毁那些腿的意图
    （探针/诊断腿故意不落场，省磁盘也省时间）。
    """
    suppressed = []
    for path in shipped_configs():
        _run, interval = _run_and_interval(_read_cfg(path) or {})
        if interval is not None and interval >= SUPPRESSION:
            suppressed.append(path.name)
    assert suppressed, (
        "语料里一份刻意不落场的配置都没有：要么豁免写法变了，要么这条负腿成装饰")
    named = {p.name for p, _run, _old, _new in tool.offenders(10)}
    assert not (named & set(suppressed)), (
        f"工具把刻意抑制的腿也算进去了：{sorted(named & set(suppressed))[:4]}")


def test_the_detector_has_teeth(tool, tmp_path, monkeypatch):
    """种一份越界的必须被点名，种一份在跑内的不许被点名。

    用合成配置而不是改某份真实腿的文本 —— 依赖 `interval: 60` 这种锚点会随语料演化
    变成装饰（本仓教训：判据的锚要么是自己的输入，要么就得跟着语料一起腐化）。
    """
    def write(name: str, interval: float) -> pathlib.Path:
        path = tmp_path / name
        path.write_text(
            "basic:\n"
            "  axisym: true\n"
            "timeControl:\n"
            "  DT: 1.0e-3\n"
            "  endTime: 600.0\n"
            "outputControl:\n"
            "  vtk:\n"
            f"    interval: {interval:g}\n",
            encoding="utf-8")
        return path

    bad = write("planted_overlong.yaml", 9e5)
    within = write("planted_within.yaml", 60.0)
    suppressed = write("planted_no_fields.yaml", 1e8)

    monkeypatch.setattr(tool, "tracked_configs", lambda: [bad])
    hit = tool.offenders(10)
    assert [p.name for p, *_ in hit] == ["planted_overlong.yaml"], (
        "越界的没被点名 -> 工具失明")
    assert hit[0][3] < hit[0][1], "新节奏没落到 run 之内"

    monkeypatch.setattr(tool, "tracked_configs", lambda: [within])
    assert tool.offenders(10) == [], "跑内的也被点名 -> 判据在报「文件存在」而不是越界"

    monkeypatch.setattr(tool, "tracked_configs", lambda: [suppressed])
    assert tool.offenders(10) == [], "刻意不落场的腿被改写 -> 豁免失效"


def test_runtime_advice_names_the_key_and_a_usable_value():
    """加载期提示：必须点名键、单位、实际帧数，并给出可直接抄的替换值。"""
    text = vtk_cadence_advice(20000.0, 45.0, 1e-3)
    assert text is not None, "20000 秒的 interval 在 45 秒腿上没被判为越界"
    assert "outputControl.vtk.interval" in text
    assert "SECONDS" in text
    assert "step 0 only" in text
    assert "4.5" in text, f"没给出 endTime/10 的替换值：{text}"
    assert f"{SUPPRESSION:g}" in text, "没告诉用户「刻意不落场」的写法"
    assert "fix_vtk_interval_cadence.py" in text, "没指路修工具"


def test_runtime_advice_accepts_both_legal_conventions():
    """帧序列（interval <= run）与刻意不落场（>= 1e6）都不许误报。"""
    assert vtk_cadence_advice(4.5, 45.0, 1e-3) is None
    assert vtk_cadence_advice(45.0, 45.0, 1e-3) is None
    assert vtk_cadence_advice(SUPPRESSION, 45.0, 1e-3) is None
    # 不判：没有可比的跑长（--check-config 式装载）
    assert vtk_cadence_advice(20000.0, 0.0, 1e-3) is None
    # 有牙：刚过界一点点也算越界
    assert vtk_cadence_advice(46.0, 45.0, 1e-3) is not None
