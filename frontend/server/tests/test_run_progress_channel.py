"""P1-B2：进度通道的结构化钩子必须转正，正则兜底必须带 deadline。

求解器日志里任何含 "step" 的数字行都会被 ``RE_STEP`` 吃掉 —— 今天没炸只是
因为措辞凑巧受控。所以结构化钩子是唯一正式通道，正则只是限期兜底。
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from server.schemas import RunStatus
from server.services import run_manager
from server.services.run_manager import Run


def _run() -> Run:
    return Run(run_id="t", case_id="c", config_path="/tmp/c.yaml", request={})


def test_hook_line_marks_structured_channel():
    """__LBM_PROGRESS__ 行 => progress_mode == "hook"，且不打 legacy 告警。"""
    r = _run()
    r.add_log('__LBM_PROGRESS__ {"step": 12, "total": 100, "t": 0.001, "mlups": 3.5}')
    assert r.progress_mode == "hook"
    assert r.progress.step == 12
    assert r.progress.total_steps == 100
    assert not any("legacy" in l.text for l in r.logs)


def test_legacy_line_warns_once_per_run():
    """正则兜底第一次命中 => 一条 WARN（且只一条），后续不再刷屏。"""
    r = _run()
    r.add_log("step 10 / 100  MLUPS=2.5")
    r.add_log("step 20 / 100  MLUPS=2.6")
    r.add_log("step 30 / 100  MLUPS=2.7")

    assert r.progress_mode == "legacy"
    assert r.progress.step == 30
    warns = [l for l in r.logs if l.level == "WARN" and "legacy" in l.text]
    assert len(warns) == 1, f"告警应为每条 run 一次，实际 {len(warns)} 条"
    # 告警里必须写明迁移 deadline，否则「限期」是句空话
    assert run_manager.LEGACY_PROGRESS_DEADLINE.isoformat() in warns[0].text


def test_plain_log_line_does_not_flame_the_run_as_legacy():
    """普通日志行不该把 run 判成 legacy —— 只有正则真的取到了进度才算回落。"""
    r = _run()
    r.add_log("Simulation initializing")
    r.add_log("loading config")
    assert r.progress_mode is None


def test_legacy_fallback_has_not_expired():
    """deadline 的强制函数：过期后这条测试会红，逼人删掉兜底而不是无限续期。"""
    today = datetime.now(timezone.utc).date()
    assert today <= run_manager.LEGACY_PROGRESS_DEADLINE, (
        f"legacy 正则兜底已于 {run_manager.LEGACY_PROGRESS_DEADLINE} 到期 —— 删除它，"
        "或把求解器补上 __LBM_PROGRESS__ 后重新定 deadline"
    )
    assert isinstance(run_manager.LEGACY_PROGRESS_DEADLINE, date)


def test_run_status_unaffected_by_channel():
    """通道只是诊断信息，不改变运行状态机。"""
    r = _run()
    r.add_log("step 5 / 10")
    assert r.status is RunStatus.idle
