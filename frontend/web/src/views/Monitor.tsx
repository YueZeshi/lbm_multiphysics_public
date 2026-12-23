/** 运行监控: progress hero + 累计历史图表（进度/速度/收敛） + live logs + resource bars + controls + diagnostics. */
/** Role: WS 附着/连接/重连、进度与日志状态机、启停与 AOT 动作的编排层；
 *  展示块拆至 views/monitor/（ProgressHero/LogPane/ResourceCards/
 *  AotCard/RunList/DiagTable/MiniChart），纯函数在 monitor/model.ts。
 *  Callers: App.tsx（路由 /monitor）。
 *
 *  为什么拆：原文件 810 行，混合 hook/effect 编排与六块展示 UI
 *  （甲方评审 P1-10，远超 500 行红线）。
 *  effect 顺序与原文件逐条一致（AOT 清单 → AOT 轮询 → 运行列表 → 硬件探测
 *  → 运行附着 → WS 连接 → 日志滚动 → 秒表）：WS 附着 effect 与 WS 连接
 *  effect 的先后是修过的真实场景，不许换序。
 */
import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import { api, openRunSocket, type RunSocket } from "../lib/api";
import { t } from "../lib/i18n";
import { useCases } from "../lib/caseContext";
import type { AotCheckResult, AotStatus, LogLine, RunProgress, RunStatus, RunSummary, SystemInfo, WsMessage } from "../lib/types";
import { Button, Card } from "../components/ui/primitives";
import { useConfirm, useToast } from "../components/ui/feedback";
import { decimate, seedHistoryFromLogs, type HistPoint } from "../lib/runHistory";
import { fmtExpr, diagToneOf, type DiagTone } from "./monitor/model";
import { AotCard } from "./monitor/AotCard";
import { DiagTable } from "./monitor/DiagTable";
import { LogPane } from "./monitor/LogPane";
import { ProgressHero } from "./monitor/ProgressHero";
import { ResourceCards } from "./monitor/ResourceCards";
import { RunList } from "./monitor/RunList";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function Monitor() {
  const { activeCase, refresh, cases } = useCases();
  const params = useParams();
  const [runId, setRunId] = useState<string | null>(params.runId ?? null);
  const [progress, setProgress] = useState<RunProgress | null>(null);
  const [logs, setLogs] = useState<LogLine[]>([]);
  /** 累计历史：从仿真时间 0 起的进度/速度/收敛曲线 */
  const [history, setHistory] = useState<HistPoint[]>([]);
  const [busy, setBusy] = useState(false);
  const [sys, setSys] = useState<SystemInfo | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const wsRef = useRef<RunSocket | null>(null);
  // 套接字断开 ≠ 求解器停手：没有这个状态，掉线后的页面会停在最后一条
  // 进度上不动，看起来像在算（真实事故形状）。
  const [wsDown, setWsDown] = useState(false);
  const logBox = useRef<HTMLDivElement>(null);
  /** 日志贴底判定（P1-8）：距底 <40px 才自动滚动；用户上滚查阅历史时不抢滚。 */
  const atBottom = useRef(true);
  const [jumpBottom, setJumpBottom] = useState(false);

  // ── AOT 工件：清单摘要 + 导出/校验动作（导出走后台子进程，轮询状态） ──
  const [aot, setAot] = useState<AotStatus | null>(null);
  const [aotArch, setAotArch] = useState<string>("cpu");
  const [aotBusy, setAotBusy] = useState(false);
  const [aotCheck, setAotCheck] = useState<AotCheckResult | null>(null);
  const [aotCheckBusy, setAotCheckBusy] = useState(false);
  // 反馈统一走全局 toast：原生 alert 与全站视觉语言冲突且阻塞主线程
  const toast = useToast();
  const confirmAsk = useConfirm();
  const refreshAot = () => {
    if (!activeCase) return;
    // 静默理由：AOT 是可选功能，卡片本身有「未导出」空态
    api.aotStatus(activeCase.id).then(setAot).catch(() => setAot(null));
  };
  useEffect(refreshAot, [activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    // 导出进行中：2s 轮询直到子进程退出（active_run 消失）
    if (!aot?.active_run) return;
    const timer = setInterval(refreshAot, 2000);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [aot?.active_run?.run_id]);
  const exportAot = async () => {
    if (!activeCase) return;
    setAotBusy(true);
    setAotCheck(null);
    try {
      await api.exportAot(activeCase.id, aotArch);
      refreshAot();
    } catch (e) {
      toast(errText(e), "error");
    } finally {
      setAotBusy(false);
    }
  };
  const checkAot = async () => {
    if (!activeCase) return;
    setAotCheckBusy(true);
    try {
      setAotCheck(await api.aotCheck(activeCase.id));
    } catch (e) {
      setAotCheck({ ok: false, message: errText(e) });
    } finally {
      setAotCheckBusy(false);
    }
  };

  // ── 多任务管理：所有运行（跨算例），点击切换附着 ──
  const refreshRuns = () => {
    api.listRuns().then(setRuns).catch((e) => {
      setRuns([]);
      toast(t("运行列表加载失败：{msg}", { msg: String(e?.message ?? e) }), "error");
    });
  };
  const caseName = (cid: string) => cases.find((c) => c.id === cid)?.name ?? cid.slice(0, 6);
  useEffect(refreshRuns, [activeCase?.id]);

  // 真实硬件能力：不再写死 "RTX 4090" —— 探测不到就显示「未检测到」。
  useEffect(() => {
    // 静默理由：资源卡有「检测中…/未检测到」空态，与失败等价
    api.systemInfo().then(setSys).catch(() => setSys(null));
  }, []);

  // 求解器在服务端持续运行，页面切换不会中断它；回到本页（或切换算例）时，
  // 自动附着到该算例最近一次运行，恢复进度与日志视图。
  useEffect(() => {
    if (!activeCase) return;
    api
      .listRuns()
      .then((runs) => {
        const cur = runId ? runs.find((r) => r.run_id === runId) : undefined;
        if (cur && cur.case_id === activeCase.id) return; // 已附着当前算例的运行
        const mine = runs.find((r) => r.case_id === activeCase.id);
        setRunId(mine ? mine.run_id : null);
      })
      // 静默理由：附着失败时运行列表仍可手动点选，不打断当前页面
      .catch((e) => console.warn("[Monitor] 运行附着失败，可手动点选", e));
  }, [runId, activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (runId) connect(runId);
    // close() 会一并禁止重连 —— 卸载/切运行时不能有孤儿定时器继续拉连接
    return () => wsRef.current?.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);

  // 仅贴底时自动滚动（P1-8）：运行中每秒多条日志，无条件抢滚会让上滚
  // 查阅历史的用户被持续拽回底部，长日志不可读。
  useEffect(() => {
    if (atBottom.current && logBox.current) logBox.current.scrollTop = logBox.current.scrollHeight;
  }, [logs]);

  const onLogScroll = () => {
    const el = logBox.current;
    if (!el) return;
    const near = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    atBottom.current = near;
    setJumpBottom(!near);
  };

  const jumpToBottom = () => {
    const el = logBox.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    atBottom.current = true;
    setJumpBottom(false);
  };

  const connect = (rid: string) => {
    setLogs([]);
    setHistory([]);
    setProgress(null);
    setWsDown(false);
    const sock = openRunSocket(rid, (msg: WsMessage) => {
      if (msg.type === "snapshot") {
        const snap = msg.data as { progress: RunProgress; logs: LogLine[] };
        setProgress(snap.progress);
        // 刷新/重连：从日志里的进度行重建累计历史（曲线从 t=0 起）
        setHistory(seedHistoryFromLogs(snap.logs ?? []));
        setLogs(snap.logs);
      } else if (msg.type === "progress") {
        const p = msg.data as RunProgress;
        setProgress(p);
        setHistory((h) => {
          const t = p.sim_time ?? 0;
          const w = Date.now() / 1000;
          const du = p.du ?? null;
          const last = h[h.length - 1];
          if (last && Math.abs(last.t - t) < 1e-9) {
            // 同一仿真时刻的刷新：原地更新最后一点
            const nh = h.slice();
            nh[nh.length - 1] = { t, w, pct: p.percent, mlups: p.mlups, du };
            return nh;
          }
          if (last && t < last.t) return h; // 时间倒退（重启）不回填
          return decimate([...h, { t, w, pct: p.percent, mlups: p.mlups, du }]);
        });
      } else if (msg.type === "log") {
        setLogs((l) => [...l.slice(-399), msg.data as LogLine]);
      } else if (msg.type === "status") {
        const r = msg.data as { status: RunStatus };
        setProgress((p) => (p ? { ...p, status: r.status } : p));
        // 运行结束（含停止）会同步算例状态，刷新上下文让其他页面立即看到
        if (["finished", "failed", "killed"].includes(r.status)) refresh();
        refreshRuns();
      }
    }, (state) => setWsDown(state !== "open"));
    wsRef.current = sock;
  };

  const start = async () => {
    if (!activeCase) return;
    setBusy(true);
    try {
      const run = await api.startRun(activeCase.id, "production");
      setRunId(run.run_id);
    } catch (e) {
      // 启动失败必须可见（P0-3）：求解器缺失 / 配置被拒时对齐 stop() 的写法，
      // 否则用户看到的是「点了启动 → 没有任何变化」的死寂
      toast(t("启动仿真失败：{msg}", { msg: errText(e) }), "error");
    } finally {
      setBusy(false);
    }
  };

  const stop = async () => {
    if (!runId) return;
    // 停跑前确认（P1-2）：求解器在跑时误触 = 整个运行报废
    if (
      !(await confirmAsk({
        message: t("确定停止当前运行？求解器进程将被终止，已写入磁盘的帧会保留。"),
        confirmLabel: t("紧急停止"),
        danger: true,
      }))
    )
      return;
    // 停止失败必须可见：用户以为停下来了，进程其实还在烧 CPU
    await api.stopRun(runId).catch((e) =>
      toast(t("停止运行失败：{msg}", { msg: String(e?.message ?? e) }), "error"),
    );
  };

  const status = progress?.status ?? activeCase?.status ?? "idle";
  const isRunning = status === "running" || status === "starting";

  // 运行中每秒跳一次，驱动「编译中 · 已用时 Xs」实时显示
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!isRunning) return;
    const timer = setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => clearInterval(timer);
  }, [isRunning]);

  const statusLabel: Record<string, string> = {
    idle: t("未启动"),
    starting: t("启动中…"),
    running: t("运行中"),
    paused: t("已暂停"),
    finished: t("已完成"),
    failed: t("运行失败"),
    killed: t("已终止"),
  };

  // 诊断三态。旧实现写的是 Number.isFinite(progress.vmax)：vmax 在首条进度
  // 行到达前恒为 null，而 Number.isFinite(null) === false ⇒ 只要一启动就报
  // 「异常」；rho 又被 `?? 0` 兜成立即「正常」，两头都不对。
  // 正确语义：未采集 = 中性；确凿的非有限值（或后端 nonfinite 标志）= 异常。
  const nanState: { text: string; tone: DiagTone } = (() => {
    if (!progress) return { text: "—", tone: "neutral" };
    if (progress.nonfinite) return { text: "异常", tone: "warn" };
    const vals = [progress.rho, progress.vmax, progress.tmax].filter(
      (v): v is number => v != null,
    );
    if (vals.length === 0) return { text: "未采集", tone: "neutral" };
    return vals.every((v) => Number.isFinite(v))
      ? { text: "正常", tone: "success" }
      : { text: "异常", tone: "warn" };
  })();

  // 诊断行只列后端真有数据源的量。旧实现末尾两行「质量守恒 / 能量守恒」
  // 恒为「未采集」——没有数据源的量就该从界面上消失，常驻占位是把欠账
  // 公示给用户。稳态模式下 du/dT 由进度钩子提供，有值才挂载这一行。
  const diagRows: [string, string, DiagTone][] = [
    ["残差 ‖Δρ‖∞", fmtExpr(progress?.rho), diagToneOf(progress?.rho)],
    ["|u| max", fmtExpr(progress?.vmax), diagToneOf(progress?.vmax)],
    ["NaN / Inf 检测", nanState.text, nanState.tone],
  ];
  if (progress?.tmax != null && Number.isFinite(progress.tmax)) {
    diagRows.push(["T max", `${progress.tmax.toFixed(0)} K`, diagToneOf(progress.tmax)]);
  }
  if (progress?.du != null && Number.isFinite(progress.du)) {
    diagRows.push([t("稳态 |Δu|"), fmtExpr(progress.du), diagToneOf(progress.du)]);
  }
  if (progress?.dT != null && Number.isFinite(progress.dT)) {
    diagRows.push([t("稳态 |ΔT|"), fmtExpr(progress.dT), diagToneOf(progress.dT)]);
  }

  // 预计结束：eta_s 非有限时不能拿去构造 Date（会得到 Invalid Date）。
  const etaS = progress?.eta_s;
  const hasEta = etaS != null && Number.isFinite(etaS) && etaS > 0;
  const phaseElapsed =
    progress?.phase_since != null && Number.isFinite(progress.phase_since)
      ? Math.max(0, Math.floor(nowSec - progress.phase_since))
      : null;

  return (
    <div className="flex h-full flex-col gap-4 overflow-y-auto p-5 xl:flex-row xl:overflow-hidden">
      {/* ── main column ── */}
      <div className="flex min-w-0 flex-1 flex-col gap-4">
        <ProgressHero
          progress={progress}
          history={history}
          status={status}
          isRunning={isRunning}
          wsDown={wsDown}
          phaseElapsed={phaseElapsed}
          hasEta={hasEta}
          etaS={etaS}
          busy={busy}
          activeCase={activeCase}
          stop={stop}
          start={start}
          statusLabel={statusLabel}
        />

        <LogPane
          logs={logs}
          logBox={logBox}
          onLogScroll={onLogScroll}
          jumpBottom={jumpBottom}
          jumpToBottom={jumpToBottom}
        />
      </div>

      {/* ── side column ── */}
      <div className="flex w-full shrink-0 flex-col gap-4 xl:w-[400px] 2xl:w-[460px] xl:overflow-y-auto">
        <ResourceCards sys={sys} progress={progress} />

        <Card title={t("控制")}>
          {isRunning ? (
            <>
              <p className="mb-2 text-xs text-ink-dim">
                {t("求解器以后台子进程运行 — 停止会发送 SIGTERM，已写入磁盘的帧会保留。")}
              </p>
              <Button kind="danger" className="w-full" onClick={stop}>
                {t("紧急停止")}
              </Button>
            </>
          ) : runId ? (
            <p className="text-xs text-ink-dim">
              {t("上次运行")} {statusLabel[status] ?? status} — {t("顶部可重新启动。")}
            </p>
          ) : (
            <p className="text-xs text-ink-dim">
              {t("点击「启动仿真」开始 — 求解器以后台子进程运行，日志与进度实时显示。")}
              {progress?.total_steps
                ? ` ${t("本算例共 {n} 步。", { n: progress.total_steps.toLocaleString() })}`
                : ""}
            </p>
          )}
        </Card>

        <AotCard
          aot={aot}
          aotArch={aotArch}
          setAotArch={setAotArch}
          aotBusy={aotBusy}
          exportAot={exportAot}
          aotCheck={aotCheck}
          aotCheckBusy={aotCheckBusy}
          checkAot={checkAot}
          activeCase={activeCase}
        />

        <RunList
          runs={runs}
          runId={runId}
          setRunId={setRunId}
          caseName={caseName}
          statusLabel={statusLabel}
        />

        <DiagTable diagRows={diagRows} />
      </div>
    </div>
  );
}
