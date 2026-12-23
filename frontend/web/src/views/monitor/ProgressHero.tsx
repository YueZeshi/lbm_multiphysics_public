/** 监控页的进度 hero 卡（从 views/Monitor.tsx 拆出，P1-10）。
 *
 *  Role: 进度百分比 / 已运行秒数 / 步数 / MLUPS / JIT 编译读数 + 进度条，
 *        累计历史三张小倍数图（进度 / 速度 / 收敛），启停与 ETA 芯片。
 *  Callers: views/Monitor.tsx（主栏第一张卡）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。本组件纯展示 + start/stop 回调，
 *  props 名与原文件局部变量逐字一致。
 */
import { getLang, t } from "../../lib/i18n";
import type { CaseSummary, RunProgress } from "../../lib/types";
import { Button, Card, Chip, ProgressBar } from "../../components/ui/primitives";
import { MC_W, histPath, type HistPoint } from "../../lib/runHistory";
import { LOCALE_BY_LANG, num } from "./model";
import { MiniChart } from "./MiniChart";

/** hero 卡的全部输入：进度/历史数据 + 运行态 + 启停回调。 */
export interface ProgressHeroProps {
  progress: RunProgress | null;
  history: HistPoint[];
  status: string;
  isRunning: boolean;
  wsDown: boolean;
  phaseElapsed: number | null;
  hasEta: boolean;
  etaS: number | null | undefined;
  busy: boolean;
  activeCase: CaseSummary | null;
  stop: () => void;
  start: () => void;
  statusLabel: Record<string, string>;
}

export function ProgressHero({
  progress,
  history,
  status,
  isRunning,
  wsDown,
  phaseElapsed,
  hasEta,
  etaS,
  busy,
  activeCase,
  stop,
  start,
  statusLabel,
}: ProgressHeroProps) {
  return (
    <Card className="!px-6 !py-5">
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="h-4 w-4 rounded-chip bg-primary-soft" />
          <span className="text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("进度")}</span>
          <Chip tone={isRunning ? "warn" : "neutral"}>{statusLabel[status] ?? status}</Chip>
          {wsDown && isRunning && (
            <Chip tone="warn">{t("实时连接已断开，进度可能停止刷新")}</Chip>
          )}
        </div>
        <div className="flex items-center gap-2">
          {isRunning && progress?.phase && (
            <Chip tone="warn">
              <span className="mr-1.5 inline-block h-2 w-2 animate-pulse rounded-full bg-warn align-middle" />
              {t(progress.phase)}
              {phaseElapsed != null ? ` · ${t("已用时")} ${phaseElapsed}s` : ""}
            </Chip>
          )}
          {isRunning ? (
            <>
              <Chip tone="warn">
                {hasEta
                  ? `${progress?.steady ? t("预计最晚结束") : t("预计结束")} ${new Date(Date.now() + (etaS as number) * 1000).toLocaleTimeString(LOCALE_BY_LANG[getLang()], { hour: "2-digit", minute: "2-digit", second: "2-digit" })} · ${t("还剩")} ${Math.max(1, Math.round((etaS as number) / 60))} ${t("分")}`
                  : t("计算中…")}
              </Chip>
              <Button kind="danger" onClick={stop}>
                {t("■ 紧急停止")}
              </Button>
            </>
          ) : (
            <Button kind="primary" disabled={!activeCase || busy} onClick={start}>
              {busy ? t("启动中…") : t("启动仿真")}
            </Button>
          )}
        </div>
      </div>
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:gap-6">
        <div>
          <div className="font-mono text-[64px] font-bold leading-none text-ink">
            {num(progress?.percent).toFixed(1)}%
          </div>
          {/* 单位各归各行（审计 P2-9 #5）：整改前是
              「已运行 12.3 / 100.0 s」—— 尾部的 s 同时挂在两个数字上，
              且 end_time 缺失时会回落到 activeCase.steps（步数当秒数用），
              读数直接失真。现在秒、步、吞吐各占一行，缺省显示 —。 */}
          <div className="mt-1 text-[13px] text-ink-mute">
            {t("已运行")} {num(progress?.sim_time).toFixed(1)} {t("物理时长")}{" "}
            {progress?.end_time != null ? num(progress.end_time).toFixed(1) : "—"} s
          </div>
          <div className="font-mono text-[12px] text-ink-dim">
            {t("步数")} {num(progress?.step).toLocaleString()} /{" "}
            {progress?.total_steps ? num(progress.total_steps).toLocaleString() : "—"}
          </div>
          <div className="font-mono text-[11px] text-ink-dim">
            MLUPS {progress ? num(progress.mlups).toFixed(2) : "—"}
            {progress?.compile_s != null
              ? ` · ${t("JIT 编译 {n} s", { n: num(progress.compile_s).toFixed(2) })}`
              : ""}
          </div>
          <div className="mt-2 w-56">
            <ProgressBar value={num(progress?.percent)} />
          </div>
        </div>
        <div className="min-w-0 flex-1">
          {history.length >= 2 ? (() => {
            // 小倍数：进度 / 速度 / 收敛各占一张，各带真实上下界。
            // 旧实现把 %（0-100）、MLUPS（0-max）、log10|Δu|（-12~-6）
            // 三个量纲叠在同一隐式坐标里，既无轴也无刻度 —— 「绿线在
            // 紫线上方」不携带任何可解读信息，且 preserveAspectRatio=
            // "none" 还会让线宽随容器宽度变形。
            const w0 = history[0].w;
            const w1 = Math.max(history[history.length - 1].w, w0 + 1e-6);
            const span = Math.max(w1 - w0, 1e-6);
            const X = (w: number) => ((w - w0) / span) * MC_W;
            const mlupsMax = Math.max(...history.map((s) => s.mlups), 1);
            const duVals = history
              .map((s) => s.du)
              .filter((d): d is number => d != null && d > 0);
            const duLogs = duVals.map((v) => Math.log10(Math.max(v, 1e-16)));
            const duMin = duLogs.length ? Math.min(...duLogs) : -12;
            const duMax = duLogs.length ? Math.max(...duLogs) : -6;
            const lastDu = [...history].reverse().find((s) => s.du != null && s.du > 0)?.du;
            return (
              <div className="flex flex-col gap-1">
                <MiniChart
                  label={t("进度")}
                  value={String(Math.round(num(progress?.percent)))}
                  unit="%"
                  color="rgb(var(--series-2))"
                  path={histPath(history, (s) => X(s.w), (s) => s.pct, 0, 100)}
                  hiLabel="100%"
                  loLabel="0%"
                />
                <MiniChart
                  label="MLUPS"
                  value={num(progress?.mlups).toFixed(1)}
                  color="rgb(var(--series-1))"
                  path={histPath(history, (s) => X(s.w), (s) => s.mlups, 0, mlupsMax)}
                  hiLabel={mlupsMax.toFixed(0)}
                  loLabel="0"
                />
                {duVals.length > 0 && (
                  <MiniChart
                    label={t("稳态收敛 |Δu|")}
                    value={
                      lastDu != null && Number.isFinite(lastDu) ? lastDu.toExponential(1) : "—"
                    }
                    color="rgb(var(--series-3))"
                    dashed
                    path={histPath(
                      history,
                      (pt) => X(pt.w),
                      (s) => (s.du != null && s.du > 0 ? Math.log10(Math.max(s.du, 1e-16)) : null),
                      duMin,
                      duMax,
                    )}
                    hiLabel={`1e${duMax.toFixed(0)}`}
                    loLabel={`1e${duMin.toFixed(0)}`}
                  />
                )}
                <div className="flex justify-between text-[10px] text-ink-dim">
                  <span>{t("墙钟 0 s")}</span>
                  <span>
                    {t("墙钟")} {span.toFixed(0)} s
                  </span>
                </div>
              </div>
            );
          })() : (
            <div className="flex h-44 items-center justify-center text-[11px] text-ink-dim">
              {t("启动后每秒记录一次进度与速度，此处绘出累计曲线。")}
            </div>
          )}
        </div>
      </div>
    </Card>
  );
}
