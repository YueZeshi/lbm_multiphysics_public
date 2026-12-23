/** 监控页侧栏的运行列表卡（从 views/Monitor.tsx 拆出，P1-10）。
 *
 *  Role: 跨算例的所有运行（可并行），点击切换附着；状态点 / AOT 徽标 /
 *        开始时间一列排开。
 *  Callers: views/Monitor.tsx（侧栏运行列表卡）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。
 */
import { t } from "../../lib/i18n";
import type { RunSummary } from "../../lib/types";
import { Card } from "../../components/ui/primitives";

/** 运行列表卡的全部输入。 */
export interface RunListProps {
  runs: RunSummary[];
  runId: string | null;
  setRunId: React.Dispatch<React.SetStateAction<string | null>>;
  caseName: (cid: string) => string;
  statusLabel: Record<string, string>;
}

export function RunList({ runs, runId, setRunId, caseName, statusLabel }: RunListProps) {
  return (
    <Card title={t("运行列表")}>
      {runs.length === 0 ? (
        <p className="text-xs text-ink-dim">{t("尚无运行记录 — 每次启动都会作为一个独立任务列出，可并行运行、点击切换查看。")}</p>
      ) : (
        <div className="max-h-44 space-y-1 overflow-y-auto">
          {runs.map((r) => (
            <button
              key={r.run_id}
              onClick={() => setRunId(r.run_id)}
              className={`flex w-full items-center justify-between rounded-chip px-2 py-1.5 text-left text-xs transition ${
                r.run_id === runId
                  ? "bg-primary-soft font-semibold text-ink"
                  : "text-ink-mute hover:bg-surface hover:text-ink"
              }`}
            >
              <span className="flex min-w-0 items-center gap-2">
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                    r.status === "running" || r.status === "starting"
                      ? "animate-pulse bg-warn"
                      : r.status === "finished"
                        ? "bg-success"
                        : r.status === "idle"
                          ? "bg-divider"
                          : "bg-danger-text"
                  }`}
                />
                <span className="truncate font-mono">{caseName(r.case_id)}</span>
                {r.kind === "aot" && (
                  <span className="shrink-0 rounded-chip bg-primary-soft px-1 text-[9px] font-semibold uppercase text-primary">
                    AOT
                  </span>
                )}
              </span>
              <span className="shrink-0 font-mono text-[11px] text-ink-dim">
                {statusLabel[r.status] ?? r.status}
                {r.started_at ? ` · ${r.started_at.slice(11, 16)}` : ""}
              </span>
            </button>
          ))}
        </div>
      )}
    </Card>
  );
}
