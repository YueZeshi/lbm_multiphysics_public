/** 监控页的实时日志卡（从 views/Monitor.tsx 拆出，P1-10）。
 *
 *  Role: 级别计数芯片 + 贴底判定驱动的日志列表 + 「回到底部」浮动按钮。
 *  Callers: views/Monitor.tsx（主栏第二张卡）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。滚动判定（atBottom/jumpBottom）的
 *  状态与回调仍留在 Monitor 本体，本组件只消费。
 */
import { t } from "../../lib/i18n";
import type { LogLine } from "../../lib/types";
import { Card, Chip } from "../../components/ui/primitives";

/** 日志卡的全部输入：日志数组 + 贴底判定的 ref 与回调。 */
export interface LogPaneProps {
  logs: LogLine[];
  logBox: React.RefObject<HTMLDivElement>;
  onLogScroll: () => void;
  jumpBottom: boolean;
  jumpToBottom: () => void;
}

export function LogPane({ logs, logBox, onLogScroll, jumpBottom, jumpToBottom }: LogPaneProps) {
  return (
    <Card title={t("实时日志")} className="!flex-1 min-h-0 flex flex-col">
      {(() => {
        const n = (lv: string) => logs.filter((l) => l.level === lv).length;
        const counts: [string, number, "neutral" | "warn" | "danger"][] = [
          ["INFO", n("INFO"), "neutral"],
          ["WARN", n("WARN"), "warn"],
          ["ERROR", n("ERROR"), "danger"],
        ];
        return (
          <div className="mb-2 flex items-center gap-1.5">
            {counts
              .filter(([, c]) => c > 0)
              .map(([lv, c, tone]) => (
                <Chip key={lv} tone={tone}>
                  {lv} {c}
                </Chip>
              ))}
          </div>
        );
      })()}
      <div className="relative min-h-0 flex-1">
        <div
          ref={logBox}
          onScroll={onLogScroll}
          className="h-full overflow-y-auto rounded-modal bg-surface-deep p-3 font-mono text-[11px] leading-relaxed"
        >
          {logs.length === 0 ? (
            <div className="text-ink-dim">{t("尚无日志 — 启动仿真后实时显示。")}</div>
          ) : (
            logs.map((l) => (
              <div
                key={`${l.ts}-${l.level}-${l.text}`}
                className={
                  l.level === "ERROR"
                    ? "text-danger-text"
                    : l.level === "WARN"
                      ? "text-warn"
                      : "text-ink-mute"
                }
              >
                {l.ts} {l.level.padEnd(5)} {l.text}
              </div>
            ))
          )}
        </div>
        {/* 用户已上滚离开底部：出现「回到底部」，不抢滚（P1-8） */}
        {jumpBottom && (
          <button
            onClick={jumpToBottom}
            className="absolute bottom-2 left-1/2 -translate-x-1/2 rounded-chip border border-hairline bg-surface-2 px-2.5 py-1 text-[10px] text-ink-mute shadow-card transition hover:text-ink"
          >
            {t("回到底部")}
          </button>
        )}
      </div>
    </Card>
  );
}
