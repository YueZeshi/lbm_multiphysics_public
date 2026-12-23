/** 中栏底部时间轴：帧切换 / 播放 / 跟随 / 序列导出
 *  （从 Workbench.tsx 拆出，P1-10 / R18）。纯展示组件。 */
import { t } from "../../lib/i18n";
import { Button } from "../../components/ui/primitives";
import { Icon } from "../../components/ui/icons";
import { fmt } from "../../lib/fmt";
import type { FrameInfo } from "../../lib/types";

interface TimelineProps {
  playing: boolean;
  onTogglePlay: () => void;
  frameIdx: number;
  framesLength: number;
  frame: FrameInfo | undefined;
  onPrev: () => void;
  onNext: () => void;
  onScrub: (i: number) => void;
  follow: boolean;
  onToggleFollow: () => void;
  exporting: boolean;
  onExportSequence: () => void;
}

export function Timeline(props: TimelineProps) {
  const {
    playing,
    onTogglePlay,
    frameIdx,
    framesLength,
    frame,
    onPrev,
    onNext,
    onScrub,
    follow,
    onToggleFollow,
    exporting,
    onExportSequence,
  } = props;
  return (
    <div className="shrink-0 px-5 pb-3 pt-2">
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Button
            kind="ghost"
            className="h-8 w-8 px-0"
            aria-label={t("上一帧")}
            title={t("上一帧")}
            onClick={onPrev}
          >
            <Icon name="skipBack" />
          </Button>
          <Button
            kind={playing ? "primary" : "ghost"}
            className="h-8 w-9 px-0"
            disabled={framesLength < 2}
            title={playing ? t("暂停") : t("播放")}
            aria-label={playing ? t("暂停") : t("播放")}
            onClick={onTogglePlay}
          >
            <Icon name={playing ? "pause" : "play"} />
          </Button>
          <Button
            kind="ghost"
            className="h-8 w-8 px-0"
            aria-label={t("下一帧")}
            title={t("下一帧")}
            onClick={onNext}
          >
            <Icon name="skipForward" />
          </Button>
          <span className="ml-2 font-mono text-xs text-ink-mute">
            {frame
              ? `${t("step {n}", { n: frame.step.toLocaleString() })}${frame.time ? ` · t = ${fmt(frame.time)} s` : ""}`
              : t("无输出帧")}
            {" · "}
            {frameIdx + 1} / {Math.max(framesLength, 1)}
          </span>
          <span className="text-[10px] text-ink-dim">{t("键盘 A/D 或 ←/→ 快速切换帧")}</span>
        </div>
        <div className="flex items-center gap-2">
          <Button
            kind={follow ? "primary" : "ghost"}
            title={t("运行中自动切换到最新输出帧（2s 轮询）")}
            onClick={onToggleFollow}
          >
            {follow ? t("跟随中…") : t("跟随最新")}
          </Button>
          <Button kind="ghost" disabled={!framesLength || exporting} onClick={onExportSequence}>
            {exporting ? t("导出中…") : t("导出序列")}
          </Button>
        </div>
      </div>
      <input
        type="range"
        min={0}
        max={Math.max(framesLength - 1, 0)}
        value={frameIdx}
        onChange={(e) => onScrub(Number(e.target.value))}
        className="w-full accent-primary"
      />
    </div>
  );
}
