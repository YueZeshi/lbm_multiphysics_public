/** 切片视口的 HTML 叠加层 chips（从 viewer/SliceViewport.tsx 拆出，P1-10）。
 *
 *  Role: 左上角「场 / 切片位置 / 帧 / 加载中」信息条与右上角
 *        「数据来源（VTK 帧 / 合成演示）+ 模式 + 网格」状态条。
 *  Callers: viewer/SliceViewport.tsx（画布上层的两个绝对定位 chips）。
 *
 *  为什么拆：SliceViewport.tsx 单文件混合数据请求、交互监听、整幕 canvas
 *  绘制与叠加层 chips（719 行，远超 500 行红线）。
 *  注意：canvas 内的叠加层（等值线/流线/矢量/网格）在 sliceRender.ts 的
 *  drawQuad 里绘制；本文件只是画布之外的两个 DOM chips。
 */
import { t } from "../lib/i18n";
import { fmt } from "../lib/fmt";
import type { FieldDescriptor, FrameInfo, SliceResponse } from "../lib/types";

/** 两个 chips 的全部输入（名字与原文件局部变量逐字一致）。 */
export interface SliceOverlayProps {
  field: FieldDescriptor | undefined;
  sliceAxis: string;
  slicePct: number;
  frame: FrameInfo | undefined;
  slice: SliceResponse | null;
  loading: boolean;
  modeLabel: string | null;
  showGrid?: boolean;
}

export function SliceOverlay({
  field,
  sliceAxis,
  slicePct,
  frame,
  slice,
  loading,
  modeLabel,
  showGrid,
}: SliceOverlayProps) {
  return (
    <>
      {/* overlay chips */}
      <div className="absolute left-4 top-3.5 flex items-center gap-2.5 rounded-modal bg-surface-2 px-3.5 py-2">
        <span className="text-xs font-semibold">{field?.label ?? "—"}</span>
        <span className="h-3.5 w-px bg-divider" />
        <span className="text-[11px] text-ink-mute">
          {t("切片 {axis} = {pct}%", { axis: sliceAxis.toUpperCase(), pct: slicePct })}
        </span>
        <span className="h-3.5 w-px bg-divider" />
        <span className="font-mono text-[11px] text-ink-mute">
          {frame
            ? `step ${frame.step.toLocaleString()}${slice?.time ? ` · t = ${fmt(slice.time)} s` : ""}`
            : "no frame"}
        </span>
        {loading && (
          <span className="h-3 w-3 animate-spin rounded-full border border-divider border-t-primary" />
        )}
      </div>
      <div className="absolute right-4 top-3.5 flex items-center gap-1.5 rounded-modal bg-surface-2 px-3 py-2">
        <span className={`h-1.5 w-1.5 rounded-full ${slice ? "bg-success" : "bg-warn"}`} />
        <span className="font-mono text-[11px] text-ink-mute">
          {slice ? t("VTK 帧数据") : t("合成演示数据")}
          {modeLabel ? ` · ${modeLabel}` : ""}
          {showGrid ? ` · ${t("网格")}` : ""}
        </span>
      </div>
    </>
  );
}
