/** 监控页的小倍数图（从 views/Monitor.tsx 拆出，P1-10）。
 *
 *  Role: 标题 + 当前值 + 真实上下界 + 网格的纯展示 SVG 图。
 *  Callers: views/monitor/ProgressHero.tsx（进度 / MLUPS / 稳态收敛三张）。
 *
 *  为什么拆：Monitor.tsx 单文件混合 hook/effect 编排与六块展示 UI
 *  （810 行，远超 500 行红线）。本组件零内部状态，props 与原文件
 *  调用处的变量名逐字一致。
 */
import { MC_H, MC_W } from "../../lib/runHistory";

/** 一张小倍数图：标题 + 当前值 + 真实上下界 + 网格。
 *  每个量纲独占一张图并给出自己的 hi/lo，避免多量纲共一隐式坐标的误读。 */
export function MiniChart({
  label,
  value,
  unit,
  color,
  path,
  hiLabel,
  loLabel,
  dashed,
}: {
  label: string;
  value: string;
  unit?: string;
  color: string;
  path: string;
  hiLabel: string;
  loLabel: string;
  dashed?: boolean;
}) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[10px] font-semibold uppercase tracking-[0.5px] text-ink-dim">
          {label}
        </span>
        <span className="font-mono text-[11px] font-bold" style={{ color }}>
          {value}
          {unit ? ` ${unit}` : ""}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${MC_W} ${MC_H}`}
        className="h-auto w-full"
        role="img"
        aria-label={`${label} ${value}${unit ? ` ${unit}` : ""}`}
      >
        {[0, 0.5, 1].map((g) => (
          <line
            key={g}
            x1={0}
            x2={MC_W}
            y1={10 + g * (MC_H - 20)}
            y2={10 + g * (MC_H - 20)}
            stroke="rgb(var(--vp-grid) / 0.12)"
            strokeWidth="1"
          />
        ))}
        <text x={3} y={9} fontSize="10" fill="rgb(var(--vp-label))">
          {hiLabel}
        </text>
        <text x={3} y={MC_H - 1} fontSize="10" fill="rgb(var(--vp-label))">
          {loLabel}
        </text>
        <path
          d={path}
          fill="none"
          stroke={color}
          strokeWidth="2"
          strokeLinejoin="round"
          strokeLinecap="round"
          {...(dashed ? { strokeDasharray: "6 3" } : {})}
        />
      </svg>
    </div>
  );
}
