/** 采样配置页的中央域图画布（从 views/SamplingSetup.tsx 拆出，P1-10）。
 *
 *  Role: 按算例尺寸绘制计算域 + 三相掩码底图 + 采样项标记（点/通量高亮/
 *        全局积分角标），3D 放置平面滑条，点击域图放置选中点采样。
 *  Callers: views/SamplingSetup.tsx（中栏域图预览）。
 *
 *  为什么拆：SamplingSetup.tsx 单文件混合常量表、hook、三栏 JSX 与域图画布
 *  （888 行，远超 500 行红线）。画布是纯展示 + 一个放置回调，不碰保存逻辑。
 *  props 名与原文件局部变量保持一致（section/selIdx/sel/planeZ/setPlaneZ/
 *  updateItem…），搬移的 JSX 逐字未改。
 */
import type { Dispatch, SetStateAction } from "react";
import { t } from "../../lib/i18n";
import { FACE_COLORS, itemKey, type SampleItem, type SamplingSection, type SampleType } from "./model";

/** 画布的全部输入：域尺寸/维度/轴向来自 hook，标记与选中态来自 section。 */
export interface SamplingDomainCanvasProps {
  section: SamplingSection;
  selIdx: number | null;
  sel: SampleItem | undefined;
  domain: { x: number; y: number; z: number };
  dim: number;
  axisym: boolean;
  maskUrl: string | null;
  maskCounts: { fluid: number; solid: number; porous: number } | null;
  maskErr: string | null;
  uniformZ: boolean;
  planeZ: number | null;
  setPlaneZ: Dispatch<SetStateAction<number | null>>;
  faceLabel: (face: string) => string;
  defaultFace: (type: SampleType) => string;
  updateItem: (idx: number, patch: Partial<SampleItem>) => void;
}

export function SamplingDomainCanvas({
  section,
  selIdx,
  sel,
  domain,
  dim,
  axisym,
  maskUrl,
  maskCounts,
  maskErr,
  uniformZ,
  planeZ,
  setPlaneZ,
  faceLabel,
  defaultFace,
  updateItem,
}: SamplingDomainCanvasProps) {
  // ── 域图几何 ──
  const W = 900;
  const H = 560;
  const M = 70;
  const s = Math.min((W - 2 * M) / Math.max(domain.x, 1e-9), (H - 2 * M) / Math.max(domain.y, 1e-9));
  const ox = (W - domain.x * s) / 2;
  const oy = (H + domain.y * s) / 2;
  const P = (x: number, y: number): [number, number] => [ox + x * s, oy - y * s];

  /** 点击域图放置选中点采样的位置（XY 平面投影） */
  const onPlace = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!sel || sel.type !== "point" || selIdx == null) return;
    const rect = (e.target as SVGElement).closest("svg")!.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) * W) / rect.width;
    const sy = ((e.clientY - rect.top) * H) / rect.height;
    const x = Math.min(Math.max((sx - ox) / s, 0), domain.x);
    const y = Math.min(Math.max((oy - sy) / s, 0), domain.y);
    const loc = dim === 2 ? [x, y] : [x, y, planeZ ?? domain.z / 2];
    updateItem(selIdx, { location: loc.map((v) => Number(v.toFixed(6))) });
  };

  /** 面的两个屏幕端点。z± 在直角坐标下是穿屏方向，投影后退化成一个点 ⇒ 返回 null，
   *  改由文字角标标注。轴对称的 z 是轴向、在域图上是 Y 向，故映射到上/下两边。 */
  const faceEndpoints = (face: string): [[number, number], [number, number]] | null => {
    if (axisym) {
      switch (face) {
        case "z-":
          return [P(0, 0), P(domain.x, 0)];
        case "z+":
          return [P(0, domain.y), P(domain.x, domain.y)];
        default:
          return null;
      }
    }
    switch (face) {
      case "x-":
        return [P(0, 0), P(0, domain.y)];
      case "x+":
        return [P(domain.x, 0), P(domain.x, domain.y)];
      case "y-":
        return [P(0, 0), P(domain.x, 0)];
      case "y+":
        return [P(0, domain.y), P(domain.x, domain.y)];
      default:
        return null; // z- / z+（穿屏）
    }
  };

  const faceStrip = (face: string, color: string) => {
    const e = faceEndpoints(face);
    if (!e) return null;
    return (
      <line
        x1={e[0][0]}
        y1={e[0][1]}
        x2={e[1][0]}
        y2={e[1][1]}
        stroke={color}
        strokeWidth="6"
        strokeLinecap="round"
        opacity="0.9"
      />
    );
  };

  return (
    <div className="min-h-0 flex-1 rounded-card bg-surface-deep p-2">
      {dim === 3 && (
        <div className="mb-1 flex items-center gap-3 px-2 pt-1">
          <span className="shrink-0 text-[11px] text-ink-dim">{t("放置平面 z (m)")}</span>
          <input
            type="range"
            min={0}
            max={domain.z}
            step={domain.z / 100}
            value={planeZ ?? domain.z / 2}
            onChange={(e) => setPlaneZ(Number(e.target.value))}
            className="flex-1 accent-primary"
          />
          <span className="shrink-0 font-mono text-[12px] font-semibold text-ink">
            z = {(planeZ ?? domain.z / 2).toPrecision(3)}
          </span>
          <span className="shrink-0 text-[10px] text-ink-dim">{t("点击域图把点放到该深度；远离平面的点会变淡")}</span>
        </div>
      )}
      {dim === 3 && uniformZ && (
        <div className="mb-1 px-2 text-[10px] leading-relaxed text-warn">
          {t("当前几何沿 z 均匀：任意深度的固体/多孔截面都相同，拖动深度滑条不会产生可见变化。")}
        </div>
      )}
      {maskErr && (
        <div className="mb-1 rounded-chip bg-danger-bg px-2 py-1 text-[11px] leading-relaxed text-danger-text">
          {t("几何底图解析失败：{msg}", { msg: maskErr })}
        </div>
      )}
      {!maskErr && maskCounts && maskCounts.solid + maskCounts.porous === 0 && (
        <div className="mb-1 px-2 text-[10px] leading-relaxed text-ink-dim">
          {t("本算例没有固体/多孔区域（initialCondition.solid 为空或未匹配到 geometry），因此底图全为流体。")}
        </div>
      )}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="h-full w-full"
        preserveAspectRatio="xMidYMid meet"
        onClick={onPlace}
        style={{ cursor: sel?.type === "point" ? "crosshair" : "default" }}
      >
        {/* 计算域 */}
        <rect
          x={P(0, 0)[0]}
          y={P(0, domain.y)[1]}
          width={domain.x * s}
          height={domain.y * s}
          fill="rgb(var(--primary) / 0.06)"
          stroke="rgb(var(--primary))"
          strokeOpacity="0.85"
          strokeWidth="1.6"
        />
        {/* 边界通量项：按各自的取样面高亮（未选中项淡化，便于对照） */}
        {section.items.map((it, i) =>
          it.type === "inlet_flux" || it.type === "outlet_flux" ? (
            <g key={`f${itemKey(it, i)}`} opacity={selIdx === null || selIdx === i ? 1 : 0.45}>
              {faceStrip(it.face ?? defaultFace(it.type), FACE_COLORS[it.type])}
            </g>
          ) : null,
        )}
        {/* 解析后的三相掩码底图：流体透明 / 固体 / 多孔（按装配顺序解析，
            不再展示装配体层级轮廓）
            preserveAspectRatio="none" 在这里是**正确**的：底图是逐像素
            掩码，必须精确铺满计算域矩形（域不是正方形）。审计里被点名的
            是折线图上的 "none" —— 那里会让线宽与文字被拉伸变形。 */}
        {maskUrl && (
          <image
            href={maskUrl}
            x={P(0, domain.y)[0]}
            y={P(0, domain.y)[1]}
            width={domain.x * s}
            height={domain.y * s}
            preserveAspectRatio="none"
            style={{ imageRendering: "pixelated" }}
          />
        )}
        {/* 图例 + 装配轮廓开关 */}
        {maskUrl && (
          <g fontSize="11">
            <rect x={P(0, domain.y)[0]} y={P(0, domain.y)[1] - 20} width={12} height={12} fill="rgb(var(--primary) / 0.8)" />
            <text x={P(0, domain.y)[0] + 16} y={P(0, domain.y)[1] - 10} fill="rgb(var(--vp-label))">{t("固体")}</text>
            <rect x={P(0, domain.y)[0] + 58} y={P(0, domain.y)[1] - 20} width={12} height={12} fill="rgb(var(--data-magenta) / 0.8)" />
            <text x={P(0, domain.y)[0] + 74} y={P(0, domain.y)[1] - 10} fill="rgb(var(--vp-label))">{t("多孔")}</text>
            <rect x={P(0, domain.y)[0] + 116} y={P(0, domain.y)[1] - 20} width={12} height={12} fill="none" stroke="rgb(var(--vp-label) / 0.6)" />
            <text x={P(0, domain.y)[0] + 132} y={P(0, domain.y)[1] - 10} fill="rgb(var(--vp-label))">{t("流体")}</text>
          </g>
        )}
        {/* 点采样标记（3D：按到放置平面的距离淡出，形成深度层次） */}
        {section.items.map((it, i) => {
          if (it.type !== "point" || !it.location) return null;
          const [px, py] = P(it.location[0], it.location[1]);
          const selThis = selIdx === i;
          const z = dim === 3 ? (it.location[2] ?? 0) : 0;
          const dz = Math.abs(z - (planeZ ?? domain.z / 2));
          const alpha = dim === 2 || selThis ? 1 : Math.max(0.25, 1 - (dz / Math.max(domain.z, 1e-9)) * 1.2);
          return (
            <g key={`p${itemKey(it, i)}`} opacity={alpha}>
              <circle
                cx={px}
                cy={py}
                r={selThis ? 9 : 6}
                fill={selThis ? "rgb(var(--select))" : "rgb(var(--series-4))"}
                stroke="rgb(var(--ink))"
                strokeWidth="1.5"
              />
              <text x={px + 12} y={py + 4} fontSize="12" fill={selThis ? "rgb(var(--select))" : "rgb(var(--series-4))"}>
                {it.name || `point_${i + 1}`}
                {dim === 3 ? ` z=${(z).toPrecision(3)}` : ""}
              </text>
            </g>
          );
        })}
        {/* 全局积分：域角标 */}
        {section.items.some((it) => it.type === "global_integral") && (
          <text x={P(0, domain.y)[0] + 8} y={P(0, domain.y)[1] + 18} fontSize="12" fill="rgb(var(--primary))">
            {t("全局积分 ∫ 全域")}
          </text>
        )}
        {/* 坐标轴 */}
        <g strokeWidth="1.4" strokeLinecap="round">
          <line x1={P(0, 0)[0]} y1={P(0, 0)[1]} x2={P(0, 0)[0] + 40} y2={P(0, 0)[1]} stroke="rgb(var(--axis-x))" />
          <line x1={P(0, 0)[0]} y1={P(0, 0)[1]} x2={P(0, 0)[0]} y2={P(0, 0)[1] - 40} stroke="rgb(var(--axis-y))" />
          <text x={P(0, 0)[0] + 46} y={P(0, 0)[1] + 4} fontSize="11" fill="rgb(var(--axis-x))">X</text>
          <text x={P(0, 0)[0] - 4} y={P(0, 0)[1] - 44} fontSize="11" fill="rgb(var(--axis-y))">Y</text>
        </g>
        {/* 穿屏面（3D 的 z±）在 XY 投影上画不出线：右上角用同色文字角标列出 */}
        {section.items.map((it, i) => {
          if (it.type !== "inlet_flux" && it.type !== "outlet_flux") return null;
          const f = it.face ?? defaultFace(it.type);
          if (faceEndpoints(f)) return null;
          const above = section.items
            .slice(0, i)
            .filter(
              (o) =>
                (o.type === "inlet_flux" || o.type === "outlet_flux") &&
                !faceEndpoints(o.face ?? defaultFace(o.type)),
            ).length;
          return (
            <text
              key={`zf${itemKey(it, i)}`}
              x={W - M}
              y={H - 42 - above * 18}
              textAnchor="end"
              fontSize="12"
              fill={FACE_COLORS[it.type]}
            >
              {`${it.name || `${it.type}_${i + 1}`} · ${faceLabel(f)}`}
            </text>
          );
        })}
        {/* 交互提示 */}
        {sel?.type === "point" && (
          <text x={W - M} y={H - 16} textAnchor="end" fontSize="12" fill="rgb(var(--vp-label))">
            {t("点击域内任意位置放置采样点")}
          </text>
        )}
        {sel && (sel.type === "inlet_flux" || sel.type === "outlet_flux") && (
          <text x={W - M} y={H - 16} textAnchor="end" fontSize="12" fill={FACE_COLORS[sel.type]}>
            {t("取样面：{face}", { face: faceLabel(sel.face ?? defaultFace(sel.type)) })}
          </text>
        )}
      </svg>
    </div>
  );
}
