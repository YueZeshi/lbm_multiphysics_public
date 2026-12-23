/** 采样曲线 Sampling: 把求解器 sampling CSV（点采样/全局积分/面积分/源项）
 *  绘成时间序列曲线，支持多序列叠加、逐序列归一化、原始 CSV 下载。
 *  2D/3D 自动适配：从算例维度与 CSV 元信息推断积分语义并标注。
 */
import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/api";
import { t } from "../lib/i18n";
import { useCases } from "../lib/caseContext";
import type { SamplingSeries } from "../lib/types";
import { Button, Card, Chip } from "../components/ui/primitives";

const TYPE_LABELS: Record<string, string> = {
  point: "点采样",
  global_integral: "全局积分",
  source_integral: "组分产率",
  outlet_flux: "出口通量",
  inlet_flux: "入口通量",
};

/** 通量/积分类采样：2D 按单位厚度、3D 按面积分，分组标题要补这层语义标注。
 *  用类型取值判断（而非译文里有没有「通量/积分」字样），否则切到英文就失效。 */
const FLUX_TYPES = new Set(["global_integral", "source_integral", "outlet_flux", "inlet_flux"]);

/** 7 条序列色：走 token，浅色主题自动切到 700 级对比度档位。 */
const COLORS = [1, 2, 3, 4, 5, 6, 7].map((i) => `rgb(var(--series-${i}))`);

interface Curve {
  key: string;
  label: string;
  color: string;
  unit: string;
  pts: [number, number][]; // [t, value]
  raw: { min: number; max: number };
}

/** 每条曲线按自身 min-max 归一化到 0..1，多量纲叠加时可读。 */
function toCurve(s: SamplingSeries, colIdx: number, color: string): Curve {
  const pts: [number, number][] = s.rows.map((r) => [r[0], r[colIdx]]);
  const vals = pts.map((p) => p[1]);
  let min = Math.min(...vals);
  let max = Math.max(...vals);
  if (!isFinite(min) || !isFinite(max)) {
    min = 0;
    max = 0;
  }
  if (max === min) max = min + 1e-12;
  const col = s.columns[colIdx] ?? `col${colIdx}`;
  const short = col.replace(s.name + "_", "").replace(/\s*\(.*\)\s*$/, "");
  return {
    key: `${s.name}|${colIdx}`,
    label: `${s.name} · ${short}`,
    color,
    unit: (col.match(/\((.*)\)/)?.[1] ?? "").trim(),
    pts,
    raw: { min, max },
  };
}

function downloadCsv(name: string, rows: (string | number)[][]) {
  const csv = rows.map((r) => r.join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

export function Sampling() {
  const { activeCase } = useCases();
  const [series, setSeries] = useState<SamplingSeries[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const dim = activeCase?.dimension ?? 3;

  useEffect(() => {
    if (!activeCase) return;
    setSelected(new Set());
    setError(null);
    api
      .sampling(activeCase.id)
      .then((r) => setSeries(r.series))
      .catch((e) => setError(String(e?.message ?? e)));
  }, [activeCase?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const curves = useMemo(() => {
    const out: Curve[] = [];
    let ci = 0;
    for (const s of series) {
      if (!selected.has(`${s.name}|${s.type}|${s.file}`)) continue;
      // 每个序列绘制主数值列（列 1）；通量/源项另有累计列（列 2）一并可选
      for (let c = 1; c < Math.min(s.columns.length, 3); c++) {
        out.push(toCurve(s, c, COLORS[ci++ % COLORS.length]));
      }
    }
    return out;
  }, [series, selected]);

  const toggle = (s: SamplingSeries) => {
    const k = `${s.name}|${s.type}|${s.file}`;
    setSelected((prev) => {
      const n = new Set(prev);
      if (n.has(k)) n.delete(k);
      else n.add(k);
      return n;
    });
  };

  const exportSelected = () => {
    // 按时间对齐合并所有选中序列的主数值列
    const picked = series.filter((s) => selected.has(`${s.name}|${s.type}|${s.file}`));
    if (!picked.length) return;
    const tSet = new Set<number>();
    for (const s of picked) for (const r of s.rows) tSet.add(r[0]);
    const ts = [...tSet].sort((a, b) => a - b);
    const header = ["t (s)", ...picked.map((s) => `${s.name}_${s.type}`)];
    const lookups = picked.map((s) => new Map(s.rows.map((r) => [r[0], r[1]])));
    const rows: (string | number)[][] = [header, ...ts.map((t) => [t, ...lookups.map((m) => m.get(t) ?? "")])];
    downloadCsv(`${activeCase?.name ?? "case"}_sampling.csv`, rows);
  };

  const groups = useMemo(() => {
    const g = new Map<string, SamplingSeries[]>();
    for (const s of series) {
      const key = s.type; // 按类型分组：与当前语言无关
      if (!g.has(key)) g.set(key, []);
      g.get(key)!.push(s);
    }
    return [...g.entries()];
  }, [series]);

  // ── chart geometry ──
  const W = 960;
  const H = 520;
  const M = { l: 64, r: 24, t: 24, b: 44 };
  const tDomain = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const c of curves) {
      if (!c.pts.length) continue;
      lo = Math.min(lo, c.pts[0][0]);
      hi = Math.max(hi, c.pts[c.pts.length - 1][0]);
    }
    if (!isFinite(lo)) return [0, 1];
    if (hi === lo) hi = lo + 1;
    return [lo, hi];
  }, [curves]);
  const X = (t: number) => M.l + ((t - tDomain[0]) / (tDomain[1] - tDomain[0])) * (W - M.l - M.r);
  const Y = (v01: number) => H - M.b - v01 * (H - M.t - M.b);

  return (
    // 响应式：窄屏三栏纵向堆叠、整页滚动；lg 起恢复三栏、各自内部滚动
    // （模式参照 Monitor.tsx 的 flex-col xl:flex-row）
    <div className="flex h-full flex-col overflow-y-auto lg:flex-row lg:overflow-hidden">
      {/* ── left rail: series tree ── */}
      <aside className="flex w-full shrink-0 flex-col bg-surface-2 lg:w-48 lg:overflow-y-auto xl:w-64">
        <div className="px-4 py-4">
          <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">
            {t("采样序列")}
          </h3>
          {!activeCase ? (
            <p className="text-xs text-ink-dim">{t("先选择算例。")}</p>
          ) : series.length === 0 ? (
            <p className="text-xs leading-relaxed text-ink-dim">
              {t("未发现采样数据。在算例 YAML 的 sampling: 段定义点采样 / 全局积分 / 面通量 / 组分产率后运行即可在此查看")}
              {dim === 2 ? t("（2D 面积分按单位厚度计算）。") : t("。")}
            </p>
          ) : (
            groups.map(([type, items]) => (
              <div key={type} className="mb-3">
                <div className="px-1 pb-1 pt-2 text-[11px] font-semibold tracking-[0.5px] text-ink-dim">
                  {t(TYPE_LABELS[type] ?? type)}
                  {FLUX_TYPES.has(type)
                    ? dim === 2
                      ? t("· 2D 单位厚度")
                      : t("· 3D 面积分")
                    : ""}
                </div>
                {items.map((s) => {
                  const k = `${s.name}|${s.type}|${s.file}`;
                  const on = selected.has(k);
                  return (
                    // 原生 checkbox 而不是 <span> 模拟勾选框：读屏用户能拿到
                    // 选中态与可聚焦性，键盘 Space 直接切换，零成本可访问性
                    <label
                      key={k}
                      className={`flex w-full cursor-pointer items-center gap-2 rounded-chip px-2 py-1.5 text-left text-[13px] transition ${
                        on ? "bg-primary-soft font-semibold text-ink" : "text-ink-mute hover:bg-surface hover:text-ink"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={on}
                        onChange={() => toggle(s)}
                        className="h-3.5 w-3.5 shrink-0 accent-primary"
                      />
                      <span className="truncate font-mono text-xs">{s.name}</span>
                    </label>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </aside>

      {/* ── center: chart ── */}
      <section className="flex min-h-[380px] min-w-0 flex-1 flex-col px-5 py-4 lg:min-h-0">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <h2 className="text-[15px] font-semibold">{t("采样曲线")}</h2>
            <Chip tone="neutral">{activeCase?.name ?? t("未选择算例")}</Chip>
            <Chip tone="neutral">{dim}D</Chip>
          </div>
          <div className="flex gap-2">
            <Button kind="ghost" disabled={!curves.length} onClick={exportSelected}>
              {t("导出合并 CSV")}
            </Button>
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-auto rounded-card bg-surface-deep p-3">
          {error ? (
            <p className="p-4 text-xs text-warn">{t("加载失败：{msg}", { msg: error })}</p>
          ) : curves.length === 0 ? (
            <p className="p-4 text-xs text-ink-dim">
              {/* 已勾选但画不出曲线：单列序列（只有时间列）没有数值列可绘，
                  此时的提示必须自洽——不能再让用户去「勾选序列」 */}
              {selected.size > 0
                ? t("所选序列只有一个数据列（仅时间列），无法绘制曲线 — 请取消勾选，或改选包含数值列的序列。")
                : t("左侧勾选序列后在此绘制曲线。每条曲线按自身量纲归一化到 0~1 便于对比，图例中给出真实范围。")}
            </p>
          ) : (
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[420px]">
              {/* grid */}
              {[0, 0.25, 0.5, 0.75, 1].map((g) => (
                <g key={g}>
                  <line x1={M.l} x2={W - M.r} y1={Y(g)} y2={Y(g)} stroke="rgb(var(--vp-grid) / 0.14)" />
                  <text x={M.l - 8} y={Y(g) + 4} textAnchor="end" fontSize="11" fill="rgb(var(--vp-label))">
                    {g.toFixed(2)}
                  </text>
                </g>
              ))}
              {[0, 0.25, 0.5, 0.75, 1].map((g) => {
                const t = tDomain[0] + g * (tDomain[1] - tDomain[0]);
                const dec = tDomain[1] - tDomain[0] < 1 ? 4 : tDomain[1] - tDomain[0] < 100 ? 2 : 0;
                return (
                  <g key={g}>
                    <line x1={X(t)} x2={X(t)} y1={M.t} y2={H - M.b} stroke="rgb(var(--vp-grid) / 0.09)" />
                    <text x={X(t)} y={H - M.b + 16} textAnchor="middle" fontSize="11" fill="rgb(var(--vp-label))">
                      {t.toFixed(dec)}
                    </text>
                  </g>
                );
              })}
              <text x={M.l - 8} y={M.t - 8} textAnchor="end" fontSize="11" fill="rgb(var(--vp-label))">
                {t("归一化")}
              </text>
              <text x={W - M.r} y={H - M.b + 32} textAnchor="end" fontSize="11" fill="rgb(var(--vp-label))">
                t (s)
              </text>
              {/* curves */}
              {curves.map((c) => (
                <polyline
                  key={c.key}
                  fill="none"
                  stroke={c.color}
                  strokeWidth="1.8"
                  points={c.pts
                    .map(([t, v]) => `${X(t).toFixed(1)},${Y((v - c.raw.min) / (c.raw.max - c.raw.min)).toFixed(1)}`)
                    .join(" ")}
                />
              ))}
            </svg>
          )}
        </div>
        {/* legend */}
        {curves.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-2">
            {curves.map((c) => (
              <span
                key={c.key}
                className="flex items-center gap-1.5 rounded-chip bg-surface-2 px-2 py-1 font-mono text-[11px] text-ink-mute"
              >
                <span className="h-2 w-2 rounded-chip" style={{ background: c.color }} />
                {c.label}
                <span className="text-ink-dim">
                  [{c.raw.min.toExponential(2)} ~ {c.raw.max.toExponential(2)}]
                  {c.unit ? ` ${c.unit}` : ""}
                </span>
              </span>
            ))}
          </div>
        )}
      </section>

      {/* ── right rail: raw files ── */}
      <aside className="w-full shrink-0 bg-surface-2 px-4 py-4 lg:w-48 lg:overflow-y-auto xl:w-64">
        <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("原始数据")}</h3>
        {series.length === 0 ? (
          <p className="text-xs text-ink-dim">{t("无采样文件。")}</p>
        ) : (
          series.map((s) => (
            <a
              key={s.file}
              href={api.samplingRawUrl(activeCase?.id ?? "", s.file)}
              className="mb-1 block truncate rounded-chip px-2 py-1.5 text-[12px] text-ink-mute transition hover:bg-surface hover:text-ink"
              title={s.file}
              download
            >
              ⤓ {s.name}_{s.type}.csv
            </a>
          ))
        )}
        <p className="mt-3 text-[11px] leading-relaxed text-ink-dim">
          {t("CSV 首行含 dx/dt/网格数等元信息，可直接用于论文绘图脚本。")}
        </p>
      </aside>
    </div>
  );
}
