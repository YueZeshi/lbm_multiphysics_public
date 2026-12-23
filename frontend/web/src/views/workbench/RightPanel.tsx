/** 右栏：色标 / 切片 / 统计 / 稳定性诊断
 *  （从 Workbench.tsx 拆出，P1-10 / R18）。纯展示组件。 */
import { t } from "../../lib/i18n";
import { Card, ProgressBar, Segmented } from "../../components/ui/primitives";
import { fmt } from "../../lib/fmt";
import { CMAP_PRESETS, cameraNormal } from "./model";

type Stats = Record<string, number | boolean | undefined>;

interface RightPanelProps {
  cmap: { name: string; stops: string[] };
  sliceMeta: { range: [number, number]; unit: string } | null;
  axis: string;
  axisOptions: { value: string; label: string }[];
  onAxisChange: (v: string) => void;
  cam: { theta: number; phi: number };
  slicePos: number;
  onSlicePosChange: (v: number) => void;
  stats: Stats;
  onPickColormap: (name: string) => void;
}

export function RightPanel(props: RightPanelProps) {
  const { cmap, sliceMeta, axis, axisOptions, onAxisChange, cam, slicePos, onSlicePosChange, stats, onPickColormap } = props;
  return (
    <aside className="w-64 shrink-0 overflow-y-auto bg-surface-2 xl:w-80">
      <Card title={t("色标")} className="hairline-0">
        <div
          className="h-3 w-full rounded-chip"
          style={{ background: `linear-gradient(90deg, ${cmap.stops.join(",")})` }}
        />
        <div className="mt-2 flex justify-between font-mono text-[11px] text-ink-mute">
          <span>{sliceMeta ? fmt(sliceMeta.range[0]) : t("min")}</span>
          <span>{sliceMeta?.unit !== "—" ? sliceMeta?.unit : ""}</span>
          <span>{sliceMeta ? fmt(sliceMeta.range[1]) : t("max")}</span>
        </div>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {CMAP_PRESETS.map((name) => (
            <button
              key={name}
              onClick={() => onPickColormap(name)}
              className={`rounded-full px-2 py-0.5 text-[11px] transition ${
                cmap.name === name ? "bg-primary-soft font-semibold text-ink" : "bg-surface text-ink-mute hover:text-ink"
              }`}
            >
              {name}
            </button>
          ))}
          <span className="self-center text-[11px] text-ink-dim">{t("自动范围")}</span>
        </div>
      </Card>
      <div className="hairline" />
      <Card title={t("切片")}>
        <div className="mb-2 flex justify-center">
          <Segmented options={axisOptions} value={axis} onChange={(v) => onAxisChange(v)} />
        </div>
        <div className="flex items-center justify-between py-1">
          <span className="text-xs text-ink-mute">{t("位置")}</span>
          <span className="font-mono text-xs font-semibold">{Math.round(slicePos * 100)}%</span>
        </div>
        {axis === "view" && (() => {
          const [nxv, nyv, nzv] = cameraNormal(cam);
          return (
            <div className="mb-1 flex items-center justify-between text-[10px] text-ink-dim">
              <span>{t("相机")}: θ={cam.theta}° φ={cam.phi}°</span>
              <span className="font-mono">n=({nxv.toFixed(2)}, {nyv.toFixed(2)}, {nzv.toFixed(2)})</span>
            </div>
          );
        })()}
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={slicePos}
          onChange={(e) => onSlicePosChange(Number(e.target.value))}
          className="w-full accent-primary"
        />
        <p className="mt-2 text-[10px] leading-relaxed text-ink-dim" title={t("也可直接在左侧画布上调整")}>
          {t("画布内：Alt+滚轮 / Shift+拖拽 / 中键拖拽 调整切片位置")}
          {t("；滚轮缩放，左键拖拽平移")}
        </p>
      </Card>
      <div className="hairline" />
      <Card title={t("统计")}>
        {stats.available ? (
          <dl className="space-y-1.5">
            {[
              [t("ρ 均值"), stats.rho != null ? Number(stats.rho).toFixed(4) : "—"],
              [t("|u| max"), stats.vmax != null ? `${Number(stats.vmax).toExponential(2)} m/s` : "—"],
              [t("T max"), stats.tmax != null ? `${Number(stats.tmax).toFixed(0)} K` : "—"],
              [t("MLUPS"), stats.mlups != null ? Number(stats.mlups).toFixed(0) : "—"],
            ].map(([k, v]) => (
              <div key={k as string} className="flex items-center justify-between">
                <dt className="text-xs text-ink-mute">{k}</dt>
                <dd className="font-mono text-xs">{v}</dd>
              </div>
            ))}
          </dl>
        ) : (
          <p className="text-xs text-ink-dim">{t("暂无运行数据 — 启动仿真后此处显示实时统计。")}</p>
        )}
      </Card>
      <div className="hairline" />
      <Card title={t("稳定性 Diagnostics")}>
        {typeof stats.percent === "number" ? (
          <>
            <div className="mb-1 flex items-center justify-between">
              <span className="text-xs text-ink-mute">{t("运行进度")}</span>
              <span className="font-mono text-xs text-success">{stats.percent.toFixed(1)}%</span>
            </div>
            <ProgressBar value={stats.percent} tone="success" />
          </>
        ) : (
          <p className="text-xs text-ink-dim">{t("残差 / CFL / 马赫数诊断在仿真运行时可用。")}</p>
        )}
      </Card>
    </aside>
  );
}
