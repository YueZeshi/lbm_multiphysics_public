/** Setup 页中栏：toolbar + 视口 + mesh stats（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 维度/区域数徽标、GeometryCanvas 实时预览（点选与拖动写回）、
 *        视角与网格密度角标、五项网格统计卡。
 *  Callers: views/Setup.tsx（根容器第二栏）。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  纯展示 + 回调：几何画布的 onMove 内联逻辑原样搬入，经 props 的 setForm 写回。
 */
import type { Dispatch, SetStateAction } from "react";
import { t } from "../../lib/i18n";
import { Chip } from "../../components/ui/primitives";
import type { CaseCreateRequest, GeometryPreviewResponse } from "../../lib/types";
import { fmt } from "../../lib/fmt";
import { GeometryCanvas } from "./GeometryCanvas";

export function SetupCenterPanel({
  form,
  setForm,
  selZone,
  setSelZone,
  setSelInv,
  preview,
  nuLu,
  nuWarn,
}: {
  form: CaseCreateRequest;
  setForm: Dispatch<SetStateAction<CaseCreateRequest>>;
  selZone: string | null;
  setSelZone: Dispatch<SetStateAction<string | null>>;
  setSelInv: Dispatch<SetStateAction<number | null>>;
  preview: GeometryPreviewResponse | null;
  nuLu: number;
  nuWarn: boolean;
}) {
  return (
    <>
      {/* ── center: toolbar + viewport + mesh stats ── */}
      {/* 堆叠模式下中栏不参与垂直拉伸（高度=内容，含画布的 55vh）；
          xl 行模式下恢复 flex-1 占满剩余宽度 */}
      <section className="flex min-w-0 flex-col xl:min-h-0 xl:flex-1">
        <div className="flex h-[52px] shrink-0 items-center justify-between px-5">
          <div className="flex items-center gap-2.5">
            <span className="text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">
              {t("算例配置")}
            </span>
            <Chip tone="neutral">{form.dim}D</Chip>
            <Chip tone="neutral">{Object.keys(form.geometry).length} {t("个区域")}</Chip>
          </div>
        </div>
        {/* 窄屏给画布一个确定的视口高度（堆叠模式下中栏高度由内容决定）；
            xl 起恢复 flex-1 min-h-0 填满行高（P1-7） */}
        <div className="h-[55vh] shrink-0 px-5 xl:min-h-0 xl:h-auto xl:flex-1">
          <div className="relative h-full w-full overflow-hidden rounded-card bg-surface-deep">
            <GeometryCanvas
              geometry={form.geometry}
              dim={form.dim}
              axisym={form.axisym}
              domain={{ x: form.nx * form.dx, y: form.ny * form.dx, z: form.nz * form.dx }}
              selected={selZone}
              onSelect={(k) => {
                setSelZone(k);
                setSelInv(null);
              }}
              onMove={(key, cx, cy) => {
                // 一次性写回完整 center：连调 setZoneParam 会各自基于同一份旧表单快照而互相覆盖
                setForm((fd) => {
                  const z = fd.geometry[key];
                  if (!z) return fd;
                  const cur = Array.isArray(z.center) ? (z.center as number[]) : [cx, cy, 0];
                  return {
                    ...fd,
                    geometry: { ...fd.geometry, [key]: { ...z, center: [cx, cy, cur[2] ?? 0] } },
                  };
                });
              }}
            />
            <div className="absolute left-4 top-3.5 rounded-modal bg-surface-2 px-3.5 py-2 text-xs text-ink-mute">
              {form.dim === 2 ? t("正视 XY") : t("等轴测")} · {Object.keys(form.geometry).length} {t("个区域")}
              {Object.keys(form.geometry).length > 0 && ` ${t("· 点击几何体编辑参数")}`}
            </div>
            <div className="absolute right-4 top-3.5 rounded-modal bg-surface-2 px-3 py-2 font-mono text-[11px] text-ink-mute">
              {t("网格密度 {nx}×{ny}×{nz}", { nx: form.nx, ny: form.ny, nz: form.nz })}
            </div>
          </div>
        </div>
        {/* flex-wrap + min-w：1024/768px 窄屏下统计卡换行堆叠，不被压扁（P1-7） */}
        <div className="flex shrink-0 flex-wrap gap-3 px-5 py-3">
          {[
            [
              "网格规模",
              form.axisym
                ? `NR×NZ = ${((form.nx * form.ny)).toLocaleString()}`
                : t("{n} 格", { n: (form.nx * form.ny * (form.dim === 2 ? 1 : form.nz)).toLocaleString() }),
            ],
            ["流体格", preview ? `${(preview.total - preview.solid).toLocaleString()} · ${((1 - preview.solid_ratio) * 100).toFixed(1)}%` : "—"],
            ["固体格", preview ? `${preview.solid.toLocaleString()} · ${(preview.solid_ratio * 100).toFixed(1)}%` : "—"],
            ["网格质量", preview ? preview.quality.toFixed(2) : "—"],
            ["格子粘度 ν_lu", `${fmt(nuLu)}${nuWarn ? " !" : ""}`],
          ].map(([l, v]) => (
            <div key={l} className="flex min-w-[120px] flex-1 flex-col gap-1 rounded-modal border border-hairline bg-elevated px-3.5 py-2.5">
              <span className="text-[10px] font-semibold uppercase tracking-[0.5px] text-ink-dim">{t(l)}</span>
              <span className="font-mono text-sm font-bold text-ink">{v}</span>
            </div>
          ))}
        </div>
      </section>

    </>
  );
}
