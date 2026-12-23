/** 采样配置页左栏：采样项列表 + 全局设置 + 场表达式说明
 * （从 views/SamplingSetup.tsx 拆出，P1-10）。
 *
 *  Role: 采样项的选择/就地删除/按类型新增，全局采样间隔/输出目录/运行时清空，
 *        场表达式语法与当前算例组分提示。
 *  Callers: views/SamplingSetup.tsx（三栏布局的左栏）。
 *
 *  为什么拆：SamplingSetup.tsx 单文件混合常量表、hook、三栏 JSX 与域图画布
 *  （888 行，远超 500 行红线）。左栏是纯展示 + 回调，不碰保存逻辑。
 *  props 名与原文件局部变量保持一致（section/selIdx/setSelIdx/removeItem/
 *  addItem/update），搬移的 JSX 逐字未改。
 */
import type { Lang } from "../../lib/i18n";
import { t } from "../../lib/i18n";
import { FieldRow, NumberInput, Toggle } from "../../components/ui/primitives";
import { Icon } from "../../components/ui/icons";
import { itemKey, SAMPLE_TYPES, sampleTypeLabel, type SamplingSection } from "./model";

/** 左栏的全部输入：section 数据 + 原文件同名的五个回调。 */
export interface SamplingLeftRailProps {
  section: SamplingSection;
  selIdx: number | null;
  setSelIdx: React.Dispatch<React.SetStateAction<number | null>>;
  removeItem: (idx: number) => Promise<void>;
  addItem: (kind: string) => void;
  update: (patch: Partial<SamplingSection>) => void;
  species: string[];
  lang: Lang;
  tempOn: boolean;
}

export function SamplingLeftRail({
  section,
  selIdx,
  setSelIdx,
  removeItem,
  addItem,
  update,
  species,
  lang,
  tempOn,
}: SamplingLeftRailProps) {
  return (
    <aside className="flex w-full shrink-0 flex-col bg-surface-2 lg:w-64 lg:overflow-y-auto xl:w-72">
      <div className="px-4 py-4">
        <div className="mb-2 flex items-center justify-between">
          <h3 className="text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("采样项")}</h3>
          <span className="text-[11px] text-ink-dim">{t("{n} 项", { n: section.items.length })}</span>
        </div>
        <div className="space-y-1">
          {section.items.map((it, i) => (
            <div
              key={itemKey(it, i)}
              className={`group flex items-center rounded-chip pr-1 transition ${
                selIdx === i ? "bg-primary-soft" : "hover:bg-surface"
              }`}
            >
              <button
                onClick={() => setSelIdx(i)}
                className={`flex min-w-0 flex-1 items-center justify-between px-2 py-1.5 text-left text-[12px] ${
                  selIdx === i ? "font-semibold text-ink" : "text-ink-mute hover:text-ink"
                }`}
              >
                <span className="truncate font-mono">{it.name || `${it.type}_${i + 1}`}</span>
                <span className="shrink-0 text-[10px] text-ink-dim">
                  {sampleTypeLabel(it.type)}
                </span>
              </button>
              {/* 左栏就地删除：不必先选中再跑到右栏 */}
              <button
                onClick={() => removeItem(i)}
                title={t("删除此采样项")}
                aria-label={t("删除此采样项")}
                className="shrink-0 rounded-chip px-1.5 py-0.5 text-[11px] text-ink-dim transition hover:text-warn"
              >
                <Icon name="close" size={12} />
              </button>
            </div>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap gap-1">
          {SAMPLE_TYPES.map((ty) => (
            <button
              key={ty.value}
              onClick={() => addItem(ty.value)}
              className="rounded-full bg-primary-soft px-2 py-0.5 text-[11px] text-ink transition hover:bg-surface"
              title={t("添加{n}", { n: t(ty.label) })}
            >
              <Icon name="plus" size={11} strokeWidth={2.5} />
              {t(ty.label)}
            </button>
          ))}
        </div>
      </div>
      <div className="hairline" />
      <div className="px-4 py-4">
        <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("全局设置")}</h3>
        <FieldRow label={t("采样间隔 (s)")}>
          <NumberInput value={section.interval ?? 1.0} step={1e-5} min={0} onChange={(v) => update({ interval: v })} />
        </FieldRow>
        <FieldRow label={t("输出目录")}>
          <input
            value={section.output_dir ?? ""}
            onChange={(e) => update({ output_dir: e.target.value })}
            className="h-7 w-full rounded-chip border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus:border-primary"
          />
        </FieldRow>
        <FieldRow label={t("运行时清空")}>
          <Toggle checked={!!section.clear} onChange={(v) => update({ clear: v })} />
        </FieldRow>
      </div>
      <div className="hairline" />
      <div className="px-4 py-4">
        <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("场表达式")}</h3>
        <p className="text-[11px] leading-relaxed text-ink-dim">
          <code className="font-mono">rho</code> {t("密度")} ·{" "}
          <code className="font-mono">umag / vx / vy / vz</code> {t("速度模量与分量")} ·{" "}
          {tempOn && (
            <>
              <code className="font-mono">TF.S / TS.S</code> {t("流/固温度（自动转 K）")}·{" "}
            </>
          )}
          {/* 求解器字段语法示例：组分名是占位符，但占位词本身要走词典，否则 FR/EN 下露中文 */}
          <code className="font-mono">{t("组分.S / 组分.dS")}</code> {t("质量分数 / 反应源。当前算例组分：")}
          {species.length ? (
            <span className="font-mono text-ink-mute"> {species.join(lang === "zh" ? "、" : ", ")}</span>
          ) : (
            <span> {t("未定义（复数）")}</span>
          )}
        </p>
      </div>
    </aside>
  );
}
