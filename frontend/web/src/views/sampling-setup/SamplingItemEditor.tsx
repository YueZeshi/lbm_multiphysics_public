/** 采样配置页右栏：选中采样项的编辑器（从 views/SamplingSetup.tsx 拆出，P1-10）。
 *
 *  Role: 类型切换（通量合并项落面）、取样面选择 + 边界条件/预计通量展示、
 *        名称/场表达式/位置/单独间隔编辑与删除入口。
 *  Callers: views/SamplingSetup.tsx（三栏布局的右栏）。
 *
 *  为什么拆：SamplingSetup.tsx 单文件混合常量表、hook、三栏 JSX 与域图画布
 *  （888 行，远超 500 行红线）。右栏是纯展示 + 回调，不碰保存逻辑。
 *  props 名与原文件局部变量保持一致（updateItem/removeItem/activeCase/
 *  saving/save），搬移的 JSX 逐字未改。
 */
import { t } from "../../lib/i18n";
import { Button, Card, FieldRow, NumberInput, Segmented } from "../../components/ui/primitives";
import type { CaseSummary } from "../../lib/types";
import { isFluxType, SAMPLE_TYPES, type SampleItem, type SampleType } from "./model";

/** 右栏的全部输入：选中项 + 域/面派生 + 原文件同名的回调。 */
export interface SamplingItemEditorProps {
  sel: SampleItem | undefined;
  selIdx: number | null;
  dim: number;
  domain: { x: number; y: number; z: number };
  fieldOptions: string[];
  faceOptions: string[];
  faceLabel: (face: string) => string;
  defaultFace: (type: SampleType) => string;
  bcByFace: Record<string, string>;
  fluxKindLabel: (face: string | null | undefined) => string;
  defaultFluxFace: () => string;
  fluxTypeFor: (face: string) => SampleType;
  updateItem: (idx: number, patch: Partial<SampleItem>) => void;
  removeItem: (idx: number) => Promise<void>;
  activeCase: CaseSummary | null;
  saving: boolean;
  save: () => Promise<void>;
}

export function SamplingItemEditor({
  sel,
  selIdx,
  dim,
  domain,
  fieldOptions,
  faceOptions,
  faceLabel,
  defaultFace,
  bcByFace,
  fluxKindLabel,
  defaultFluxFace,
  fluxTypeFor,
  updateItem,
  removeItem,
  activeCase,
  saving,
  save,
}: SamplingItemEditorProps) {
  return (
    <aside className="w-full shrink-0 bg-surface-2 lg:w-72 lg:overflow-y-auto xl:w-80">
      {/* 右栏常驻保存入口：不必回到中栏右上角，改完随手可存 */}
      <div className="px-4 py-3">
        <Button kind="primary" className="w-full" disabled={!activeCase || saving} onClick={save}>
          {saving ? t("保存中…") : t("保存到算例")}
        </Button>
      </div>
      <div className="hairline" />
      {!sel ? (
        <div className="p-4 text-xs text-ink-dim">
          {t("在左侧添加或选择一个采样项后在此编辑属性。")}
          <br />
          <br />
          {t("提示：采样项在下一次运行时生效；结果到「曲线」页查看。")}
        </div>
      ) : (
        <>
          <Card title={t("类型")}>
            <Segmented
              options={SAMPLE_TYPES.map((ty) => ({ value: ty.value, label: t(ty.label) })) as unknown as { value: string; label: string }[]}
              value={isFluxType(sel.type) ? "flux" : sel.type}
              onChange={(v) => {
                // 通量是下拉里的合并项：先定面，再由该面的边界条件落到具体类型
                if (v === "flux") {
                  const face = sel.face ?? defaultFluxFace();
                  updateItem(selIdx!, { type: fluxTypeFor(face), face });
                  return;
                }
                const patch: Partial<SampleItem> = { type: v as SampleType };
                if (v === "point" && !sel.location) patch.location = [domain.x / 2, domain.y / 2];
                updateItem(selIdx!, patch);
              }}
            />
          </Card>
          {isFluxType(sel.type) && (
            <>
              <div className="hairline" />
              <Card title={t("取样面")}>
                <div className="flex flex-wrap gap-1">
                  {faceOptions.map((f) => {
                    const cur = sel.face ?? defaultFace(sel.type);
                    return (
                      <button
                        key={f}
                        onClick={() => updateItem(selIdx!, { face: f, type: fluxTypeFor(f) })}
                        className={`rounded-chip px-2 py-1 text-[11px] transition ${
                          cur === f
                            ? "bg-primary-soft font-semibold text-ink"
                            : "text-ink-mute hover:bg-surface hover:text-ink"
                        }`}
                      >
                        {faceLabel(f)}
                      </button>
                    );
                  })}
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-ink-dim">
                  {t("通量按该面的外法向对速度分量积分。默认取样面取自算例的 inlet/outlet 边界；算例没有该边界时回落到历史默认（入口=左 X−、出口=右 X+）。")}
                </p>
                {/* 取代旧告警：直接显示所选面的边界条件与预计通量。
                    求解器已按 face 取面，所以这里显示的就是真正会采到的行为。 */}
                <div className="mt-2 rounded-chip bg-surface px-2 py-1 text-[11px] leading-relaxed text-ink-dim">
                  <div>
                    {t("边界条件")}：{bcByFace[sel.face ?? defaultFace(sel.type)] ?? t("无")}
                  </div>
                  <div>
                    {t("预计通量")}：{fluxKindLabel(sel.face ?? defaultFace(sel.type))}
                  </div>
                </div>
              </Card>
            </>
          )}
          <div className="hairline" />
          <Card title={t("属性")}>
            <FieldRow label={t("名称")}>
              <input
                value={sel.name ?? ""}
                onChange={(e) => updateItem(selIdx!, { name: e.target.value })}
                className="h-7 w-full rounded-chip border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus:border-primary"
                placeholder={t("留空则自动命名")}
              />
            </FieldRow>
            <FieldRow label={t("场表达式")}>
              <input
                value={sel.field}
                list="sampling-fields"
                onChange={(e) => updateItem(selIdx!, { field: e.target.value })}
                className="h-7 w-full rounded-chip border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus:border-primary"
              />
              <datalist id="sampling-fields">
                {fieldOptions.map((f) => (
                  <option key={f} value={f} />
                ))}
              </datalist>
            </FieldRow>
            {sel.type === "source_integral" && (
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t("组分产率的场需为组分源项表达式（如 wood.dS）：全域积分得到总生成速率 (kg/s) 与累计生成质量 (kg)。")}
              </p>
            )}
            {sel.type === "point" && (
              <>
                <FieldRow label={t("位置 X (m)")}>
                  <NumberInput
                    value={sel.location?.[0] ?? 0}
                    step={domain.x / 100}
                    onChange={(v) => updateItem(selIdx!, { location: [v, sel.location?.[1] ?? 0, ...(dim === 3 ? [sel.location?.[2] ?? 0] : [])] })}
                  />
                </FieldRow>
                <FieldRow label={t("位置 Y (m)")}>
                  <NumberInput
                    value={sel.location?.[1] ?? 0}
                    step={domain.y / 100}
                    onChange={(v) => updateItem(selIdx!, { location: [sel.location?.[0] ?? 0, v, ...(dim === 3 ? [sel.location?.[2] ?? 0] : [])] })}
                  />
                </FieldRow>
                {dim === 3 && (
                  <FieldRow label={t("位置 Z (m)")}>
                    <NumberInput
                      value={sel.location?.[2] ?? 0}
                      step={domain.z / 100}
                      onChange={(v) => updateItem(selIdx!, { location: [sel.location?.[0] ?? 0, sel.location?.[1] ?? 0, v] })}
                    />
                  </FieldRow>
                )}
                <p className="text-[11px] text-ink-dim">{t("也可直接在域图上点击放置。")}</p>
              </>
            )}
            <FieldRow label={t("单独间隔 (s)")}>
              <NumberInput
                value={sel.interval ?? 0}
                step={1e-5}
                min={0}
                onChange={(v) => updateItem(selIdx!, { interval: v > 0 ? v : undefined })}
              />
            </FieldRow>
            <p className="text-[11px] text-ink-dim">{t("填 0 使用全局采样间隔。")}</p>
            <div className="mt-3">
              <Button kind="danger" className="w-full" onClick={() => removeItem(selIdx!)}>
                {t("删除此采样项")}
              </Button>
            </div>
          </Card>
        </>
      )}
    </aside>
  );
}
