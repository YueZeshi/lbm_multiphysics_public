/** Setup 页右栏「物理模块 + 轴对称设置」section（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 温度场/化学反应/多孔介质/辐射四个模块开关；轴对称专有设置（流格式、
 *        压力台账、气相容量、导热模型、辐射模型、阻力种子补偿、壁面质量投影）。
 *  Callers: views/setup/SetupRightPanel.tsx。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  轴对称块（含其前置 hairline）原样搬入，非轴对称时不渲染。
 */
import { t } from "../../../lib/i18n";
import { Card, FieldRow, Segmented, Toggle } from "../../../components/ui/primitives";
import type { CaseCreateRequest, FluidConductivityType, RadiationType } from "../../../lib/types";

export function SetupPhysicsSection({
  form,
  set,
}: {
  form: CaseCreateRequest;
  set: <K extends keyof CaseCreateRequest>(k: K, v: CaseCreateRequest[K]) => void;
}) {
  return (
    <>
      <Card title={t("物理模块")}>
        {[
          ["temperature", "温度场"],
          ["chemistry", "化学反应"],
          ["porous_media", "多孔介质"],
          ["radiation", "辐射"],
        ].map(([k, label]) => (
          <FieldRow key={k} label={t(label)}>
            <Toggle checked={form[k as keyof CaseCreateRequest] as boolean} onChange={(v) => set(k as keyof CaseCreateRequest, v as never)} />
          </FieldRow>
        ))}
      </Card>
      {form.axisym && (
        <>
          <div className="hairline" />
          <Card title={t("轴对称设置")}>
            <FieldRow label={t("流格式")}>
              <Segmented
                options={[
                  { value: "strict", label: "strict" },
                  // 归档算例的 YAML 里可能仍写着 legacy / plain：原样显示它（并标出已废弃），
                  // 而不是悄悄把表单换成别的格式——表单必须说出 YAML 实际写的东西。
                  ...(form.flow_format && form.flow_format !== "strict"
                    ? [{ value: form.flow_format, label: `${form.flow_format} · ${t("已废弃")}` }]
                    : []),
                ]}
                value={form.flow_format ?? "strict"}
                onChange={(v) => set("flow_format", v)}
              />
            </FieldRow>
            <p className="text-[11px] leading-relaxed text-ink-dim">
              {t("strict = Guo2009 变换格式（LBM_ax 唯一格式；plain / legacy 均已删除）。")}
            </p>
            <p className="text-[11px] leading-relaxed text-warn">
              {t("legacy 已随求解器删除（2026-09-24）：带着 legacy 的归档算例可继续查看，但重新构建会得到「格式已删除」的校验错误——求解器不再认识它。")}
            </p>
            <FieldRow label={t("压力台账 (p/ρ_g)")}>
              <Toggle
                checked={!!form.pressure_evolution}
                onChange={(v) => {
                  set("pressure_evolution", v);
                  // 关掉总开关时，子键失去意义——一并清掉，避免落盘死键
                  if (!v) set("pressure_source_momentum", false);
                }}
              />
            </FieldRow>
            <p className="text-[11px] leading-relaxed text-ink-dim">
              {t("导出 p_abs / ρ_g / div_u 真实场（ax 专有，需开启温度场以初始化 T）。")}
            </p>
            {form.pressure_evolution && (
              <FieldRow label={t("压力源动量项")}>
                <Toggle checked={!!form.pressure_source_momentum} onChange={(v) => set("pressure_source_momentum", v)} />
              </FieldRow>
            )}
            <FieldRow label={t("气相体积热容 (ε 口径)")}>
              <Toggle checked={!!form.fluid_capacity_volumetric} onChange={(v) => set("fluid_capacity_volumetric", v)} />
            </FieldRow>
            {form.temperature && (
              <FieldRow label={t("气相导热模型")}>
                <Segmented
                  options={[
                    { value: "constant", label: t("常数") },
                    { value: "polynomial", label: t("多项式") },
                    { value: "mixture", label: t("混合物") },
                    { value: "eucken", label: t("Eucken") },
                  ]}
                  value={(form.fluid_conductivity?.type as FluidConductivityType | undefined) ?? "constant"}
                  onChange={(v) =>
                    set(
                      "fluid_conductivity",
                      v === "constant"
                        ? { type: "constant", value: 0.0258 }
                        : v === "eucken"
                          ? { type: "eucken" }
                          : { type: v },
                    )
                  }
                />
              </FieldRow>
            )}
            {form.temperature && (form.fluid_conductivity as { type?: string } | undefined)?.type === "eucken" && (
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t("Eucken（ax 专有，由逐物种黏度与 NASA7 容量导出）")}
              </p>
            )}
            {form.radiation && (
              <FieldRow label={t("辐射模型")}>
                <Segmented
                  options={[
                    { value: "mean_temp", label: t("平均温度") },
                    { value: "ramp", label: t("斜坡") },
                    { value: "rosseland", label: t("Rosseland") },
                    { value: "none", label: t("关闭") },
                  ]}
                  value={(form.radiation_properties?.type as RadiationType | undefined) ?? "mean_temp"}
                  onChange={(v) => set("radiation_properties", { type: v })}
                />
              </FieldRow>
            )}
            <FieldRow label={t("阻力种子补偿")}>
              <Toggle checked={!!form.drag_seed_compensation} onChange={(v) => set("drag_seed_compensation", v)} />
            </FieldRow>
            <FieldRow label={t("壁面质量投影")}>
              <Toggle checked={!!form.wall_mass_projection} onChange={(v) => set("wall_mass_projection", v)} />
            </FieldRow>
            <p className="text-[11px] leading-relaxed text-ink-dim">
              {t("多孔轴对称通道的轴密度亏空 / NEES 盖章 H 排空补偿（求解器默认关；多孔颗粒算例建议开启）。小网格（<10⁵ 格）建议 arch 用 CPU，比 GPU 快约 1.8×。")}
            </p>
          </Card>
        </>
      )}

    </>
  );
}
