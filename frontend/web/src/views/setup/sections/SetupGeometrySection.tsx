/** Setup 页右栏「几何体参数 + 全局反选」section（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 选中几何体的名称/材料角色/多孔参数/类型参数编辑与删除，以及选中
 *        反选操作的说明、序列位置与删除。
 *  Callers: views/setup/SetupRightPanel.tsx。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  两个条件块（selZone / selInv）原样搬入，含各自尾部 hairline。
 */
import type { Dispatch, SetStateAction } from "react";
import { t } from "../../../lib/i18n";
import { Button, Card, FieldRow, NumberInput, Segmented } from "../../../components/ui/primitives";
import type { AssemblyStep, CaseCreateRequest } from "../../../lib/types";
import { num0 } from "../model";
import { ZoneParamEditor } from "../GeometryCanvas";

export function SetupGeometrySection({
  selZone,
  form,
  renameZone,
  setZoneStr,
  setZoneParam,
  setSelZone,
  removeZone,
  selInv,
  steps,
  removeInvert,
  setSelInv,
}: {
  selZone: string | null;
  form: CaseCreateRequest;
  renameZone: (oldKey: string, newKey: string) => boolean;
  setZoneStr: (key: string, field: string, value: string) => void;
  setZoneParam: (key: string, field: string, idx: number | null, value: number) => void;
  setSelZone: Dispatch<SetStateAction<string | null>>;
  removeZone: (key: string) => void;
  selInv: number | null;
  steps: AssemblyStep[];
  removeInvert: (i: number) => void;
  setSelInv: Dispatch<SetStateAction<number | null>>;
}) {
  return (
    <>
      {selZone && form.geometry[selZone] && (
        <>
          <Card title={t("几何体参数")}>
            <FieldRow label={t("名称")}>
              <input
                key={selZone}
                defaultValue={selZone}
                onBlur={(e) => renameZone(selZone, e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                }}
                className="h-7 w-full rounded-chip border border-hairline bg-surface-deep px-2 font-mono text-[11px] text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus:border-primary"
                title={t("回车或点击其他区域确认重命名")}
              />
            </FieldRow>
            <FieldRow label={t("材料角色 Role")}>
              <Segmented
                options={[
                  { value: "concrete", label: t("实体域") },
                  ...(form.porous_media ? [{ value: "poro", label: t("多孔") }] : []),
                  { value: "substract", label: t("挖除") },
                ]}
                value={String(form.geometry[selZone].role || "concrete")}
                onChange={(v) => setZoneStr(selZone, "role", v as string)}
              />
            </FieldRow>
            {String(form.geometry[selZone].role || "concrete") === "substract" && (
              <p className="text-[11px] leading-relaxed text-ink-dim">
                {t("挖除：从先前的固体中减去该几何体 —— 圆管/方孔 = 外壳 + 挖除内腔。")}
              </p>
            )}
            {String(form.geometry[selZone].role || "concrete") === "poro" && (
              <>
                <FieldRow label={t("孔隙率 Porosity")}>
                  <NumberInput
                    value={num0(form.geometry[selZone].porosity) || 0.4}
                    step={0.05}
                    min={0}
                    onChange={(v) => setZoneParam(selZone, "porosity", null, v)}
                  />
                </FieldRow>
                <FieldRow label="Darcy">
                  <NumberInput
                    value={num0(form.geometry[selZone].darcy) || 2.5e6}
                    step={100000}
                    min={0}
                    onChange={(v) => setZoneParam(selZone, "darcy", null, v)}
                  />
                </FieldRow>
              </>
            )}
            <ZoneParamEditor
              zone={form.geometry[selZone]}
              onParam={(field, idx, value) => setZoneParam(selZone, field, idx, value)}
            />
            <div className="mt-3 flex flex-wrap gap-2">
              <Button kind="ghost" className="min-w-max flex-1" onClick={() => setSelZone(null)}>
                {t("取消选择")}
              </Button>
              <Button kind="danger" className="min-w-max flex-1" onClick={() => removeZone(selZone)}>
                {t("删除几何体")}
              </Button>
            </div>
          </Card>
          <div className="hairline" />
        </>
      )}
      {selInv != null && steps[selInv]?.kind === "invert" && (
        <>
          <Card title={t("全局反选")}>
            <p className="text-[11px] leading-relaxed text-ink-dim">
              {t(
                "反转当前累积的 solid 场：solid ↔ fluid 全域互换。典型用法：先画流道几何 → 反选成管壁 → 再往腔内添加障碍物（后续几何体在反转后的场上继续作用）。",
              )}
            </p>
            <FieldRow label={t("序列位置")}>
              <span className="font-mono text-xs text-ink">
                #{selInv + 1} / {steps.length}
              </span>
            </FieldRow>
            <div className="mt-3 flex flex-wrap gap-2">
              <Button kind="ghost" className="min-w-max flex-1" onClick={() => setSelInv(null)}>
                {t("取消选择")}
              </Button>
              <Button kind="danger" className="min-w-max flex-1" onClick={() => removeInvert(selInv)}>
                {t("删除操作")}
              </Button>
            </div>
          </Card>
          <div className="hairline" />
        </>
      )}

    </>
  );
}
