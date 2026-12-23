/** Setup 页右栏「配置预览 + 保存按钮区」section（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: YAML 预览（含 previewErr 醒目提示）、导入/导出/复制、导出范围切换，
 *        以及取消/保存草稿/创建并监控/配置采样四个按钮与 saveErr inline 报错。
 *  Callers: views/setup/SetupRightPanel.tsx。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  前置 hairline（原 1752 行）随本节搬入；「取消」（清草稿 + navigate(-1)）与
 *  「配置采样」（navigate("/sampling-setup")）的内联箭头分别上移为 onCancel /
 *  onSampling prop，逻辑原样搬去 Setup.tsx，行为不变。
 */
import type { Dispatch, SetStateAction } from "react";
import { t } from "../../../lib/i18n";
import { Button, Card, Segmented } from "../../../components/ui/primitives";
import { Icon } from "../../../components/ui/icons";
import type { CaseCreateRequest } from "../../../lib/types";

export function SetupYamlSection({
  selZone,
  form,
  openImport,
  exportYaml,
  copyYaml,
  exportScope,
  setExportScope,
  previewErr,
  yaml,
  saveErr,
  editingId,
  busy,
  saved,
  saveDraft,
  save,
  onCancel,
  onSampling,
}: {
  selZone: string | null;
  form: CaseCreateRequest;
  openImport: (files?: File[]) => void;
  exportYaml: () => void;
  copyYaml: () => void;
  exportScope: "full" | "zone";
  setExportScope: Dispatch<SetStateAction<"full" | "zone">>;
  previewErr: string | null;
  yaml: string;
  saveErr: string | null;
  editingId: string | null;
  busy: boolean;
  saved: boolean;
  saveDraft: () => void;
  save: () => void;
  onCancel: () => void;
  onSampling: () => void;
}) {
  return (
    <>
      <div className="hairline" />
      <Card
        title={t("配置预览")}
        right={
          <div className="flex shrink-0 flex-wrap justify-end gap-1">
            <Button
              kind="ghost"
              className="h-6 px-2 text-[10px]"
              title={t("从文件导入配置")}
              onClick={() => openImport()}
            >
              <Icon name="download" size={12} />
              {t("导入")}
            </Button>
            <Button
              kind="ghost"
              className="h-6 px-2 text-[10px]"
              title={t("把当前配置下载为 .yaml 文件（含未保存的修改）")}
              onClick={exportYaml}
            >
              <Icon name="upload" size={12} />
              {t("导出")}
            </Button>
            <Button
              kind="ghost"
              className="h-6 px-2 text-[10px]"
              title={t("复制配置文本")}
              onClick={copyYaml}
            >
              <Icon name="copy" size={12} />
              {t("复制")}
            </Button>
          </div>
        }
      >
        {selZone && form.geometry[selZone] && (
          <div className="mb-2">
            <div className="mb-1 text-[10px] text-ink-dim">{t("导出范围")}</div>
            <Segmented
              value={exportScope}
              onChange={setExportScope}
              options={[
                { value: "full", label: t("完整配置") },
                { value: "zone", label: t("仅选中几何体") },
              ]}
            />
          </div>
        )}
        {previewErr && (
          <p className="mb-2 text-[11px] leading-relaxed text-warn">
            {t("配置预览未更新（下面的 YAML 是上一次成功的结果，不是当前表单）：")}
            {previewErr}
          </p>
        )}
        <pre className="max-h-44 overflow-auto rounded-modal bg-surface-deep p-3 font-mono text-[11px] leading-relaxed text-ink-mute">
          {yaml || t("（配置生成中…）")}
        </pre>
      </Card>
      <div className="space-y-2 px-4 pb-4 pt-2">
        {/* 保存失败的 inline 报错（P0-2）：与配置预览卡同一呈现模式，
            whitespace-pre-line 保留 errors 列表的逐条换行 */}
        {saveErr && (
          <p className="whitespace-pre-line text-[11px] leading-relaxed text-warn">{saveErr}</p>
        )}
        {/* min-w-max + flex-wrap：按钮文案不得被压缩换行（中文 2~4 字 vs
            法文 "Enregistrer les modifications" 28 字符），放不下就整行落到下一排。 */}
        <div className="flex flex-wrap gap-2">
          <Button
            kind="ghost"
            className="min-w-max flex-1"
            onClick={onCancel}
          >
            {t("取消")}
          </Button>
          <Button kind="ghost" className="min-w-max flex-1" disabled={busy} onClick={saveDraft}>
            {saved ? t("已保存") : busy ? t("保存中…") : editingId ? t("保存修改") : t("保存草稿")}
          </Button>
        </div>
        <Button kind="primary" className="w-full" disabled={busy} onClick={save}>
          {busy ? t("创建中…") : editingId ? t("进入监控") : t("创建并监控")}
        </Button>
        {/* 采样是工作流的第二站：保存后可直接过去配采样项，不必先绕到监控页 */}
        <Button
          kind="ghost"
          className="w-full"
          disabled={busy || !editingId}
          title={editingId ? undefined : t("先保存算例，再配置采样")}
          onClick={onSampling}
        >
          {t("配置采样 →")}
        </Button>
      </div>

    </>
  );
}
