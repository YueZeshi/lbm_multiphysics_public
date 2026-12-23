/** Setup 页的算例操作 hook（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 保存/保存草稿、导出范围裁剪、YAML 导出/复制、导入完成回填、
 *        新建与应用模板。
 *  Callers: views/Setup.tsx（右栏保存按钮区、配置预览卡、左栏模板/新建入口，
 *           以及 YamlImportDialog 的 onImported）。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  本 hook 不含 effect/state，是纯回调集合；所需表单状态与 setter 按最小
 *  接口以参数形式从 useSetupForm 传入（含草稿 ref 与基线 ref），工作区刷新
 *  回调 loadWs 从 useSetupWorkspaces 传入。
 */
import type { Dispatch, MutableRefObject, SetStateAction } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../../lib/api";
import { t } from "../../lib/i18n";
import { useCases } from "../../lib/caseContext";
import { useToast } from "../../components/ui/feedback";
import { copyText, downloadText, yamlFileName } from "../../lib/yamlIo";
import { normAssembly } from "../../lib/assembly";
import type { CaseCreateRequest, CaseSummary } from "../../lib/types";
import { saveErrText, serializeForm } from "./model";
import { DEFAULT_FORM } from "./useSetupForm";

export function useSetupCaseActions(p: {
  form: CaseCreateRequest;
  setForm: Dispatch<SetStateAction<CaseCreateRequest>>;
  editingId: string | null;
  setEditingId: Dispatch<SetStateAction<string | null>>;
  loadedForRef: MutableRefObject<string | null>;
  formRef: MutableRefObject<CaseCreateRequest>;
  baselineRef: MutableRefObject<string>;
  savedTimer: MutableRefObject<number | null>;
  setSaved: Dispatch<SetStateAction<boolean>>;
  setSaveErr: Dispatch<SetStateAction<string | null>>;
  setBusy: Dispatch<SetStateAction<boolean>>;
  selZone: string | null;
  exportScope: "full" | "zone";
  yaml: string;
  setSelZone: Dispatch<SetStateAction<string | null>>;
  setSelInv: Dispatch<SetStateAction<number | null>>;
  setGridMode: Dispatch<SetStateAction<"cells" | "size">>;
  normBcValues: () => CaseCreateRequest["bc_values"];
  draftKeyFor: (id: string | null) => string;
  clearDraft: (key: string) => void;
  loadWs: () => void;
}) {
  const { setActiveCase, refresh, startNewCase } = useCases();
  const navigate = useNavigate();
  const params = useParams();
  const toast = useToast();
  const {
    form,
    setForm,
    editingId,
    setEditingId,
    loadedForRef,
    formRef,
    baselineRef,
    savedTimer,
    setSaved,
    setSaveErr,
    setBusy,
    selZone,
    exportScope,
    yaml,
    setSelZone,
    setSelInv,
    setGridMode,
    normBcValues,
    draftKeyFor,
    clearDraft,
    loadWs,
  } = p;
  const save = async () => {
    setBusy(true);
    setSaveErr(null);
    try {
      // 保存前规范化装配序列与边界数值：保证 YAML 与界面一致
      const payload: CaseCreateRequest = { ...form, assembly: normAssembly(form), bc_values: normBcValues() };
      if (editingId) {
        // 编辑模式：回写已有算例，不产生副本
        const updated = await api.rebuildCase(editingId, payload);
        setActiveCase(updated);
      } else {
        const created = await api.createCase(payload);
        setActiveCase(created);
        clearDraft(draftKeyFor(null)); // 新建草稿已入库，"new" 键的草稿作废
      }
      refresh();
      baselineRef.current = serializeForm(form); // 保存成功即干净：草稿由防抖 effect 清除
      navigate(`/monitor`);
    } catch (e) {
      // 主 CTA 失败必须响亮（P0-2）：toast + inline 报错，errors 列表逐条带上
      const msg = saveErrText(e);
      setSaveErr(msg);
      toast(t(editingId ? "保存算例失败：{msg}" : "创建算例失败：{msg}", { msg }), "error");
    } finally {
      setBusy(false);
    }
  };

  /** 保存草稿：编辑模式回写；新表单入库但不跳转，留在当前页继续编辑。 */
  const saveDraft = async () => {
    setBusy(true);
    setSaveErr(null);
    try {
      const payload: CaseCreateRequest = { ...form, assembly: normAssembly(form), bc_values: normBcValues() };
      if (editingId) {
        await api.rebuildCase(editingId, payload);
      } else {
        const created = await api.createCase(payload);
        setActiveCase(created);
        setEditingId(created.id);
        loadedForRef.current = created.id;
        clearDraft(draftKeyFor(null)); // 新建草稿已入库，"new" 键的草稿作废
      }
      refresh();
      setSaved(true);
      if (savedTimer.current) clearTimeout(savedTimer.current);
      savedTimer.current = window.setTimeout(() => {
        setSaved(false);
        savedTimer.current = null;
      }, 2000);
      baselineRef.current = serializeForm(form); // 保存成功即干净：草稿由防抖 effect 清除
    } catch (e) {
      const msg = saveErrText(e);
      setSaveErr(msg);
      toast(t("保存草稿失败：{msg}", { msg }), "error");
    } finally {
      setBusy(false);
    }
  };

  /** 仅保留选中几何体的导出载荷：geometry 只留该 zone，装配序列丢掉其他 zone
   *  的步骤（invert 是全局操作，保留），其余段沿用表单值。
   *  仍交给后端 build_config 组装 —— 这样 initialCondition.solid 这类派生段会按
   *  缩小后的 geometry 重新生成，不会留下指向已删 zone 的悬空引用。 */
  const scopedPayload = (zone: string): CaseCreateRequest => ({
    // 几何体名进文件名，避免与「完整配置」导出件同名互相覆盖
    ...form,
    name: `${form.name || "case"}-${zone}`,
    geometry: { [zone]: form.geometry[zone] },
    assembly: normAssembly(form).filter((s) => s.kind === "invert" || s.key === zone),
    bc_values: normBcValues(),
  });

  /** 导出当前表单 YAML：优先向后端要一份（含装配/边界规范化），失败回退本地预览。 */
  const exportYaml = async () => {
    const useZone = exportScope === "zone" && !!selZone && !!form.geometry[selZone];
    const payload: CaseCreateRequest = useZone
      ? scopedPayload(selZone as string)
      : { ...form, assembly: normAssembly(form), bc_values: normBcValues() };
    let text = "";
    try {
      text = (await api.previewYaml(payload)).yaml;
    } catch {
      // 后端不可用时只有「完整配置」能回退到上一次预览；缩小版没有本地副本，
      // 宁可报错也不要拿完整配置冒充，否则文件名与内容不一致。
      if (!useZone) text = yaml;
    }
    if (!text.trim()) {
      toast(t("配置为空，无法导出"), "error");
      return;
    }
    const name = yamlFileName(payload.name || "case");
    downloadText(name, text);
    toast(t("已导出 {{file}}").replace("{{file}}", name));
  };

  /** 复制配置到剪贴板，便于贴进 issue / 聊天窗口。 */
  const copyYaml = async () => {
    const ok = await copyText(yaml);
    toast(ok ? t("配置已复制到剪贴板") : t("复制失败，请手动选择文本"), ok ? "success" : "error");
  };

  /** 导入完成：选中最后一个算例（表单由回显 effect 自动载入）。
   *  覆盖场景下算例 id 不变、回显 effect 的依赖不变化，必须显式重读一次表单，
   *  否则界面还停在被覆盖前的旧值。 */
  const onImported = (
    imported: import("../../lib/types").CaseSummary[],
    info?: { overwritten: number; renamed: number },
  ) => {
    const last = imported[imported.length - 1];
    if (!last) return;
    setActiveCase(last);
    if (info?.overwritten) {
      loadedForRef.current = last.id;
      api
        .getCaseForm(last.id)
        .then((kw) => {
          const next = { ...formRef.current, ...kw } as CaseCreateRequest;
          // 导入即存盘：以回显结果为干净基线，避免把刚导入的表单当未保存修改
          baselineRef.current = serializeForm(next);
          setForm(next);
        })
        // 静默理由：导入已成功并已切到新算例，表单回读失败用户可手动重选
        .catch((e) => console.warn("[Setup] 表单回读失败，可手动重选", e));
    }
    refresh();
    loadWs();
    const n = imported.length;
    let text: string;
    if (n === 1 && info?.overwritten) {
      text = t("已覆盖 {{name}}").replace("{{name}}", last.name);
    } else if (n === 1) {
      text = t("已导入 {{name}}").replace("{{name}}", last.name);
    } else {
      text = t("已导入 {{n}} 个算例").replace("{{n}}", String(n));
      if (info?.overwritten) text += ` · ${t("覆盖 {{n}} 个").replace("{{n}}", String(info.overwritten))}`;
    }
    toast(text);
  };

  /** 新建：清空表单退出编辑模式，进入"新建"状态（保存草稿后才入库）。 */
  const newCase = () => {
    loadedForRef.current = null;
    setEditingId(null);
    setSelZone(null);
    setSelInv(null);
    setForm({ ...DEFAULT_FORM });
    baselineRef.current = serializeForm(DEFAULT_FORM); // 明确放弃：基线重置，防抖 effect 清掉旧草稿
    startNewCase();
    if (params.caseId) navigate("/setup");
  };

  /** 应用模板：整体替换表单（等价于新建 + 预设参数）。 */
  const applyTemplate = (tpl: CaseCreateRequest) => {
    loadedForRef.current = null;
    setEditingId(null);
    setSelZone(null);
    setSelInv(null);
    setGridMode("cells");
    const next = { ...tpl, geometry: JSON.parse(JSON.stringify(tpl.geometry)) };
    setForm(next);
    baselineRef.current = serializeForm(next); // 模板整体替换 = 明确放弃旧草稿
    startNewCase();
    if (params.caseId) navigate("/setup");
  };

  return { save, saveDraft, exportYaml, copyYaml, onImported, newCase, applyTemplate };
}
