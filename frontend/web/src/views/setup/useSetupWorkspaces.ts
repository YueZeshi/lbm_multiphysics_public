/** Setup 页的工作区与算例管理 hook（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 多工作区分组列表的加载/折叠/切换/移除，以及算例的重命名、
 *        删除、导出已存盘 YAML、跨工作区打开、工作区选择弹窗开关。
 *  Callers: views/Setup.tsx（左栏项目列表 + WorkspacePicker 弹窗）；
 *           loadWs 另传给 useSetupCaseActions，导入完成后刷新列表。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  本 hook 自包含（只用 useCases/useToast/useConfirm 与 api），不依赖表单状态。
 *  loadWs 的挂载 effect 随本 hook 第一个被调用，保持 Setup 内原 effect 顺序
 *  （loadWs 先于 useSetupForm 的回显/草稿 effect）。
 */
import { useEffect, useState } from "react";
import { api } from "../../lib/api";
import { t } from "../../lib/i18n";
import { useCases } from "../../lib/caseContext";
import { useConfirm, useToast } from "../../components/ui/feedback";
import { downloadText, yamlFileName } from "../../lib/yamlIo";
import { errText } from "./model";

export function useSetupWorkspaces() {
  const { activeCase, setActiveCase, refresh, cases } = useCases();
  const toast = useToast();
  const confirmAsk = useConfirm();
  /** 多工作区：分组列表 + 折叠状态（missing = 路径在本机不存在，多为换机迁移残留） */
  const [wsList, setWsList] = useState<
    { path: string; name: string; cases: number; active: boolean; missing?: boolean; case_items: { id: string; name: string; dimension: number; axisym?: boolean }[] }[]
  >([]);
  const [collapsedWs, setCollapsedWs] = useState<Set<string>>(new Set());

  const loadWs = () => {
    api
      .workspaces()
      .then((w) => {
        setWsList(w.workspaces);
        // 多工作区时默认折叠非活动区
        setCollapsedWs(
          new Set(w.workspaces.filter((x) => !x.active && w.workspaces.length > 1).map((x) => x.path)),
        );
      })
      .catch((e) => toast(t("工作区列表加载失败：{msg}", { msg: String(e?.message ?? e) }), "error"));
  };
  useEffect(loadWs, []);

  const openCase = async (ws: { path: string; active: boolean }, caseId: string) => {
    if (ws.active) {
      const c = cases.find((x) => x.id === caseId);
      if (c) setActiveCase(c);
      return;
    }
    // 跨工作区：先切换，再选中新工作区里的目标算例
    try {
      await api.switchWorkspace(ws.path);
      const list = await api.listCases();
      refresh();
      loadWs();
      setActiveCase(list.find((x) => x.id === caseId) ?? null);
    } catch (e) {
      toast(errText(e), "error");
    }
  };

  /** 项目重命名：双击活动工作区的算例名进入内联编辑。 */
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const commitRename = async () => {
    const id = renamingId;
    if (!id) return;
    setRenamingId(null);
    const name = renameDraft.trim();
    if (!name) return;
    try {
      const updated = await api.renameCase(id, name);
      if (activeCase?.id === id) setActiveCase(updated);
      await refresh();
      loadWs();
    } catch (e) {
      toast(errText(e), "error");
    }
  };

  const onDeleteCase = async (id: string) => {
    if (!(await confirmAsk({ message: t("删除该算例？其配置与输出目录将一并移除。"), confirmLabel: t("删除") })))
      return;
    try {
      const res = await api.deleteCase(id);
      // 索引条目已删但目录残留（宿主沙箱的安全删除守卫会拦截大目录删除）。
      // 这不是请求失败，但必须如实说明，否则用户以为磁盘已清空。
      if (res && res.dir_removed === false) {
        toast(t("算例已删除，但目录仍留在磁盘上（被安全删除策略拦截），可手动清理。"), "error");
      }
    } catch (e) {
      toast(errText(e), "error");
    }
    await refresh();
    loadWs();
  };

  /** 列表行导出：取该算例**已存盘**的 config.yaml（与表单当前值无关）。
   *  只对当前工作区的算例可用 —— 非活动工作区的算例不在后端索引里，取不到。 */
  const onExportCase = async (id: string, name: string) => {
    try {
      const text = await api.getYaml(id);
      if (!text.trim()) {
        toast(t("该算例尚无已存盘配置"), "error");
        return;
      }
      const file = yamlFileName(name);
      downloadText(file, text);
      toast(t("已导出 {{file}}").replace("{{file}}", file));
    } catch (e) {
      toast(errText(e), "error");
    }
  };

  const [pickerOpen, setPickerOpen] = useState(false);
  const addWorkspace = () => setPickerOpen(true);
  const onPickerPick = async (p: string) => {
    setPickerOpen(false);
    try {
      await api.addWorkspace(p);
      await api.switchWorkspace(p);
      refresh();
      setActiveCase(null); // 交给 App 在新工作区算例中自动选择
      loadWs();
    } catch (e) {
      toast(errText(e), "error");
    }
  };

  const switchWorkspace = async (ws: { path: string; active: boolean }) => {
    try {
      await api.switchWorkspace(ws.path);
      refresh();
      setActiveCase(null); // 交给 App 在新工作区算例中自动选择
      loadWs();
    } catch (e) {
      toast(errText(e), "error");
    }
  };

  const removeWorkspaceEntry = async (ws: { path: string; name: string }) => {
    if (!(await confirmAsk({ message: t("从列表移除工作区？(不会删除磁盘文件)"), confirmLabel: t("移除"), danger: false })))
      return;
    try {
      await api.removeWorkspace(ws.path);
      loadWs();
    } catch (e) {
      toast(errText(e), "error");
    }
  };

  return {
    wsList,
    collapsedWs,
    setCollapsedWs,
    renamingId,
    setRenamingId,
    renameDraft,
    setRenameDraft,
    commitRename,
    loadWs,
    openCase,
    onDeleteCase,
    onExportCase,
    addWorkspace,
    onPickerPick,
    switchWorkspace,
    removeWorkspaceEntry,
    pickerOpen,
    setPickerOpen,
  };
}
