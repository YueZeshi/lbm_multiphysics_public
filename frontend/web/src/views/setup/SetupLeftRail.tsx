/** Setup 页左栏：项目列表 / 模板 / 几何体列表 / STL / 装配序列（从 Setup.tsx 拆出，P1-10）。
 *
 *  Role: 多工作区算例列表（打开/重命名/删除/导出）、模板与应用、算例名与
 *        编辑态、几何体添加与装配序列（选中/上移/下移/删除/反选）。
 *  Callers: views/Setup.tsx（根容器第一栏）。
 *
 *  为什么拆：Setup.tsx 单文件混合多个关注点（1861 行，远超 500 行红线）。
 *  纯展示 + 回调：全部数据与操作由 props 注入，自身零 state 零 effect。
 */
import type { Dispatch, RefObject, SetStateAction } from "react";
import { t } from "../../lib/i18n";
import { Button } from "../../components/ui/primitives";
import { Icon } from "../../components/ui/icons";
import type { AssemblyStep, CaseCreateRequest, CaseSummary, StlUploadResponse } from "../../lib/types";
import { CYLINDER_2D, CYLINDER_3D, PRIMITIVES } from "./model";

export function SetupLeftRail({
  cases,
  activeCase,
  wsList,
  collapsedWs,
  setCollapsedWs,
  renamingId,
  renameDraft,
  setRenamingId,
  setRenameDraft,
  commitRename,
  openCase,
  switchWorkspace,
  removeWorkspaceEntry,
  onDeleteCase,
  onExportCase,
  addWorkspace,
  openImport,
  newCase,
  applyTemplate,
  form,
  set,
  editingId,
  stls,
  fileRef,
  onStl,
  addPrimitive,
  addInvert,
  steps,
  selZone,
  setSelZone,
  selInv,
  setSelInv,
  moveStep,
  removeZone,
  removeInvert,
}: {
  cases: CaseSummary[];
  activeCase: CaseSummary | null;
  wsList: { path: string; name: string; cases: number; active: boolean; missing?: boolean; case_items: { id: string; name: string; dimension: number; axisym?: boolean }[] }[];
  collapsedWs: Set<string>;
  setCollapsedWs: Dispatch<SetStateAction<Set<string>>>;
  renamingId: string | null;
  renameDraft: string;
  setRenamingId: Dispatch<SetStateAction<string | null>>;
  setRenameDraft: Dispatch<SetStateAction<string>>;
  commitRename: () => void;
  openCase: (ws: { path: string; active: boolean }, caseId: string) => void;
  switchWorkspace: (ws: { path: string; active: boolean }) => void;
  removeWorkspaceEntry: (ws: { path: string; name: string }) => void;
  onDeleteCase: (id: string) => void;
  onExportCase: (id: string, name: string) => void;
  addWorkspace: () => void;
  openImport: (files?: File[]) => void;
  newCase: () => void;
  applyTemplate: (tpl: CaseCreateRequest) => void;
  form: CaseCreateRequest;
  set: <K extends keyof CaseCreateRequest>(k: K, v: CaseCreateRequest[K]) => void;
  editingId: string | null;
  stls: StlUploadResponse[];
  fileRef: RefObject<HTMLInputElement>;
  onStl: (files: FileList | null) => void;
  addPrimitive: (type: string) => void;
  addInvert: () => void;
  steps: AssemblyStep[];
  selZone: string | null;
  setSelZone: Dispatch<SetStateAction<string | null>>;
  selInv: number | null;
  setSelInv: Dispatch<SetStateAction<number | null>>;
  moveStep: (i: number, dir: -1 | 1) => void;
  removeZone: (key: string) => void;
  removeInvert: (i: number) => void;
}) {
  return (
    <>
      {/* ── left rail ── */}
      {/* 窄屏（<xl）整栏堆叠为全宽、随页面滚动；xl 起回到固定宽度侧栏、
          栏内独立滚动（参照 Monitor 的 xl:flex-row 堆叠断点模式，P1-7） */}
      <aside className="flex w-full shrink-0 flex-col overflow-y-auto bg-surface-2 xl:w-72">
        <div className="px-4 py-4">
          {/* flex-wrap：栏宽固定 288px（内容 256px）。非中文时「标题 + 三个按钮」
              需要约 270px，一行放不下 —— 让按钮组整体换行并在组内继续折行
              （+ Espace / ⭳ Importer / + Nouveau），而不是把每个标签从空格处
              折断成「图标一行、文字一行」。缩到 0 也不行，会顶出栏右边界。 */}
          <div className="mb-2 flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5">
            <h3 className="shrink-0 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("项目")}</h3>
            <div className="flex flex-wrap items-center justify-end gap-1">
              <Button kind="ghost" className="h-7 px-2 text-[11px]" title={t("添加并切换到新工作区")} onClick={addWorkspace}>
                <Icon name="plus" size={12} strokeWidth={2.5} />
                {t("工作区")}
              </Button>
              <Button
                kind="ghost"
                className="h-7 px-2 text-[11px]"
                title={t("从 .yaml / .yml 文件导入算例（也可直接把文件拖到页面里）")}
                onClick={() => openImport()}
              >
                <Icon name="download" size={13} />
                {t("导入")}
              </Button>
              <Button kind="ghost" className="h-7 px-2 text-[11px]" onClick={newCase}>
                <Icon name="plus" size={12} strokeWidth={2.5} />
                {t("新建")}
              </Button>
            </div>
          </div>
          {wsList.length === 0 && cases.length === 0 ? (
            <p className="px-1 text-[11px] text-ink-dim">{t("尚无算例 — 配置完成后点「创建并监控」。")}</p>
          ) : (
            wsList.map((ws) => {
              const folded = collapsedWs.has(ws.path) && wsList.length > 1;
              return (
                <div key={ws.path} className="mb-1.5">
                  <div className="flex items-center justify-between rounded-chip px-1.5 py-1">
                    <button
                      className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                      title={ws.path}
                      onClick={() =>
                        setCollapsedWs((prev) => {
                          const n = new Set(prev);
                          if (n.has(ws.path)) n.delete(ws.path);
                          else n.add(ws.path);
                          return n;
                        })
                      }
                    >
                      <span className="w-3 shrink-0 text-[10px] text-ink-dim">{folded ? "▸" : "▾"}</span>
                      <span
                        className={`truncate font-mono text-[11px] ${ws.active ? "font-semibold text-ink" : "text-ink-mute"}`}
                        title={ws.missing ? t("该路径在本机不存在（可能是换机迁移残留），可从列表移除") : ws.path}
                      >
                        {ws.name}
                        {ws.missing && <Icon name="alert" size={12} className="text-warn" />}
                      </span>
                      <span className="shrink-0 text-[10px] text-ink-dim">{ws.cases}</span>
                      {ws.active && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-success" />}
                    </button>
                    {!ws.active && (
                      <span className="flex shrink-0">
                        <button
                          title={t("切换到此工作区")}
                          onClick={() => switchWorkspace(ws)}
                          className="px-1 text-[10px] text-ink-dim hover:text-primary"
                        >
                          {t("切换")}
                        </button>
                        <button
                          title={t("从列表移除（不删除磁盘文件）")}
                          onClick={() => removeWorkspaceEntry(ws)}
                          className="px-1 text-[10px] text-ink-dim hover:text-danger-text"
                        >
                          <Icon name="close" size={11} />
                        </button>
                      </span>
                    )}
                  </div>
                  {!folded && (
                    <div className="space-y-0.5">
                      {ws.case_items.length === 0 ? (
                        <p className="px-3 py-0.5 text-[11px] text-ink-dim">{t("空工作区")}</p>
                      ) : (
                        ws.case_items.map((ci) => (
                          <div
                            key={`${ws.path}/${ci.id}`}
                            className={`group flex items-center justify-between rounded-chip px-2 py-1 text-left text-[12px] transition ${
                              activeCase?.id === ci.id
                                ? "bg-primary-soft font-semibold text-ink"
                                : "text-ink-mute hover:bg-surface hover:text-ink"
                            }`}
                          >
                            <button
                              className="flex min-w-0 flex-1 items-center gap-2"
                              title={t("单击打开 · 双击重命名")}
                              onClick={() => {
                                if (renamingId === ci.id) return;
                                openCase(ws, ci.id);
                              }}
                              onDoubleClick={() => {
                                if (!ws.active) return;
                                setRenamingId(ci.id);
                                setRenameDraft(ci.name);
                              }}
                            >
                              {activeCase?.id === ci.id && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-primary" />}
                              {renamingId === ci.id ? (
                                <input
                                  autoFocus
                                  value={renameDraft}
                                  onClick={(e) => e.stopPropagation()}
                                  onChange={(e) => setRenameDraft(e.target.value)}
                                  onBlur={commitRename}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") commitRename();
                                    if (e.key === "Escape") setRenamingId(null);
                                  }}
                                  className="h-5 w-full min-w-0 rounded-chip border border-primary bg-surface-deep px-1 font-mono text-[11px] text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70"
                                />
                              ) : (
                                <span className="truncate">{ci.name}</span>
                              )}
                              <span className="shrink-0 font-mono text-[10px] text-ink-dim">{ci.axisym ? "2D AX" : `${ci.dimension}D`}</span>
                            </button>
                            {ws.active && (
                              <>
                                <button
                                  title={t("导出该算例已存盘的 YAML")}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void onExportCase(ci.id, ci.name);
                                  }}
                                  className="hidden shrink-0 px-1 text-[10px] text-ink-dim hover:text-primary group-hover:block"
                                >
                                  <Icon name="upload" size={12} />
                                </button>
                                <button
                                  title={t("删除该算例")}
                                  onClick={() => onDeleteCase(ci.id)}
                                  className="hidden shrink-0 px-1 text-ink-dim hover:text-danger-text group-hover:block"
                                >
                                  <Icon name="close" size={12} />
                                </button>
                              </>
                            )}
                          </div>
                        ))
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
        <div className="hairline" />
        <div className="px-4 py-4">
          <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("模板")}</h3>
          <div className="mb-2 grid grid-cols-2 gap-1.5">
            <button
              onClick={() => applyTemplate(CYLINDER_2D)}
              className="rounded-chip border border-hairline bg-surface px-2 py-2 text-left transition hover:border-primary"
              title={t("160×80 · Re≈80 圆柱绕流（涡脱落区）")}
            >
              <div className="text-[12px] font-semibold text-ink">{t("2D 圆柱")}</div>
              <div className="text-[10px] text-ink-dim">{t("通道绕流")}</div>
            </button>
            <button
              onClick={() => applyTemplate(CYLINDER_3D)}
              className="rounded-chip border border-hairline bg-surface px-2 py-2 text-left transition hover:border-primary"
              title={t("120×40×40 展向圆柱")}
            >
              <div className="text-[12px] font-semibold text-ink">{t("3D 圆柱")}</div>
              <div className="text-[10px] text-ink-dim">{t("展向圆柱")}</div>
            </button>
          </div>
          <div className="rounded-chip bg-primary-soft px-2.5 py-2">
            <input
              value={form.name}
              onChange={(e) => set("name", e.target.value)}
              className="w-full bg-transparent font-mono text-[13px] font-semibold text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus:border-primary"
              title={t("算例名称：新建算例在保存草稿时以此命名；已有算例修改后保存即重命名")}
            />
            <div className="text-[11px] text-ink-mute">
              {form.dim}D · {t("{n} 个几何体", { n: form.geometry ? Object.keys(form.geometry).length : 0 })}
            </div>
            {editingId ? (
              <div className="mt-1 text-[11px] font-semibold text-primary">
                {t("正在编辑已有算例 · 保存将回写")}
              </div>
            ) : (
              <div className="mt-1 text-[11px] font-semibold text-primary">
                {t("新算例")} · {t("保存草稿后加入项目列表")}
              </div>
            )}
          </div>
        </div>
        <div className="hairline" />
        <div className="flex-1 px-4 py-4">
          <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("几何体")}</h3>
          {PRIMITIVES.map((p) => (
            <button
              key={p.type}
              onClick={() => addPrimitive(p.type)}
              className="mb-1.5 flex w-full items-center rounded-chip border border-transparent px-2.5 py-2 text-left transition hover:border-hairline hover:bg-surface"
            >
              <span className="text-[13px] font-semibold text-ink">{t(p.label)}</span>
            </button>
          ))}
          <button
            onClick={() => fileRef.current?.click()}
            className="mt-1 flex w-full items-center justify-between rounded-chip bg-primary-soft px-2.5 py-2 text-left"
          >
            <span className="text-[13px] font-semibold">{t("导入 STL")}</span>
            <span className="text-[11px] text-ink-mute">{t("{n} 已添加", { n: stls.length })}</span>
          </button>
          <input ref={fileRef} type="file" accept=".stl" multiple hidden onChange={(e) => onStl(e.target.files)} />

          {Object.keys(form.geometry).length > 0 && (
            <>
              <div className="mb-2 mt-5 flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5">
                <h3 className="shrink-0 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">
                  {t("装配序列")}
                </h3>
                <button
                  onClick={addInvert}
                  className="shrink-0 whitespace-nowrap rounded-chip bg-primary-soft px-2 py-1 text-[11px] font-semibold text-ink transition hover:bg-surface"
                  title={t("在选中项之后插入全局反选：solid ↔ fluid 翻转，之后的几何体在反转后的场上继续作用")}
                >
                  + {t("反选")}
                </button>
              </div>
              {steps.map((s, i) =>
                s.kind === "invert" ? (
                  <div
                    key={`inv-${i}`}
                    className={`group mb-1 flex items-center justify-between rounded-chip px-2 py-1.5 text-left text-[13px] transition ${
                      selInv === i
                        ? "bg-primary-soft font-semibold text-ink"
                        : "text-ink-mute hover:bg-surface hover:text-ink"
                    }`}
                  >
                    <button
                      className="flex flex-1 items-center gap-2"
                      onClick={() => {
                        setSelInv(i);
                        setSelZone(null);
                      }}
                    >
                      {selInv === i && <span className="h-1.5 w-1.5 rounded-full bg-primary" />}
                      <Icon name="swap" size={12} />
                      {t("全局反选")}
                      <span className="font-mono text-[10px] text-ink-dim">invert</span>
                    </button>
                    <span className="hidden gap-1 text-ink-dim group-hover:flex">
                      <button
                        title={t("上移")}
                        aria-label={t("上移")}
                        onClick={() => moveStep(i, -1)}
                        className="hover:text-ink"
                      >
                        <Icon name="arrowUp" size={12} />
                      </button>
                      <button
                        title={t("下移")}
                        aria-label={t("下移")}
                        onClick={() => moveStep(i, 1)}
                        className="hover:text-ink"
                      >
                        <Icon name="arrowDown" size={12} />
                      </button>
                      <button
                        title={t("删除")}
                        aria-label={t("删除")}
                        onClick={() => removeInvert(i)}
                        className="hover:text-danger-text"
                      >
                        <Icon name="close" size={12} />
                      </button>
                    </span>
                  </div>
                ) : (
                  <div
                    key={s.key}
                    className={`group mb-1 flex items-center justify-between rounded-chip px-2 py-1.5 text-left text-[13px] transition ${
                      selZone === s.key
                        ? "bg-primary-soft font-semibold text-ink"
                        : "text-ink-mute hover:bg-surface hover:text-ink"
                    }`}
                  >
                    <button
                      className="flex flex-1 items-center gap-2"
                      onClick={() => {
                        setSelZone(s.key);
                        setSelInv(null);
                      }}
                    >
                      {selZone === s.key && <span className="h-1.5 w-1.5 rounded-full bg-primary" />}
                      <span className="font-mono text-xs">{s.key}</span>
                      <span className="text-[11px] text-ink-dim">{String(form.geometry[s.key]?.type ?? "")}</span>
                    </button>
                    <span className="hidden gap-1 text-ink-dim group-hover:flex">
                      <button
                        title={t("上移")}
                        aria-label={t("上移")}
                        onClick={() => moveStep(i, -1)}
                        className="hover:text-ink"
                      >
                        <Icon name="arrowUp" size={12} />
                      </button>
                      <button
                        title={t("下移")}
                        aria-label={t("下移")}
                        onClick={() => moveStep(i, 1)}
                        className="hover:text-ink"
                      >
                        <Icon name="arrowDown" size={12} />
                      </button>
                      <button
                        title={t("删除")}
                        aria-label={t("删除")}
                        onClick={() => removeZone(s.key)}
                        className="hover:text-danger-text"
                      >
                        <Icon name="close" size={12} />
                      </button>
                    </span>
                  </div>
                ),
              )}
            </>
          )}
        </div>
      </aside>

    </>
  );
}
