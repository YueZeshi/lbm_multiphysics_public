/** YAML 导入对话框：选择文件 / 粘贴文本 → 只读解析预览 → 导入为算例。
 *
 *  交互取舍：
 *  · 解析放后端（ruamel）—— 前端不自带 YAML 解析器，也不该自己造一个；
 *    与求解器同解析器才能避免 `1e-05` 这类标量被读成字符串。
 *  · 先预览再落盘：用户能看到「即将导入什么」，校验不通过时可强制导入。
 *  · 支持多文件：依次导入，逐条回执。
 *  · 重名策略可选：默认「新建并加后缀」（后端 _unique_name），也可显式「覆盖已有算例」
 *    —— 覆盖走 update_case，沿用原算例 id 与目录，只回写 config.yaml，不产生副本。
 *    只有真的撞上同名算例时才提供这个选项，否则不打扰用户。
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, isApiError } from "../lib/api";
import { t } from "../lib/i18n";
import type { CaseParseResult, CaseSummary } from "../lib/types";
import { Button, Segmented } from "./ui/primitives";
import { YAML_ACCEPT, formatBytes, isYamlFile, pickFile, readTextFile } from "../lib/yamlIo";
import { Icon, type IconName } from "./ui/icons";

type DraftStatus = "ready" | "parsing" | "ok" | "error" | "importing" | "done" | "failed";

interface Draft {
  id: string;
  /** 显示名：文件名，或粘贴来源推断出的名字 */
  name: string;
  text: string;
  size: number;
  /** 粘贴来源标记：切换页签时替换而非累积 */
  fromPaste?: boolean;
  status: DraftStatus;
  parse?: CaseParseResult;
  error?: string;
}

let seq = 0;
const nextId = () => `d${++seq}`;

const fmtNum = (v: number | null | undefined) =>
  v == null ? "—" : v === 0 ? "0" : Math.abs(v) >= 1e-3 && Math.abs(v) < 1e4 ? String(Number(v.toPrecision(4))) : v.toExponential(2);

export default function YamlImportDialog({
  onClose,
  onImported,
  initialFiles,
}: {
  onClose: () => void;
  /** 第二参数：本次导入的落盘结果统计（覆盖 / 改名），供调用方出回执 */
  onImported: (
    cases: CaseSummary[],
    info?: { overwritten: number; renamed: number },
  ) => void;
  /** Setup 页整页拖拽投递的文件：打开对话框即带上，无需再选一次 */
  initialFiles?: File[];
}) {
  const [tab, setTab] = useState<"file" | "paste">("file");
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failures, setFailures] = useState<string[]>([]);
  /** 最近一次失败是否来自校验 —— 决定要不要提示「强制导入」 */
  const [validationBlocked, setValidationBlocked] = useState(false);
  /** 当前工作区已有算例名（撞车检测）；取不到就当空集，退化为默认「加后缀」行为 */
  const [existingNames, setExistingNames] = useState<string[]>([]);
  /** 重名策略：rename = 新建并加后缀（默认）；overwrite = 覆盖同名已有算例 */
  const [conflictMode, setConflictMode] = useState<"rename" | "overwrite">("rename");
  const pasteIdRef = useRef<string>(nextId());
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    let alive = true;
    api
      .listCases()
      .then((cs) => {
        if (alive) setExistingNames(cs.map((c) => c.name));
      })
      .catch(() => {
        /* 列表拿不到时不阻断导入 */
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const patchDraft = useCallback((id: string, patch: Partial<Draft>) => {
    setDrafts((prev) => prev.map((d) => (d.id === id ? { ...d, ...patch } : d)));
  }, []);

  /** 解析单个草稿：结果只影响预览，不阻塞「强制导入」。 */
  const parseDraft = useCallback(
    async (id: string, text: string) => {
      patchDraft(id, { status: "parsing", error: undefined });
      try {
        const r = await api.parseYaml(text);
        patchDraft(id, { status: r.ok ? "ok" : "error", parse: r });
      } catch (e) {
        patchDraft(id, { status: "error", error: e instanceof Error ? e.message : String(e) });
      }
    },
    [patchDraft],
  );

  const addFiles = useCallback(
    async (files: File[]) => {
      const picked = files.filter(isYamlFile);
      if (picked.length === 0) {
        setFailures([t("请选择 .yaml / .yml 配置文件")]);
        return;
      }
      setFailures([]);
      const made: Draft[] = [];
      for (const f of picked) {
        const text = await readTextFile(f).catch(() => "");
        made.push({ id: nextId(), name: f.name, text, size: f.size, status: "ready" });
      }
      setDrafts((prev) => [...prev, ...made]);
      if (made[0]) setActiveId((cur) => cur ?? made[0].id);
      made.forEach((d) => void parseDraft(d.id, d.text));
    },
    [parseDraft],
  );

  const onPick = async () => {
    const files = await pickFile(YAML_ACCEPT, true);
    if (files) void addFiles(files);
  };

  // 整页拖拽进来的文件：挂载时消费一次
  const consumedRef = useRef(false);
  useEffect(() => {
    if (consumedRef.current || !initialFiles?.length) return;
    consumedRef.current = true;
    void addFiles(initialFiles);
  }, [initialFiles, addFiles]);

  // 粘贴页签：400ms 防抖同步成单一草稿，边打字边出预览
  useEffect(() => {
    if (tab !== "paste") return;
    const text = pasteText.trim();
    if (!text) {
      setDrafts((prev) => prev.filter((d) => !d.fromPaste));
      return;
    }
    const timer = setTimeout(async () => {
      const r = await api.parseYaml(text).catch(() => null);
      const inferred = r?.summary?.name ? `${r.summary.name}.yaml` : t("粘贴的配置");
      const id = pasteIdRef.current;
      setDrafts((prev) => [
        ...prev.filter((d) => !d.fromPaste),
        {
          id,
          name: inferred,
          text,
          size: new Blob([text]).size,
          fromPaste: true,
          status: r ? (r.ok ? "ok" : "error") : "error",
          parse: r ?? undefined,
        },
      ]);
      setActiveId(id);
    }, 400);
    return () => clearTimeout(timer);
  }, [pasteText, tab]);

  const active = drafts.find((d) => d.id === activeId) ?? drafts[drafts.length - 1] ?? null;
  const ready = drafts.filter((d) => d.text.trim().length > 0);
  const blocking = active?.parse?.errors?.length ? active.parse.errors : [];
  const canImport = ready.length > 0 && !busy;

  /** 草稿落地后的算例名：后端取 basic.name，解析摘要里已经有 */
  const draftCaseName = (d: Draft) => d.parse?.summary?.name || null;
  /** 真的撞上工作区已有算例的草稿（名字取自解析摘要，取不到就不判撞车） */
  const conflicts = useMemo(() => {
    const taken = new Set(existingNames);
    return ready.filter((d) => {
      const n = draftCaseName(d);
      return !!n && taken.has(n);
    });
  }, [ready, existingNames]);
  const conflictNames = conflicts.map((d) => draftCaseName(d)).filter((n): n is string => !!n);

  const doImport = async () => {
    setBusy(true);
    setFailures([]);
    setValidationBlocked(false);
    const imported: CaseSummary[] = [];
    const failed: string[] = [];
    const overwrite = conflictMode === "overwrite" && conflicts.length > 0;
    let overwrittenCount = 0;
    let renamedCount = 0;
    for (const d of ready) {
      patchDraft(d.id, { status: "importing" });
      try {
        const r = await api.importYaml(d.text, { skipValidation: force, overwrite });
        patchDraft(d.id, { status: "done" });
        imported.push(r.case);
        if (r.overwritten) overwrittenCount += 1;
        else if (r.renamed) renamedCount += 1;
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        patchDraft(d.id, { status: "failed", error: msg });
        failed.push(`${d.name}：${msg.split("\n")[0]}`);
        if (isApiError(e) && e.payload?.errors?.length) setValidationBlocked(true);
      }
    }
    setBusy(false);
    if (imported.length) {
      onImported(imported, { overwritten: overwrittenCount, renamed: renamedCount });
    }
    if (failed.length) {
      setFailures(failed);
      return;
    }
    onClose();
  };

  // 状态字形换成 Icon：文本字形（○ ◌ ✓ ⚠ ✕）跨平台基线不齐（◌ 在部分字体里
  // 缺字变豆腐块），且与全站 stroke 语言不一致。状态另有 tone 颜色，图标只是
  // 不让颜色成为唯一载体。
  const statusIcon: Record<DraftStatus, IconName> = {
    ready: "copy",
    parsing: "copy",
    ok: "check",
    error: "alert",
    importing: "copy",
    done: "check",
    failed: "close",
  };
  const statusTone = (s: DraftStatus) =>
    s === "ok" || s === "done"
      ? "text-success"
      : s === "error" || s === "failed"
        ? "text-danger-text"
        : "text-ink-mute";

  return (
    <div
      className="fixed inset-0 z-[60] flex items-center justify-center bg-black/60 p-6"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={t("导入 YAML 配置")}
    >
      <div
        className="flex max-h-full w-[620px] flex-col overflow-hidden rounded-modal bg-surface-2 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* ── Header ── */}
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-hairline px-5">
          <h3 className="text-[14px] font-semibold">{t("导入 YAML 配置")}</h3>
          <button
            onClick={onClose}
            aria-label={t("关闭")}
            className="flex h-7 w-7 items-center justify-center rounded-chip text-ink-mute transition hover:bg-surface hover:text-ink"
          >
            <Icon name="close" size={14} />
          </button>
        </div>

        {/* ── Tabs ── */}
        <div className="shrink-0 px-5 pt-3">
          <Segmented
            value={tab}
            onChange={setTab}
            options={[
              { value: "file", label: t("选择文件") },
              { value: "paste", label: t("粘贴文本") },
            ]}
          />
        </div>

        {/* ── Body ── */}
        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          {tab === "file" ? (
            <>
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragOver(false);
                  void addFiles(Array.from(e.dataTransfer.files));
                }}
                onClick={onPick}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    void onPick();
                  }
                }}
                className={`flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-modal border-2 border-dashed px-4 py-7 transition focus:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
                  dragOver ? "border-primary bg-primary-soft" : "border-hairline hover:border-primary/60 hover:bg-surface"
                }`}
              >
                <span className="text-2xl leading-none text-ink-mute">⬆</span>
                <span className="text-[13px] font-medium text-ink">{t("拖拽 YAML 文件到此处")}</span>
                <span className="text-[11px] text-ink-mute">{t("或点击从磁盘选择 · 支持 .yaml / .yml，可多选")}</span>
              </div>

              {drafts.length > 0 && (
                <ul className="mt-3 space-y-1">
                  {drafts.map((d) => (
                    <li
                      key={d.id}
                      className={`flex items-center gap-2 rounded-chip pr-1.5 transition ${
                        active?.id === d.id ? "bg-primary-soft" : "bg-surface hover:bg-surface-3"
                      }`}
                    >
                      <button
                        onClick={() => setActiveId(d.id)}
                        className="flex min-w-0 flex-1 items-center gap-2 rounded-chip px-2.5 py-2 text-left"
                      >
                        <Icon
                          name={statusIcon[d.status]}
                          size={12}
                          strokeWidth={2.5}
                          className={statusTone(d.status)}
                        />
                        <span className="min-w-0 flex-1 truncate font-mono text-[12px] text-ink">{d.name}</span>
                        {!!draftCaseName(d) && conflictNames.includes(draftCaseName(d) as string) && (
                          <span
                            className="shrink-0 rounded-chip bg-warn/20 px-1.5 py-0.5 text-[10px] leading-none text-warn"
                            title={t("工作区已有同名算例")}
                          >
                            {t("重名")}
                          </span>
                        )}
                        <span className="shrink-0 font-mono text-[10px] text-ink-mute">{formatBytes(d.size)}</span>
                      </button>
                      <button
                        aria-label={t("移除")}
                        title={t("移除")}
                        onClick={() => setDrafts((prev) => prev.filter((x) => x.id !== d.id))}
                        className="flex h-6 w-6 shrink-0 items-center justify-center rounded-chip text-ink-dim transition hover:bg-surface-deep hover:text-danger-text"
                      >
                        <Icon name="close" size={12} />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </>
          ) : (
            <textarea
              autoFocus
              value={pasteText}
              onChange={(e) => setPasteText(e.target.value)}
              spellCheck={false}
              placeholder={"basic:\n  name: my_case\n  dimension: 2\nspaceControl:\n  geometry: [0.01, 0.005]\n  DX: 1.0e-4\n..."}
              className="h-44 w-full resize-none rounded-chip border border-hairline bg-surface-deep p-3 font-mono text-[12px] leading-relaxed text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 transition focus:border-primary"
            />
          )}

          {/* ── 解析预览 ── */}
          {active?.parse && (
            <div className="mt-4 rounded-modal bg-surface p-3">
              <div className="mb-2 text-[10px] font-semibold uppercase tracking-[0.6px] text-ink-dim">
                {t("解析预览")}
              </div>
              <PreviewGrid parse={active.parse} />
              {active.parse.warnings.map((w, i) => (
                <p key={`w${i}`} className="mt-2 flex gap-1.5 text-[11px] leading-relaxed text-warn">
                  <Icon name="alert" size={12} className="mt-0.5" />
                  <span>{w}</span>
                </p>
              ))}
              {blocking.map((err, i) => (
                <p key={`e${i}`} className="mt-2 flex gap-1.5 text-[11px] leading-relaxed text-danger-text">
                  <Icon name="close" size={12} className="mt-0.5" />
                  <span>{err}</span>
                </p>
              ))}
              {active.status === "error" && !blocking.length && active.error && (
                <p className="mt-2 text-[11px] leading-relaxed text-danger-text">{active.error}</p>
              )}
            </div>
          )}

          {active?.status === "parsing" && <p className="mt-3 text-[11px] text-ink-mute">{t("解析中…")}</p>}

          {failures.length > 0 && (
            <div className="mt-3 rounded-chip bg-danger-bg px-3 py-2">
              {failures.map((f, i) => (
                <p key={i} className="text-[11px] leading-relaxed text-danger-text">
                  {f}
                </p>
              ))}
              {validationBlocked && (
                <p className="mt-1 text-[11px] leading-relaxed text-ink-mute">{t("可勾选「忽略校验强制导入」后重试。")}</p>
              )}
            </div>
          )}
        </div>

        {/* ── Footer ── */}
        <div className="shrink-0 border-t border-hairline px-5 py-3">
          {conflicts.length > 0 && (
            <div className="mb-3 rounded-chip bg-warn/10 px-3 py-2">
              <p className="text-[11px] leading-relaxed text-warn">
                {t("{{n}} 个配置与工作区已有算例重名：{{names}}")
                  .replace("{{n}}", String(conflicts.length))
                  .replace("{{names}}", conflictNames.join("、"))}
              </p>
              <div className="mt-2 flex items-center gap-2">
                <span className="shrink-0 text-[11px] text-ink-mute">{t("重名时")}</span>
                <Segmented
                  value={conflictMode}
                  onChange={setConflictMode}
                  options={[
                    { value: "rename", label: t("新建并加后缀") },
                    { value: "overwrite", label: t("覆盖已有") },
                  ]}
                />
              </div>
              <p className="mt-1.5 text-[10px] leading-relaxed text-ink-dim">
                {conflictMode === "overwrite"
                  ? t("同名算例将被就地覆盖（沿用其 id 与目录，只回写 config.yaml）。")
                  : t("保留已有算例，新导入的算例自动追加 _2 / _3 后缀。")}
              </p>
            </div>
          )}
          <div className="flex items-center gap-3">
            {(blocking.length > 0 || validationBlocked) && (
              <label className="flex cursor-pointer select-none items-center gap-2 text-[11px] text-ink-mute">
                <input
                  type="checkbox"
                  checked={force}
                  onChange={(e) => setForce(e.target.checked)}
                  className="h-3.5 w-3.5 accent-primary"
                />
                {t("忽略校验强制导入")}
              </label>
            )}
            <span className="ml-auto text-[11px] text-ink-dim">
              {ready.length > 0 ? t("待导入 {{n}} 个").replace("{{n}}", String(ready.length)) : t("尚未选择配置")}
            </span>
            <Button kind="ghost" className="h-9" onClick={onClose} disabled={busy}>
              {t("取消")}
            </Button>
            <Button kind="primary" className="h-9 min-w-[92px]" disabled={!canImport} onClick={doImport}>
              {busy ? t("导入中…") : t("导入")}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}

/** 摘要网格：两列键值对，缺字段显示 —。 */
function PreviewGrid({ parse }: { parse: CaseParseResult }) {
  const s = parse.summary ?? {};
  const rows: [string, string][] = [
    [t("名称"), s.name || "—"],
    [t("维度"), s.dimension ? `${s.dimension}D` : "—"],
    [t("网格"), s.grid?.length ? s.grid.join(" × ") : "—"],
    [t("网格步长 Δx"), fmtNum(s.dx)],
    [t("时间步 Δt"), fmtNum(s.dt)],
    [t("总步数"), s.steps ? s.steps.toLocaleString() : "—"],
    [t("几何体"), `${s.zones ?? 0} ${t("个区域")}`],
    [t("模块"), s.modules?.length ? s.modules.join(" · ") : "—"],
  ];
  return (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5">
      {rows.map(([k, v]) => (
        <div key={k} className="flex min-w-0 items-baseline justify-between gap-2">
          <dt className="shrink-0 text-[11px] text-ink-mute">{k}</dt>
          <dd className="truncate font-mono text-[11px] text-ink" title={v}>
            {v}
          </dd>
        </div>
      ))}
    </dl>
  );
}
