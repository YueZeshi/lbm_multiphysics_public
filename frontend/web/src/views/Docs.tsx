/** 文档 Docs: in-app User Guide backed by /api/docs (the repo's docs/ tree).
 *
 * 导航一律走 react-router（<Link> / navigate），不再用 hash 链接——BrowserRouter
 * 使用 History API，`href="#/docs/x"` 只会改 hash 而路由不会响应，表现为"点了没用"。
 * Markdown 交给 marked 渲染，支持 GFM 表格、代码块、引用、链接等。
 *
 * 链接解析覆盖两个命名空间（与后端 doc_index 一致）：
 *   - docs/ 内的文档 → id 即 docs/ 相对路径，如 `config/basic`
 *   - 仓库根文档     → id 带 `repo/` 前缀，如 `repo/README`、`repo/AGENTS`
 * 正文里 `../README.md` 这类「越过 docs/ 根」的相对链接因此能真正跳转；
 * 解析不到真实文档的链接会被标记为"未收录"，而不是静默失效（点了没反应）。
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { marked, type RendererObject, type Tokens } from "marked";
import { api } from "../lib/api";
import { t, LANGUAGES, useLang } from "../lib/i18n";
import type { DocNode, DocPage } from "../lib/types";
import { Card, Button } from "../components/ui/primitives";

const GROUP_LABELS: Record<string, string> = {
  root: "入门指南",
  config: "配置与 YAML",
  api: "API 参考",
  dev: "开发文档",
  audit: "审计与验证",
  archive: "历史归档",
  repo: "仓库根文档",
};

/** 语言代码 → 原生名（`en` → English）。用于「以下为 xx 原文」提示。 */
const LANG_NATIVE = new Map<string, string>(LANGUAGES.map((l) => [l.code, l.native]));
const langName = (code: string) => LANG_NATIVE.get(code) ?? code;

/** 仓库根命名空间前缀，与后端 settings.DOC_REPO_PREFIX 对齐。 */
const REPO_PREFIX = "repo/";

/** 带协议的外部链接（http/https/mailto/…）——交回浏览器处理。 */
const HAS_SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i;

marked.setOptions({ gfm: true, breaks: false });

/** HTML 转义。marked v5+ 已移除内置 sanitize，原始 HTML 一律按文本输出。 */
const escapeHtml = (s: string) =>
  s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");

/** 危险协议：javascript:/vbscript: 点击即执行；data: 可藏 text/html 与 SVG 脚本。 */
const DANGEROUS_URL_RE = /^\s*(?:javascript|vbscript|data):/i;

/** 死链判定（渲染期由 marked link renderer 调用）。
 *  判定规则依赖组件 state（allIds / docId / pageIds），而 renderer 只在模块级
 *  注册一次，所以用 ref 转发当前渲染周期的判定函数。 */
const deadLinkRef: { current: ((href: string) => boolean) | null } = { current: null };

/** marked renderer 覆写（零依赖消毒，不引 DOMPurify/sanitize-html）：
 *  ① 原始 HTML 块 / 行内标签一律转义为文本 —— <script>、<img onerror> 不再进 DOM；
 *  ② 链接与图片的 javascript:/vbscript:/data: 协议一律丢弃（链接退化为纯文本）；
 *  ③ 死链在渲染期直接标记，不再事后操作 DOM（消除与 React 的竞争）。 */
const safeRenderer: RendererObject = {
  html: ({ text }: Tokens.HTML | Tokens.Tag) => escapeHtml(text),
  link({ href, title, tokens }) {
    const text = this.parser.parseInline(tokens);
    // 危险协议（javascript:/vbscript:/data:）：链接退化为纯文本，不可点
    if (DANGEROUS_URL_RE.test(href)) return text;
    const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
    if (deadLinkRef.current?.(href)) {
      return `<a class="doc-link-dead" aria-disabled="true" title="${escapeHtml(t("该文档未收录到本应用"))}">${text}</a>`;
    }
    return `<a href="${escapeHtml(href)}"${titleAttr}>${text}</a>`;
  },
  image({ href, title, text }) {
    const safeHref = DANGEROUS_URL_RE.test(href) ? "" : href;
    const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
    return `<img src="${escapeHtml(safeHref)}" alt="${escapeHtml(text)}"${titleAttr}>`;
  },
};

marked.use({ renderer: safeRenderer });

/** markdown → 消毒后的 HTML（导出供单测直接断言无可执行 HTML）。 */
export function renderMarkdown(md: string): string {
  try {
    return marked.parse(md) as string;
  } catch {
    return `<pre>${md.replace(/</g, "&lt;")}</pre>`;
  }
}

export function Docs() {
  const params = useParams();
  const navigate = useNavigate();
  // 文档语言跟随 UI 语言：切换语言要重新取树与正文（后端按 X-Console-Lang 取变体）
  const lang = useLang();
  const contentRef = useRef<HTMLDivElement>(null);
  const [tree, setTree] = useState<DocNode[]>([]);
  const [treeError, setTreeError] = useState<string | null>(null);
  const [pageIds, setPageIds] = useState<string[]>([]);
  const [page, setPage] = useState<DocPage | null>(null);
  const [docError, setDocError] = useState<string | null>(null);
  const [loadingDoc, setLoadingDoc] = useState(false);
  const [search, setSearch] = useState("");
  const [results, setResults] = useState<{ id: string; title: string; snippet: string }[]>([]);
  // 路由为 docs/:docId/*——子目录文档（如 dev/architecture）的完整 id
  // = docId 与 splat 两段拼接，否则永远只请求第一段（dev → not found）
  const splat = (params as Record<string, string | undefined>)["*"];
  const docId = [params.docId, splat].filter(Boolean).join("/") || "INDEX";

  const loadPage = (id: string) => {
    setLoadingDoc(true);
    setDocError(null);
    api
      .docPage(id)
      .then(setPage)
      .catch((e) => {
        setPage(null);
        setDocError(String(e?.message ?? e));
      })
      .finally(() => setLoadingDoc(false));
  };

  // 目录加载失败不再静默：左侧导航整块空白 vs 错误态+重试，对用户是两回事
  const loadTree = () => {
    setTreeError(null);
    api
      .docTree()
      .then(setTree)
      .catch((e) => {
        setTree([]);
        setTreeError(String(e?.message ?? e));
      });
  };

  useEffect(() => {
    loadTree();
    // 可到达的 doc id 全集：正文里的 `../xxx.md` 靠它才解析得到（与语言无关）
    api.docPageIds().then(setPageIds).catch(() => setPageIds([]));
  }, [lang]);

  useEffect(() => {
    setPage(null);
    loadPage(docId);
  }, [docId, lang]);

  // 语言切换后重新检索，免得结果里留着旧语言的标题与摘要
  const lastLang = useRef(lang);
  useEffect(() => {
    if (lastLang.current !== lang && search.trim()) doSearch(search);
    lastLang.current = lang;
  }, [lang]);

  // 切换文档时回到顶部
  useEffect(() => {
    contentRef.current?.scrollTo({ top: 0 });
  }, [docId]);

  const doSearch = (q: string) => {
    setSearch(q);
    if (!q.trim()) return setResults([]);
    // 静默理由：搜索失败与「无匹配结果」界面等价，且用户会立即重输
    api.docSearch(q).then((r) => setResults(r.results)).catch(() => setResults([]));
  };

  /** 按标题文本定位（不依赖 anchor id，避免前后端 slug 规则差异）。 */
  const scrollToHeading = (text: string) => {
    const root = contentRef.current;
    if (!root) return;
    const nodes = root.querySelectorAll<HTMLElement>("h1,h2,h3,h4");
    for (const el of Array.from(nodes)) {
      if ((el.textContent ?? "").trim() === text.trim()) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
    }
  };

  /** 全部真实 doc id（后端可到达集 + 导航树），用于相对链接解析与失效校验 */
  const allIds = useMemo(() => {
    const ids = new Set<string>(pageIds);
    const walk = (nodes: DocNode[]) => {
      for (const n of nodes) {
        if (n.path) ids.add(n.id);
        walk(n.children ?? []);
      }
    };
    walk(tree);
    return ids;
  }, [tree, pageIds]);

  /** 组节点 id（config/api/dev/…）→ 该组落地页。
   *  正文里指目录的链接（`../config/`、`./`）因此跳到总览页而不是 404。 */
  const groupLanding = useMemo(() => {
    const landing = new Map<string, string>();
    for (const group of tree) {
      const kids = (group.children ?? []).filter((c) => c.path);
      if (!kids.length) continue;
      const index = kids.find((c) => c.id.endsWith("/index")) ?? kids[0];
      landing.set(group.id, index.id);
    }
    return landing;
  }, [tree]);

  /** 相对链接 → 完整 doc id。三种基准依次尝试：
   *  ① 相对当前文档目录（`..` 越出 docs/ 根 ⇒ 落入仓库根命名空间 `repo/…`）
   *  ② 仓库根相对（`repo/…`）  ③ docs/ 根相对
   *  每个候选再补一次「该目录的 README」与组落地页（`../config/` → 配置总览）。
   *  解析不到真实页面时返回 null，由调用方渲染成"未收录"。 */
  const resolveDocHref = (href: string, currentId: string): string | null => {
    // `.` / `./` 表示「当前目录」，交给 dir 落地，不能当空链接丢弃
    const rel = href.split("#")[0].replace(/^\.\//, "");
    const stripMd = (s: string) => s.replace(/\.md$/, "");
    const stripDocs = (s: string) => (s.startsWith("docs/") ? s.slice(5) : s);

    const joinFrom = (base: string[], path: string) => {
      const stack = [...base];
      let escaped = 0;
      for (const part of path.split("/")) {
        if (!part || part === ".") continue;
        if (part === "..") {
          if (stack.length) stack.pop();
          else escaped += 1;
          continue;
        }
        stack.push(part);
      }
      return stripMd((escaped ? REPO_PREFIX : "") + stack.join("/"));
    };

    const dir = currentId.includes("/") ? currentId.slice(0, currentId.lastIndexOf("/")) : "";
    const candidates: string[] = [];
    for (const c of [
      joinFrom(dir ? dir.split("/") : [], rel),
      stripMd(REPO_PREFIX + rel),
      stripMd(stripDocs(rel)),
    ]) {
      if (!c) continue;
      candidates.push(c, `${c}/README`);
      // 仓库命名空间里再写 `docs/…` ⇒ 落回 docs 命名空间
      if (c.startsWith(`${REPO_PREFIX}docs/`)) candidates.push(c.slice(REPO_PREFIX.length + 5));
    }

    for (const c of candidates) {
      if (allIds.has(c)) return c;
      const landing = groupLanding.get(c);
      if (landing) return landing;
    }
    return null;
  };

  /** 死链判定在渲染期完成（渲染前刷新 ref）——旧实现用 useEffect 事后改
   *  a.dataset/class，与 React 渲染竞争；id 全集未就绪时不标记，避免误伤好链接。
   *  必须放在 resolveDocHref / allIds / groupLanding 声明之后：本渲染周期内
   *  就会被下方 useMemo 的工厂调用，提前会踩 TDZ。 */
  deadLinkRef.current = (href: string) => {
    if (pageIds.length === 0) return false;
    if (!href || href.startsWith("#") || HAS_SCHEME_RE.test(href)) return false;
    return resolveDocHref(href, docId) === null;
  };

  const html = useMemo(
    () => (page ? renderMarkdown(page.markdown) : ""),
    [page, docId, allIds, groupLanding, pageIds.length],
  );

  /** 正文里的站内链接改为 SPA 跳转；外链新窗口打开。
   *  任何相对链接都不放行浏览器默认行为——否则会整页刷新并落到
   *  `/docs/<相对路径>` 这种不存在的路由上。
   *  死链（「未收录」）在渲染期已由 marked link renderer 去掉 href 并标记，
   *  这里 getAttribute("href") 拿到空串直接放过，点击无行为。 */
  const onContentClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const a = (e.target as HTMLElement).closest("a");
    if (!a) return;
    const href = a.getAttribute("href") ?? "";
    if (!href || href.startsWith("#")) return;
    if (/^https?:\/\//i.test(href)) {
      e.preventDefault();
      window.open(href, "_blank", "noopener,noreferrer");
      return;
    }
    if (HAS_SCHEME_RE.test(href)) return; // mailto:/tel: 等交回浏览器
    e.preventDefault();
    const target = resolveDocHref(href, docId);
    if (target) navigate(`/docs/${target}`);
  };

  return (
    <div className="flex h-full">
      {/* ── tree ── */}
      <aside className="flex w-56 shrink-0 flex-col overflow-y-auto bg-surface-2 xl:w-64">
        <div className="px-4 py-3">
          <input
            value={search}
            onChange={(e) => doSearch(e.target.value)}
            placeholder={t("搜索文档…")}
            aria-label={t("搜索文档…")}
            className="h-8 w-full rounded-chip border border-hairline bg-surface-deep px-2.5 text-xs text-ink outline-none focus-visible:ring-2 focus-visible:ring-primary/70 focus:border-primary"
          />
        </div>
        <div className="hairline" />
        <nav className="flex-1 px-2 py-2">
          {treeError ? (
            /* 目录失败：错误态 + 重试（与正文区 docPage 失败卡片同一模式），
               不再静默渲染成空白导航 */
            <div className="mx-1 mt-2 rounded-card border border-hairline bg-surface-2 px-3 py-3">
              <p className="mb-1 text-xs font-semibold text-warn">{t("文档目录加载失败")}</p>
              <p className="mb-2 break-all font-mono text-[11px] text-ink-dim">{treeError}</p>
              <Button kind="ghost" className="h-7 px-2 text-[11px]" onClick={loadTree}>
                {t("重试")}
              </Button>
            </div>
          ) : search && results.length > 0 ? (
            results
              .filter((r) => allIds.has(r.id)) // 分组节点等非页面 id 不允许进入导航
              .map((r) => (
              <Link
                key={r.id}
                to={`/docs/${r.id}`}
                onClick={() => doSearch("")}
                className="block rounded-chip px-2 py-1.5 text-[13px] text-ink-mute hover:bg-surface hover:text-ink"
              >
                <div>{r.title}</div>
                <div className="text-[11px] text-ink-dim">{r.snippet}</div>
              </Link>
            ))
          ) : (
            tree.map((group) => (
              <div key={group.id} className="mb-2">
                <div className="px-2 py-1 text-[11px] font-semibold uppercase tracking-[0.5px] text-ink-dim">
                  {t(GROUP_LABELS[group.id] ?? group.title)}
                </div>
                {(group.children ?? []).filter((c) => c.path).map((c) => (
                  <Link
                    key={c.id}
                    to={`/docs/${c.id}`}
                    className={`block rounded-chip px-2 py-1.5 text-[13px] transition ${
                      c.id === docId
                        ? "bg-primary-soft font-semibold text-ink"
                        : "text-ink-mute hover:bg-surface hover:text-ink"
                    }`}
                  >
                    {c.title.replace(/^[\d.]+ /, "")}
                  </Link>
                ))}
              </div>
            ))
          )}
        </nav>
      </aside>

      {/* ── content ── */}
      <section className="flex min-w-0 flex-1 flex-col">
        {!search && (
          <div className="flex h-12 shrink-0 items-center justify-between border-b border-hairline px-6">
            <h1 className="truncate text-[15px] font-semibold">{page?.title ?? docId}</h1>
            <div className="flex shrink-0 gap-2">
              {page?.prev && (
                <Link to={`/docs/${page.prev}`} className="text-xs text-ink-mute hover:text-ink">
                  {t("← 上一篇")}
                </Link>
              )}
              {page?.next && (
                <Link to={`/docs/${page.next}`} className="text-xs text-ink-mute hover:text-ink">
                  {t("下一篇 →")}
                </Link>
              )}
            </div>
          </div>
        )}
        <div ref={contentRef} className="min-h-0 flex-1 overflow-y-auto px-8 py-6">
          {search && results.length > 0 ? (
            <Card>
              <p className="text-xs text-ink-dim">
                {t("搜索「{q}」共 {n} 条结果，点击左侧条目打开。", { q: search, n: results.length })}
              </p>
            </Card>
          ) : page ? (
            <>
              {/* 后端回退了语言（这篇还没译文）——明说，别静默端上别的语言。
                  lang 为 null = 该目录命名混杂、后端不宣称语言：中文用户看到的就是中文
                  原文，无需提示；但主动切到 en/fr 的用户仍应知道这篇没有对应译文。 */}
              {(page.lang ? page.lang !== page.requested_lang : page.requested_lang !== "zh") && (
                <p className="mb-4 max-w-3xl rounded-chip border border-hairline bg-surface-2 px-3 py-2 text-xs text-ink-dim">
                  {page.lang
                    ? t("本文暂无当前语言的译文 —— 以下为原文（{lang}）。", { lang: langName(page.lang) })
                    : t("本文暂无当前语言的译文 —— 以下为原文。")}
                </p>
              )}
              <div
                className="prose-console max-w-3xl"
                onClick={onContentClick}
                dangerouslySetInnerHTML={{ __html: html }}
              />
            </>
          ) : loadingDoc ? (
            <div className="flex items-center gap-2 text-ink-dim">
              <span className="h-3.5 w-3.5 animate-spin rounded-full border border-divider border-t-primary" />
              {t("加载中…")}
            </div>
          ) : (
            <Card>
              <p className="mb-2 text-sm font-semibold text-warn">{t("文档加载失败")}</p>
              <p className="mb-3 font-mono text-xs text-ink-dim">{docError ?? t("未知错误")}</p>
              <div className="flex gap-2">
                <Button kind="ghost" onClick={() => loadPage(docId)}>
                  {t("重试")}
                </Button>
                <Button
                  kind="ghost"
                  onClick={() => {
                    setDocError(null);
                    navigate("/docs/INDEX");
                  }}
                >
                  {t("返回文档首页")}
                </Button>
              </div>
            </Card>
          )}
        </div>
      </section>

      {/* ── TOC ── */}
      {page?.toc && page.toc.length > 0 && !search && (
        <aside className="hidden w-56 shrink-0 overflow-y-auto border-l border-hairline bg-surface-2 px-4 py-4 2xl:block">
          <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-[0.6px] text-ink-dim">{t("本页目录")}</h3>
          {page.toc.map((t) => (
            <button
              key={t.anchor}
              onClick={() => scrollToHeading(t.text)}
              className={`block w-full py-1 text-left text-[12px] text-ink-mute hover:text-ink ${
                Number(t.level) > 1 ? "pl-3" : ""
              }`}
            >
              {t.text}
            </button>
          ))}
        </aside>
      )}
    </div>
  );
}
