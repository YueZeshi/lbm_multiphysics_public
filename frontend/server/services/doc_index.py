"""In-app User Guide — turns ``docs/`` into a navigable, linkable knowledge base.

Three responsibilities:

1. **Index**  — walk ``docs/`` (recursively, skipping figures/archive) and build
   a tree with a human title taken from the first H1.
2. **Render** — serve the raw markdown plus a heading TOC and prev/next links so
   the Docs view can paginate like a real docs site.
3. **Anchors** — map *config sections* (``basic``, ``boundaryCondition``, …) to
   the exact doc page, so every field in the Setup view can deep-link to the
   paragraph that explains it. This is what makes the guide feel "built in"
   rather than bolted on.

Two id namespaces (see ``settings.DOC_REPO_PREFIX``):

* ``<path under docs/>``           — the guide itself, e.g. ``config/basic``
* ``repo/<path under repo root>``  — everything ``docs/`` cross-references with
  ``../`` (README, DESIGN, AGENTS, ``tests/docs/experiments/…``). Without it,
  those links resolve to nothing and clicking them silently does nothing.

Language variants
-----------------

A doc may exist in several languages. The *physical file* decides:

* ``foo.md``         — the primary version. Its language is the **layer
  default**: ``docs/`` is Chinese-primary (``docs/dev/doc-conventions.md``
  §1.1 「用户面 / 技术审计」), the repo root is English-primary (README /
  AGENTS / DESIGN / PROJECT / CHANGELOG are English, Chinese lives in
  ``.zh.md``).
* ``foo.<lang>.md``  — an explicit translation (``.en`` / ``.fr`` / ``.zh``).
  The legacy underscore spelling ``foo_zh.md`` means the same as
  ``foo.zh.md``.

Logical ids stay language-independent: ``foo.en`` and ``foo`` both address the
section ``foo``, and which file gets served depends on the requested language.
The fallback chain always ends in *something readable* instead of a 404, so
``DocPage.lang`` / ``DocPage.requested_lang`` are reported back and the Docs
view can warn 「本文暂无译文」rather than silently showing the wrong language.
"""
from __future__ import annotations

import hashlib
import re
import time
from functools import lru_cache
from pathlib import Path

from .. import settings
from ..schemas import DocNode, DocPage

RE_H1 = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
RE_H = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
RE_FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)

# ── 语言变体 ──────────────────────────────────────────────────────
# 支持的语言，与前端 `src/lib/i18n.ts` 的 Lang 联合类型保持一致。
# 新增语言 = ① 此处加码 ② 前端 LANGUAGES/词典加码 ③ 后加译文文件即可。
SUPPORTED_LANGS: tuple[str, ...] = ("zh", "en", "fr")
DEFAULT_LANG = "zh"

# 文档「主版本」（无后缀文件）的基准语言，按命名空间分层。见模块 docstring。
BASE_LANG_BY_NS: dict[str, str] = {"docs": DEFAULT_LANG, settings.DOC_REPO_PREFIX: "en"}

# 主版本语言**不宣称**的 docs/ 子目录：命名早于本规范、中英混杂，一条规则概括不了
# （archive/CONTEXT.md 是英文全文，同名 .zh.md 才是中文摘要）。只影响「本文暂无
# 译文」提示是否出现——取文顺序不受影响。**不要改成按内容猜语言**：实测中文
# docs/config/minimal.md 的中文占比 0.052，而英文 CONTRIBUTING.md 是 0.064，两者重叠。
UNCLAIMED_DOC_DIRS = {"archive"}

# `dev/i18n.en` → ("dev/i18n", "en")；`README_zh` → ("README", "zh")。
# 点号形式是规范写法，`_zh` 是历史写法（docs/README_zh.md、根 README_zh.md）。
_LANG_SUFFIX_RE = re.compile(r"^(?P<base>.+?)[._](?P<lang>zh|en|fr)$")

# Root-level docs are pinned first, then grouped directories.
# 用**逻辑名**（去掉语言后缀）而非物理文件名——这样 README 无论落在
# README.md 还是 README_zh.md 上，都还排在最前。
_ROOT_ORDER = ["README", "CONFIG", "API", "INDEX", "PLAN"]

_GROUP_LABELS = {
    "root": "入门指南",
    "config": "配置与 YAML",
    "api": "API 参考",
    "dev": "开发文档",
    "archive": "历史归档",
    settings.DOC_REPO_PREFIX: "仓库根文档",
}

# 仓库根命名空间里任何层级都跳过的目录（构建产物 / 缓存）。
_REPO_JUNK_DIRS = {"node_modules", "dist", "build", "__pycache__", "tmp"}

_CACHE_TTL = 5.0
_cache: dict[str, tuple[float, object]] = {}


def _cached(key: str, builder):
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < _CACHE_TTL:
        return hit[1]
    value = builder()
    _cache[key] = (now, value)
    return value


# ────────────────────────────────────────────────────────────────
# Language variants (see module docstring)
# ────────────────────────────────────────────────────────────────
def normalize_lang(lang: str | None) -> str:
    """把请求语言收敛到受支持集合；缺失/未知一律回落默认语言。"""
    if not lang:
        return DEFAULT_LANG
    code = lang.strip().lower().split("-")[0]  # `en-US` → `en`
    return code if code in SUPPORTED_LANGS else DEFAULT_LANG


def split_lang(stem: str) -> tuple[str, str | None]:
    """逻辑名（已去掉 ``.md``）→ (基准名, 语言)。

    ``dev/i18n.en`` → ``("dev/i18n", "en")``；``README_zh`` → ``("README", "zh")``；
    无语言后缀 → ``("dev/i18n", None)``，语言由所在层决定。
    """
    m = _LANG_SUFFIX_RE.match(stem)
    if not m:
        return stem, None
    return m.group("base"), m.group("lang")


def canonical_id(stem: str) -> str:
    """物理文件名（去掉 ``.md``）→ 与语言无关的逻辑 doc id。"""
    return split_lang(stem)[0]


def lang_preference(lang: str) -> list[str | None]:
    """变体的尝试顺序；``None`` 代表无后缀的主版本。

    请求语言的显式译文 → 主版本 → 其余语言兜底。**始终给得出东西**：
    宁可回落到别的语言（前端据此提示「本文暂无译文」），也不要 404。
    """
    order: list[str | None] = [lang, None]
    order.extend(code for code in SUPPORTED_LANGS if code != lang)
    return order


def variants_in(directory: Path) -> dict[str, dict[str | None, Path]]:
    """目录内 ``*.md`` → ``{基准名: {语言键: 文件}}``（语言键 None = 无后缀）。

    只有**同目录**才算同一份文档的变体：``docs/dev/i18n.md`` 与
    ``docs/dev/i18n.en.md`` 是一对，``docs/i18n.en.md`` 不是。
    """
    out: dict[str, dict[str | None, Path]] = {}
    try:
        entries = sorted(directory.glob("*.md"))
    except OSError:
        return out
    for p in entries:
        if not p.is_file():
            continue
        base, code = split_lang(p.name[:-3])
        out.setdefault(base, {})[code] = p
    return out


def docs_base_lang(rel_dir: str) -> str | None:
    """``docs/`` 下某目录（相对 docs/，``.`` 表示根）里主版本的语言；None = 不宣称。"""
    if rel_dir in ("", "."):
        return BASE_LANG_BY_NS["docs"]
    return None if rel_dir.split("/")[0] in UNCLAIMED_DOC_DIRS else BASE_LANG_BY_NS["docs"]


def repo_base_lang(rel_dir: str) -> str | None:
    """``repo/`` 下某目录（相对仓库根，``.`` 表示根）里主版本的语言；None = 不宣称。

    仓库根命名空间是「根级英文 + 子目录多为中文」的混合体：根级
    ``README/CONFIG/API/PROJECT/DESIGN/AGENTS/CHANGELOG`` 都是英文，而
    ``frontend/DEVELOPMENT.md``、``scripts/README.md``、``benchmarks/*/README.md``、
    ``tests/docs/experiments/*`` 基本是中文，同目录里还夹着英文单篇
    （``benchmarks/vv2d/RESULTS.md``、``scripts/yaml/README.md``）。

    逐目录列举既脆又会漏，一条规则概括不了 —— 所以**只有根级宣称英文，子目录一律
    不宣称**。这样前端在用户切到非中文时会提示「本文暂无译文」，而不是把中文文档
    谎报成 ``en`` 后静默显示中文（那正是「切换语言文档不切换」的观感来源）。
    """
    return BASE_LANG_BY_NS[settings.DOC_REPO_PREFIX] if rel_dir in ("", ".") else None


def pick_variant(
    table: dict[str | None, Path], base_lang: str | None, lang: str
) -> tuple[Path, str | None] | None:
    """按偏好选出该逻辑文档的物理文件，并回报**它实际的语言**（None = 不宣称）。"""
    for key in lang_preference(lang):
        path = table.get(key)
        if path is not None:
            return path, (key or base_lang)
    return None


# ────────────────────────────────────────────────────────────────
# Path resolution (docs/ namespace + repo-root namespace)
# ────────────────────────────────────────────────────────────────
def repo_doc_id(rel: str) -> str:
    """仓库根相对路径（可带 ``.md``）→ 前端 doc id。"""
    if rel.endswith(".md"):
        rel = rel[:-3]
    return f"{settings.DOC_REPO_PREFIX}/{rel}"


def _repo_parts_ok(parts: tuple[str, ...]) -> bool:
    """仓库根命名空间的可达性策略：不含隐藏/下划线目录、不含构建产物。"""
    if not parts:
        return False
    if parts[0] in settings.DOC_REPO_EXCLUDE_DIRS:
        return False
    return not any(
        part.startswith((".", "_")) or part in _REPO_JUNK_DIRS for part in parts
    )


def _repo_path(doc_id: str, lang: str) -> tuple[Path, str | None] | None:
    """``repo/…`` → (仓库内实际 markdown, 其语言)；越界 / 黑名单 / 不存在 → None。

    语言变体只认**同目录**：``repo/AGENTS`` 命中 ``CONTRIBUTING.md`` 或 ``CONTRIBUTING.zh.md``，
    而 ``repo/tests/docs/experiments/foo`` 只在那个目录里找。
    """
    prefix = f"{settings.DOC_REPO_PREFIX}/"
    if not doc_id.startswith(prefix):
        return None
    rel = doc_id[len(prefix):].strip("/")
    if not rel:
        return None
    root = settings.REPO_ROOT.resolve()
    stem = rel[:-3] if rel.endswith(".md") else rel
    base = canonical_id(stem)
    directory, _, name = base.rpartition("/")
    if not name:
        return None
    try:
        parent = (root / directory).resolve() if directory else root
    except OSError:
        return None
    try:
        parts = parent.relative_to(root).parts
    except ValueError:  # `..` 穿越出仓库根
        return None
    if not _repo_parts_ok(parts + (name,)):
        return None
    table = variants_in(parent).get(name)
    if not table:
        return None
    rel_dir = "/".join(parts) if parts else "."
    return pick_variant(table, repo_base_lang(rel_dir), lang)


def _docs_path(doc_id: str, lang: str) -> tuple[Path, str | None] | None:
    """``docs/`` 命名空间的 doc id → (实际路径, 其语言)；越界 → None。"""
    root = settings.DOCS_DIR.resolve()
    base = canonical_id(doc_id.strip("/"))
    directory, _, name = base.rpartition("/")
    if not name:
        return None
    try:
        parent = (root / directory).resolve() if directory else root
    except OSError:
        return None
    try:
        parent.relative_to(root)
    except ValueError:  # `../` 穿越出 docs/
        return None
    table = variants_in(parent).get(name)
    if not table:
        return None
    return pick_variant(table, docs_base_lang(parent.relative_to(root).as_posix()), lang)


def resolve_path(doc_id: str, lang: str = DEFAULT_LANG) -> tuple[Path, str | None] | None:
    """两个命名空间统一入口：先仓库根前缀，再 docs/ 相对路径。"""
    lang = normalize_lang(lang)
    return _repo_path(doc_id, lang) or _docs_path(doc_id, lang)


def _iter_repo_markdown():
    """遍历仓库根命名空间下的全部 markdown（剪枝，不进入黑名单目录）。"""
    root = settings.REPO_ROOT.resolve()
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if entry.is_dir():
                if name.startswith((".", "_")) or name in _REPO_JUNK_DIRS:
                    continue
                if directory == root and name in settings.DOC_REPO_EXCLUDE_DIRS:
                    continue
                stack.append(entry)
            elif entry.suffix == ".md":
                yield entry


# ────────────────────────────────────────────────────────────────
# Index
# ────────────────────────────────────────────────────────────────
def _title_of(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:4000]
    except Exception:
        return path.stem
    m = RE_H1.search(text)
    if m:
        return m.group(1).replace("—", "—").strip()
    return path.stem


def _rel(path: Path) -> str:
    return path.relative_to(settings.DOCS_DIR).as_posix()


def _group_of(rel: str) -> str:
    parts = rel.split("/")
    return parts[0] if len(parts) > 1 else "root"


def build_tree(lang: str = DEFAULT_LANG) -> list[DocNode]:
    lang = normalize_lang(lang)

    def _builder() -> list[DocNode]:
        docs = settings.DOCS_DIR
        if not docs.exists():
            return []
        base_lang = docs_base_lang(".")
        groups: dict[str, list[DocNode]] = {}

        def make_node(
            base: str, table: dict[str | None, Path], group: str, layer_lang: str | None
        ) -> DocNode | None:
            """同一逻辑文档的多语言文件 → 一个节点（正文/标题按当前语言取）。"""
            hit = pick_variant(table, layer_lang, lang)
            if hit is None:
                return None
            path, _ = hit
            rel = _rel(path)
            return DocNode(
                id=canonical_id(rel[:-3]),  # 逻辑 id 与语言无关
                title=_title_of(path),
                path=f"docs/{rel}",
                group=group,
            )

        # root-level markdown（_ROOT_ORDER 存逻辑名，置顶不受物理文件名影响）
        root_table = variants_in(docs)
        for base in list(_ROOT_ORDER) + [b for b in sorted(root_table) if b not in _ROOT_ORDER]:
            node = make_node(base, root_table.get(base) or {}, "root", base_lang)
            if node is not None:
                groups.setdefault("root", []).append(node)

        # sub-directories —— 语言变体只认同目录，故逐目录递归
        # （DOC_EXCLUDE_DIRS 在任何层级都剪枝，与旧行为一致）
        def walk(directory: Path, group: str) -> None:
            layer_lang = docs_base_lang(directory.relative_to(docs).as_posix())
            for base, table in sorted(variants_in(directory).items()):
                node = make_node(base, table, group, layer_lang)
                if node is not None:
                    groups.setdefault(group, []).append(node)
            for sub in sorted(p for p in directory.iterdir() if p.is_dir()):
                if sub.name in settings.DOC_EXCLUDE_DIRS:
                    continue
                walk(sub, group)

        for d in sorted(p for p in docs.iterdir() if p.is_dir()):
            if d.name in settings.DOC_EXCLUDE_DIRS:
                continue
            walk(d, d.name)

        # 仓库根文档 —— docs/ 正文里的 `../xxx.md` 目标。单独一组，
        # 导航保持精选（DOC_REPO_NAV），其余仓库文档只经正文链接可达。
        # DOC_REPO_NAV 只列**基准**文件即可：AGENTS + AGENTS.zh 会归并成一个节点。
        repo_nodes: list[DocNode] = []
        for rel in settings.DOC_REPO_NAV:
            hit = _repo_path(repo_doc_id(rel), lang)
            if hit is None:
                continue
            rp, _ = hit
            doc_id = repo_doc_id(rel)
            if any(n.id == doc_id for n in repo_nodes):
                continue
            repo_nodes.append(
                DocNode(
                    id=doc_id,
                    title=_title_of(rp),
                    path=rel,
                    group=settings.DOC_REPO_PREFIX,
                )
            )
        if repo_nodes:
            groups.setdefault(settings.DOC_REPO_PREFIX, []).extend(repo_nodes)

        nodes: list[DocNode] = []
        for gname in ["root", "config", "api", "dev", "archive"]:
            items = groups.pop(gname, None)
            if not items:
                continue
            nodes.append(
                DocNode(
                    id=gname,
                    title=_GROUP_LABELS.get(gname, gname),
                    path="",
                    group=gname,
                    children=items,
                )
            )
        for gname, items in sorted(groups.items()):
            nodes.append(
                DocNode(id=gname, title=_GROUP_LABELS.get(gname, gname), path="", group=gname, children=items)
            )
        return nodes

    return _cached(f"tree:{lang}", _builder)  # type: ignore[return-value]


def flat_order(lang: str = DEFAULT_LANG) -> list[str]:
    lang = normalize_lang(lang)

    def _builder() -> list[str]:
        return [c.id for n in build_tree(lang) for c in (n.children or [n])]

    return _cached(f"order:{lang}", _builder)  # type: ignore[return-value]


def page_ids() -> list[str]:
    """前端可到达的全部 doc id —— docs/ 下所有 markdown + 仓库根命名空间。

    Docs 视图据此判定正文内链能否跳转：解析不到真实文档的链接会被显式标记为
    "未收录"，而不是静默失效（点了没反应）。注意这里比导航树宽——archive/、
    figures/ 等不进导航，但正文里明确点名它们时仍应可读。

    每个物理文件同时登记**逻辑 id**（剥离语言后缀，导航/jump 用的规范形式）
    与**字面 id**：后者保住历史链接（正文里的 `foo.zh.md`、DOC_REPO_NAV 的
    旧写法）仍被判为可达，不会被误标成「未收录」。id 与请求语言无关。
    """

    def _builder() -> list[str]:
        ids: list[str] = []

        def add(prefix: str, stem: str) -> None:
            for candidate in (canonical_id(stem), stem):
                doc_id = f"{prefix}{candidate}"
                if candidate and doc_id not in ids:
                    ids.append(doc_id)

        if settings.DOCS_DIR.exists():
            for p in sorted(settings.DOCS_DIR.rglob("*.md")):
                add("", p.relative_to(settings.DOCS_DIR).as_posix()[:-3])
        root = settings.REPO_ROOT.resolve()
        for p in _iter_repo_markdown():
            add(f"{settings.DOC_REPO_PREFIX}/", p.relative_to(root).as_posix()[:-3])
        return ids

    return _cached("page_ids", _builder)  # type: ignore[return-value]


# ────────────────────────────────────────────────────────────────
# Page
# ────────────────────────────────────────────────────────────────
def _slug(text: str) -> str:
    base = re.sub(r"[^\w\u4e00-\u9fff\- ]+", "", text).strip().lower().replace(" ", "-")
    return base or hashlib.md5(text.encode("utf-8")).hexdigest()[:8]


def get_page(doc_id: str, lang: str = DEFAULT_LANG) -> DocPage | None:
    """渲染一个逻辑文档；``lang`` 决定取哪个语言变体，缺失则按偏好回退。"""
    lang = normalize_lang(lang)
    root = settings.REPO_ROOT.resolve()
    hit = _repo_path(doc_id, lang)
    if hit is None:
        hit = _docs_path(doc_id, lang)
    if hit is None:
        return None
    path, served = hit
    label = path.relative_to(root).as_posix()
    # 逻辑 id 与请求写法无关：`dev/branch-management.zh` 与 `dev/branch-management`
    # 指向同一页，返回规范 id 才能与 flat_order() 的 prev/next 对得上。
    page_id = canonical_id(doc_id)
    raw = path.read_text(encoding="utf-8", errors="replace")

    # Strip fenced code blocks before harvesting headings so `# comments`
    # inside yaml/py samples never leak into the TOC.
    stripped = RE_FENCE.sub("", raw)
    toc: list[dict[str, str]] = []
    seen: dict[str, int] = {}
    for m in RE_H.finditer(stripped):
        level = len(m.group(1))
        text = m.group(2).strip()
        anchor = _slug(text)
        if anchor in seen:
            seen[anchor] += 1
            anchor = f"{anchor}-{seen[anchor]}"
        else:
            seen[anchor] = 0
        toc.append({"level": str(level), "text": text, "anchor": anchor})

    order = flat_order(lang)
    try:
        i = order.index(page_id)
    except ValueError:
        i = -1
    prev_id = order[i - 1] if i > 0 else None
    next_id = order[i + 1] if 0 <= i < len(order) - 1 else None

    title = toc[0]["text"] if toc else page_id
    return DocPage(
        id=page_id,
        title=title,
        path=label,
        markdown=raw,
        toc=[t for t in toc if int(t["level"]) <= 3],
        prev=prev_id,
        next=next_id,
        lang=served,
        requested_lang=lang,
    )


def _picked_docs(lang: str) -> dict[str, Path]:
    """``docs/`` 命名空间：逻辑 doc id → 当前语言选中的物理文件。

    比导航树宽（archive/ 等不进导航，但正文点名后应可搜到），且同一文档的
    多语言变体只算一条。
    """
    root = settings.DOCS_DIR
    out: dict[str, Path] = {}
    if not root.exists():
        return out
    directories: list[Path] = [root]
    for d in root.rglob("*"):
        if d.is_dir() and not any(
            part in settings.DOC_EXCLUDE_DIRS for part in d.relative_to(root).parts
        ):
            directories.append(d)
    for directory in directories:
        rel_dir = directory.relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        layer_lang = docs_base_lang(rel_dir)
        for base, table in variants_in(directory).items():
            hit = pick_variant(table, layer_lang, lang)
            if hit is not None:
                out.setdefault(f"{prefix}{base}", hit[0])
    return out


def _picked_repo(lang: str) -> dict[str, Path]:
    """仓库根命名空间：``repo/…`` doc id → 当前语言选中的物理文件。"""
    root = settings.REPO_ROOT.resolve()
    dirs: dict[Path, None] = {}
    for p in _iter_repo_markdown():
        dirs.setdefault(p.parent, None)
    out: dict[str, Path] = {}
    for directory in dirs:
        rel_dir = directory.relative_to(root).as_posix()
        layer_lang = repo_base_lang(rel_dir)
        for base, table in variants_in(directory).items():
            hit = pick_variant(table, layer_lang, lang)
            if hit is None:
                continue
            stem = base if rel_dir == "." else f"{rel_dir}/{base}"
            out.setdefault(repo_doc_id(stem), hit[0])
    return out


def _search_uncached(q: str, lang: str, limit: int) -> list[dict[str, str]]:
    """每次读遍 docs/ 全库 + 仓库全部 markdown（P2-18 缓存的就是这个）。"""
    picked = _picked_docs(lang) | _picked_repo(lang)

    out: list[dict[str, str]] = []
    for doc_id in sorted(picked):
        p = picked[doc_id]
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        low = text.lower()
        idx = low.find(q)
        if idx < 0:
            continue
        snippet = text[max(0, idx - 60) : idx + 120].replace("\n", " ")
        out.append(
            {
                "id": doc_id,
                "title": _title_of(p),
                "snippet": f"…{snippet}…",
            }
        )
        if len(out) >= limit:
            break
    return out


def search(q: str, lang: str = DEFAULT_LANG, limit: int = 20) -> list[dict[str, str]]:
    """Minimal full-text search across the guide (no external index needed).

    覆盖两个命名空间：docs/（id 相对 docs/）与仓库根（id 带 ``repo/`` 前缀），
    因此搜索结果与正文里的 ``../`` 链接指向同一个 doc id。
    每个逻辑文档只出一条（多语言变体按当前语言选中其一），否则 `foo` 与
    `foo.en` 会各出一条重复结果。

    P2-18：旧实现每请求读遍全库 markdown——后处理端点里最重的无缓存路径
    （Docs 搜索框每敲一个字一次全库扫描）。加 5s TTL 缓存（与
    ``build_tree``/``page_ids`` 的 ``_CACHE_TTL`` 同风格，key=规范化 query）。
    返回浅拷贝：调用方拿到的是副本，缓存本体不被外界改坏。
    """
    q = q.strip().lower()
    if not q:
        return []
    lang = normalize_lang(lang)
    results = _cached(f"search:{lang}:{q}:{limit}", lambda: _search_uncached(q, lang, limit))
    return [dict(r) for r in results]


# ────────────────────────────────────────────────────────────────
# Config section -> doc anchor map (powers the "?" links in Setup)
# ────────────────────────────────────────────────────────────────
SECTION_DOC_MAP: dict[str, str] = {
    "basic": "config/basic",
    "module": "config/basic",
    "spaceControl": "config/basic",
    "timeControl": "config/basic",
    "flowProperties": "config/flow",
    "thermalPropertiesFluid": "config/thermal",
    "thermalPropertiesSolid": "config/thermal",
    "radiationProperties": "config/thermal",
    "chemicalProperties": "config/chemical",
    "geometry": "config/geometry",
    "boundaryCondition": "config/bc",
    "initialCondition": "config/ic",
    "outputControl": "config/output",
    "debugSetting": "config/output",
    "minimal": "config/minimal",
}


def doc_for_section(section: str) -> str | None:
    return SECTION_DOC_MAP.get(section)


@lru_cache(maxsize=1)
def doc_map() -> dict[str, str]:
    return dict(SECTION_DOC_MAP)
