"""Docs router — the in-app User Guide backed by ``docs/``.

Endpoints:

* ``GET /api/docs/tree``            — grouped navigation tree
* ``GET /api/docs/page/{doc_id}``   — markdown + TOC + prev/next
* ``GET /api/docs/search?q=``       — full-text search
* ``GET /api/docs/repo-index``      — 仓库根命名空间可解析的 doc id 清单
* ``GET /api/docs/section-map``     — YAML section -> doc id (for "?" links)

语言：前端在 ``lib/api.ts`` 里给每个请求带上 ``X-Console-Lang``（取值与 UI 的
zh/en/fr 一致）。文档有多语言变体时按它取正文/标题；缺译文则回退，并由
``DocPage.lang`` / ``requested_lang`` 回报差异，视图据此提示而不是静默端上
别的语言。``page-ids`` / ``section-map`` 与语言无关，故不读该 header。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException

from ..schemas import DocNode, DocPage
from ..services import doc_index

router = APIRouter(prefix="/docs", tags=["docs"])


def _lang(x_console_lang: str | None = Header(default=None, alias="X-Console-Lang")) -> str:
    """请求语言：前端统一注入的 header；缺失 / 未知一律回落默认语言。"""
    return doc_index.normalize_lang(x_console_lang)


@router.get("/tree", response_model=list[DocNode])
def tree(lang: str = Depends(_lang)):
    return doc_index.build_tree(lang)


@router.get("/page/{doc_id:path}", response_model=DocPage)
def page(doc_id: str, lang: str = Depends(_lang)):
    doc = doc_index.get_page(doc_id, lang)
    if doc is None:
        raise HTTPException(
            404, {"message": f"文档 {doc_id} 不存在", "errors": [f"doc {doc_id} not found"]}
        )
    return doc


@router.get("/search")
def search(q: str, limit: int = 20, lang: str = Depends(_lang)):
    return {"query": q, "results": doc_index.search(q, lang, limit=limit)}


@router.get("/page-ids", response_model=list[str])
def page_ids():
    """前端可到达的全部 doc id（docs/ 全文 + 仓库根命名空间）。

    Docs 视图用它把正文里的相对链接还原成 doc id，并判定链接可达性：
    解析不到真实文档的相对链接会渲染为"未收录"，而不是静默失效。
    """
    return doc_index.page_ids()


@router.get("/section-map")
def section_map():
    """Config section -> doc id. The Setup view uses this for per-field help links."""
    return doc_index.doc_map()
