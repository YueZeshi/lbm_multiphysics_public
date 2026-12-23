"""Case CRUD — the unit of work in the UI.

错误形制（P1-16，2026-10-24 整改）：本 router 全部 HTTPException 的 detail
都是对象 ``{"message": ..., "errors": [...]}``——与 main.py 领域错误处理
（BuildError/CaseDataError → 422）和前端 lib/api.ts 的结构化错误解析同一
形状。旧的裸字符串形（``HTTPException(404, "case x not found")``）全部收敛，
契约只有单一真值。
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from ..schemas import (
    CaseCreateRequest,
    CaseImportRequest,
    CaseImportResponse,
    CaseParseRequest,
    CaseParseResponse,
    CasePatchRequest,
    CaseRenameRequest,
    CaseSummary,
    ValidateResponse,
    YamlPreview,
)
from ..services import bridge, case_store

router = APIRouter(prefix="/cases", tags=["cases"])


def _not_found(what: str) -> HTTPException:
    return HTTPException(404, {"message": what, "errors": [what]})


@router.get("", response_model=list[CaseSummary])
def list_cases():
    return case_store.list_cases()


@router.post("", response_model=CaseSummary, status_code=201)
def create_case(payload: CaseCreateRequest):
    return case_store.create_case(payload.model_dump())


@router.get("/{case_id}", response_model=CaseSummary)
def get_case(case_id: str):
    c = case_store.get_case(case_id)
    if not c:
        raise _not_found(f"算例 {case_id} 不存在")
    return c


@router.delete("/{case_id}")
def delete_case(case_id: str):
    """删除算例。``dir_removed=False`` 表示索引条目已删但磁盘目录残留
    （宿主沙箱的安全删除守卫会拦截，不是本次请求的失败）。"""
    if not case_store.delete_case(case_id):
        raise _not_found(f"算例 {case_id} 不存在")
    return {"deleted": case_id, "dir_removed": not case_store.case_dir(case_id).exists()}


@router.get("/{case_id}/config")
def get_config(case_id: str):
    cfg = case_store.read_config(case_id)
    if cfg is None:
        raise _not_found("配置不存在")
    return cfg


@router.patch("/{case_id}/config", response_model=YamlPreview)
def patch_config(case_id: str, body: CasePatchRequest):
    updated = case_store.update_case(case_id, config=body.config)
    if not updated:
        raise _not_found(f"算例 {case_id} 不存在")
    # P2-21：回显**落盘后读回**的内容，而不是把客户端输入重 dump 一遍——
    # update_case 经 bridge.write_config（求解器 write_case / codec）可能
    # 重排键序、补默认值、统一浮点写法，旧回显与磁盘内容不一致，用户
    # 「看到的不一定是存下的」。
    on_disk = case_store.read_config(case_id)
    return YamlPreview(yaml=bridge.dump_yaml(on_disk if on_disk is not None else body.config))


@router.post("/{case_id}/rename", response_model=CaseSummary)
def rename_case(case_id: str, body: CaseRenameRequest):
    """Rename a case — updates both the index metadata and YAML basic.name."""
    new_name = body.name.strip()
    if not new_name:
        raise HTTPException(
            422, {"message": "名称不能为空", "errors": ["name must not be empty"]}
        )
    case = case_store.get_case(case_id)
    if not case:
        raise _not_found(f"算例 {case_id} 不存在")
    cfg = case_store.read_config(case_id)
    if cfg is not None:
        basic = cfg.get("basic")
        if not isinstance(basic, dict):
            basic = cfg["basic"] = {}
        basic["name"] = new_name
        case_store.update_case(case_id, config=cfg, name=new_name)
    else:
        case_store.update_case(case_id, name=new_name)
    updated = case_store.get_case(case_id)
    if updated is None:
        # 并发删除：条目已不在索引里。断言会把这种竞态变成 500（AssertionError
        # 不是 HTTPException），这里按「找不到」如实回答。
        raise _not_found(f"算例 {case_id} 不存在（重命名后）")
    return updated


@router.get("/{case_id}/form")
def get_case_form(case_id: str):
    """Reverse-mapped ``build_case`` kwargs for the Setup edit mode."""
    case = case_store.get_case(case_id)
    if not case:
        raise _not_found(f"算例 {case_id} 不存在")
    cfg = case_store.read_config(case_id)
    if not cfg:
        raise _not_found(f"算例 {case_id} 没有配置")
    return bridge.config_to_kwargs(cfg)


@router.post("/{case_id}/rebuild", response_model=CaseSummary)
def rebuild_case(case_id: str, payload: CaseCreateRequest):
    """Rebuild and overwrite the case config from edited Setup form kwargs."""
    case = case_store.get_case(case_id)
    if not case:
        raise _not_found(f"算例 {case_id} 不存在")
    cfg = bridge.build_config(**payload.model_dump())
    case_store.update_case(case_id, config=cfg)
    updated = case_store.get_case(case_id)
    if updated is None:
        raise _not_found(f"算例 {case_id} 不存在（重建后）")
    return updated


@router.get("/{case_id}/yaml", response_class=PlainTextResponse)
def get_yaml(case_id: str):
    cfg = case_store.read_config(case_id)
    if cfg is None:
        raise _not_found("配置不存在")
    return bridge.dump_yaml(cfg)


@router.post("/parse", response_model=CaseParseResponse)
def parse_yaml(body: CaseParseRequest):
    """只读解析 —— 导入对话框的预览，不落盘、不改索引。"""
    try:
        cfg = bridge.load_yaml(body.yaml)
    except Exception as exc:
        return CaseParseResponse(ok=False, errors=[f"YAML 解析失败：{exc}"])
    if not cfg:
        return CaseParseResponse(ok=False, errors=["YAML 内容为空或不是映射结构"])
    errors, warnings, _normalised = bridge.validate_config(cfg)
    return CaseParseResponse(
        ok=not errors,
        config=cfg,
        summary=bridge.summarise_config(cfg),
        errors=errors,
        warnings=warnings,
    )


@router.post("/import", response_model=CaseImportResponse, status_code=201)
def import_case(body: CaseImportRequest):
    """Import a raw YAML document as a new case.

    解析用 ruamel（与求解器同解析器）。默认跑一遍 build_case 往返校验，
    失败返回 422 + errors；前端可让用户勾选「忽略校验」重发
    （``skip_validation=True``）只做解析落盘。

    同名撞车：默认新建 + 自动加后缀（``renamed=True``）；
    ``overwrite=True`` 时覆盖已有同名算例（``overwritten=True``）。
    """
    try:
        cfg = bridge.load_yaml(body.yaml)
    except Exception as exc:
        raise HTTPException(422, {"message": f"YAML 解析失败：{exc}", "errors": [str(exc)]}) from exc
    if not cfg:
        raise HTTPException(422, {"message": "YAML 内容为空或不是映射结构"})

    warnings: list[str] = []
    if not body.skip_validation:
        errors, warnings, _normalised = bridge.validate_config(cfg)
        if errors:
            raise HTTPException(422, {"message": "配置校验未通过", "errors": errors, "warnings": warnings})

    case, renamed, overwritten = case_store.import_case(cfg, name=body.name, overwrite=body.overwrite)
    return CaseImportResponse(
        case=case,
        yaml=bridge.dump_yaml(cfg),
        warnings=warnings,
        renamed=renamed,
        overwritten=overwritten,
    )


@router.post("/validate", response_model=ValidateResponse)
def validate(body: CasePatchRequest):
    errors, warnings, normalised = bridge.validate_config(body.config)
    return ValidateResponse(ok=not errors, errors=errors, warnings=warnings, normalised=normalised)


@router.post("/preview", response_model=YamlPreview)
def preview(payload: CaseCreateRequest):
    cfg = bridge.build_config(**payload.model_dump())
    return YamlPreview(yaml=bridge.dump_yaml(cfg))


# ────────────────────────────────────────────────────────────────
# 已删除：POST /{case_id}/status?status=（P1-15，2026-10-24）
# 该端点允许客户端把任意状态写进索引（idle→running、failed→idle…），
# 列表页与监控页因此可以显示假状态。删除前全仓 + 远端 git grep 扫描：
# 前端 web/src（含 lib/api.ts）、scripts/、docs/ 均无调用点——唯一提到
# 它的是评审报告本身。按 R16「响亮失败」路线删除而不是补状态机：
# 没人用的公共端点留着就是待触发的漏洞面。算例状态只由 run_manager
# 生命周期事件回写（start/_pump/stop），那是唯一真值来源。
# ────────────────────────────────────────────────────────────────
