"""aot.py -- AOT export and yaml<->AOT manifest validation.

Role:
    Export one solver variant's kernels + fields as an AOT artifact dir; validate a yaml vs frozen.
Callers:
    ``src/LBM/app.py`` (re-exports this module at its footer).
"""

import logging
import os

# AOT 工件接口：①导出器 ②变体指纹（编译期冻结 vs 运行期可调）③校验器（不匹配 → AotMismatchError）。


class AotMismatchError(RuntimeError):
    """AOT 工件与目标 yaml 的编译期冻结项不匹配（绝不静默降级）。"""


def aot_fingerprint(cfg: dict) -> dict:
    """Compile-time frozen entries: any difference means a different AOT artifact.

    Runtime-tunable entries (BC values, IC values, darcy/emissivity, endTime, UDF formulas,
    sampling/output paths) are not part of the fingerprint."""
    basic = cfg.get("basic", {})
    modules = cfg.get("module", cfg.get("modules", {}))
    chem = cfg.get("chemicalProperties", {})
    species = chem.get("species", {})
    bc_types = {}
    for face, face_cfg in (cfg.get("boundaryCondition") or {}).items():
        bc_types[face] = {
            family: (entry or {}).get("type")
            for family, entry in (face_cfg or {}).items()
            if isinstance(entry, dict)
        }
    return {
        # canonical spelling is `basic.solver_type` (runner.py raises outside lbm|slbm).
        "solver": basic.get("solver_type", "lbm"),
        "dimension": basic.get("dimension"),
        "axisym": bool(basic.get("axisym", False)),
        "streaming": str(basic.get("streaming", "")).lower(),
        "collision": str(basic.get("collision", "")).lower(),
        "flags": {k: bool(modules.get(k, False)) for k in
                  ("flow", "temperature", "chemistry", "porous_media", "radiation",
                   "dpm", "volume_fraction")},
        "species": sorted(species.keys()),
        "species_states": {k: (v or {}).get("state") for k, v in species.items()},
        "reactions_count": len(chem.get("reactions") or []),
        "bc_types": bc_types,
        "grid": list((cfg.get("spaceControl", {}).get("geometry")) or []),
        "dx": cfg.get("spaceControl", {}).get("DX"),
        "geometry_zones": sorted((cfg.get("geometry") or {}).keys()),
        "poro_zones": sorted(
            k for k, v in ((cfg.get("initialCondition") or {}).get("solid") or {}).items()
            if (v or {}).get("type") == "poro"
        ),
    }


def _aot_owners(lb):
    """枚举持有 @ti.kernel 的 data-oriented 对象（本体 + 已知组件）。"""
    yield "lb", lb
    for comp in ("flow", "slbm"):
        obj = getattr(lb, comp, None)
        if obj is not None:
            yield f"lb.{comp}", obj


def _aot_collect_kernels(owner) -> dict:
    """收集 owner 的已绑定 @ti.kernel 方法（_primal 为 Kernel 实例）。"""
    from taichi.lang.kernel_impl import Kernel

    out = {}
    for name in dir(type(owner)):
        if name.startswith("__"):
            continue
        bound = getattr(owner, name, None)
        primal = getattr(bound, "_primal", None)
        if isinstance(primal, Kernel):
            out[name] = bound
    return out


def _aot_collect_fields(owner) -> dict:
    import taichi as ti

    out = {}
    for name, val in vars(owner).items():
        if isinstance(val, (ti.ScalarField, ti.MatrixField)):
            out[name] = val
    return out


def export_aot(lb, out_dir: str, cfg: dict | None = None, strict: bool = False) -> dict:
    """Export a solver variant's kernels + fields as an AOT artifact directory.

    Writes the taichi AOT module plus the strict ``manifest.json`` (fingerprint, field and kernel
    inventory); ``cfg`` adds the frozen fingerprint ``validate_aot_config`` checks a yaml against.
    Kernels that cannot be AOT-compiled are recorded in ``manifest["excluded"]``; ``strict`` raises.
    """
    import json
    import os

    import taichi as ti

    os.makedirs(out_dir, exist_ok=True)
    module = ti.aot.Module(arch=ti.cfg.arch)
    fields, kernel_names, excluded = [], [], {}
    field_errors, kernel_errors = [], []
    for owner_name, owner in _aot_owners(lb):
        for fname, field in _aot_collect_fields(owner).items():
            key = f"{owner_name}.{fname}"
            try:
                module.add_field(key, field)
                fields.append(key)
            except Exception as e:  # noqa: BLE001 — 汇总后统一处理
                field_errors.append(f"{key}: {type(e).__name__}: {e}")
        for kname, kern in _aot_collect_kernels(owner).items():
            key = f"{owner_name}.{kname}"
            try:
                module.add_kernel(kern, template_args={"self": owner}, name=key)
                kernel_names.append(key)
            except Exception as e:  # noqa: BLE001
                kernel_errors.append(f"{key}: {type(e).__name__}: {e}")
    if strict and (field_errors or kernel_errors):
        raise RuntimeError(
            "export_aot(strict): failed entries —\n  "
            + "\n  ".join(field_errors + kernel_errors)
        )
    if field_errors or kernel_errors:
        excluded = {"fields": field_errors, "kernels": kernel_errors}
    module.save(out_dir)

    manifest = {
        "aot_manifest_version": 1,
        "taichi": ".".join(str(x) for x in ti.__version__),
        "arch": str(ti.cfg.arch),
        "solver_class": type(lb).__name__,
        "kernels": kernel_names,
        "fields": fields,
        "excluded": excluded,
        "note": (
            "consumption requires a C++ taichi runtime (or a future taichi "
            "with Python-side AOT load); taichi 1.7.4 metadata.json contains "
            "set literals and is not strict JSON; excluded kernels are "
            "diagnostics/unsupported-in-AOT members recorded for consumer "
            "visibility"
        ),
    }
    if cfg is not None:
        manifest["fingerprint"] = aot_fingerprint(cfg)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def load_aot_manifest(manifest_path: str) -> dict:
    """读取 AOT 工件清单（严格 JSON，taichi 自带 metadata.json 不是）。"""
    import json

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("aot_manifest_version") != 1:
        raise AotMismatchError(
            f"unsupported aot manifest version {manifest.get('aot_manifest_version')!r}"
        )
    return manifest


def validate_aot_config(manifest: dict, cfg: dict) -> None:
    """Runtime yaml <-> AOT artifact match check.

    A differing compile-time frozen entry raises ``AotMismatchError`` listing each difference;
    runtime-tunable entries may differ."""
    target = aot_fingerprint(cfg)
    frozen = manifest.get("fingerprint")
    if frozen is None:
        raise AotMismatchError("aot manifest carries no fingerprint (re-export with cfg)")
    diffs = []
    for key, want in frozen.items():
        got = target.get(key)
        if want != got:
            diffs.append(f"  {key}: aot={want!r} vs yaml={got!r}")
    if diffs:
        raise AotMismatchError(
            "AOT artifact and yaml mismatch (compile-time frozen entries):\n"
            + "\n".join(diffs)
        )


def run_case_aot(config: dict, aot_dir: str, *, logger=None) -> dict:
    """Run entry for a yaml that belongs to an AOT artifact (validate + build).

    Taichi 1.7.4 cannot load an AOT module from Python, so this validates first and then builds
    the solver from the yaml normally; the signature stays for when loading becomes available."""
    manifest = load_aot_manifest(os.path.join(aot_dir, "manifest.json"))
    if logger is None:
        logger = logging.getLogger(f"aot:{config.get('basic', {}).get('name', 'case')}")
    validate_aot_config(manifest, config)
    logger.info(
        "AOT artifact validated: %d kernels / %d fields (%s %s)",
        len(manifest.get("kernels", [])), len(manifest.get("fields", [])),
        manifest.get("taichi"), manifest.get("arch"),
    )
    # ``run_case`` lives in LBM.app; lazy import avoids a circular import.
    from .app import run_case

    return run_case(config)
