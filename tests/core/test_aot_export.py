"""test_aot_export.py — AOT 工件导出 + yaml↔AOT 匹配校验(app.export_aot 三件套)。

钉:
  1. ax 变体导出:taichi AOT 目录 + manifest.json(严格 JSON)非空,
     fingerprint 存在且与自身 cfg 一致(validate 通过);
  2. 编译期冻结项不匹配 → AotMismatchError(BC 类型/分区数/物种逐条列出);
  3. 运行期可调项(BC 数值/endTime)不匹配 → 校验通过(允许运行平台改)。
"""

import copy
import json
import os

import pytest


@pytest.fixture(scope="module")
def ax_export(tmp_path_factory):
    """ax 小算例 → run_case 2 步 → export_aot。"""
    from ruamel.yaml import YAML

    from LBM.app import export_aot, run_case

    yaml = YAML(typ="rt")
    cfg = yaml.load(open("configs/thin_layer_tube_ax_udf_base.yaml", encoding="utf-8"))
    cfg["timeControl"]["endTime"] = 0.002
    cfg["basic"]["name"] = "aot_export_probe"
    out = cfg.setdefault("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 10**9
    if "snapshot" in out:
        out["snapshot"]["interval"] = 10**9
    cfg.pop("sampling", None)
    lb = run_case(cfg, steps=2)
    out_dir = str(tmp_path_factory.mktemp("aot") / "artifact")
    manifest = export_aot(lb, out_dir, cfg=cfg)
    return cfg, out_dir, manifest


@pytest.mark.slow
def test_export_artifact_and_manifest(ax_export):
    cfg, out_dir, manifest = ax_export
    assert os.path.isfile(os.path.join(out_dir, "metadata.json"))
    assert os.path.isfile(os.path.join(out_dir, "manifest.json"))
    # 严格 JSON(manifest 是我方写的;taichi 自带 metadata.json 是集合字面量)
    with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["aot_manifest_version"] == 1
    assert len(loaded["kernels"]) > 0 and len(loaded["fields"]) > 0
    assert "fingerprint" in loaded
    # 不静默:无法 AOT 的 kernel(0-D 场诊断等)必须显式记录在 excluded
    assert "excluded" in loaded and loaded["excluded"], \
        "expected AOT-unsupported kernels (e.g. cal_min_T) to be recorded"
    # 核心步进 kernel 必须在册
    assert "lb.flow.ab_step_fluid" in loaded["kernels"]
    # 自洽:同 cfg 校验通过
    from LBM.app import validate_aot_config

    validate_aot_config(loaded, cfg)


@pytest.mark.slow
def test_validator_rejects_frozen_mismatch(ax_export):
    cfg, out_dir, _ = ax_export
    from LBM.app import AotMismatchError, load_aot_manifest, validate_aot_config

    manifest = load_aot_manifest(os.path.join(out_dir, "manifest.json"))
    bad = copy.deepcopy(cfg)
    # 编译期冻结项①:BC 类型 fixedValue → zeroGradient
    bad["boundaryCondition"]["right"]["thermalSolid"] = {"type": "zeroGradient"}
    with pytest.raises(AotMismatchError, match="bc_types"):
        validate_aot_config(manifest, bad)
    # 编译期冻结项②:物种列表变化
    bad2 = copy.deepcopy(cfg)
    bad2["chemicalProperties"]["species"]["Extra"] = {
        "molemass": 28, "state": "fluid",
    }
    with pytest.raises(AotMismatchError, match="species"):
        validate_aot_config(manifest, bad2)


@pytest.mark.slow
def test_validator_allows_runtime_tuning(ax_export):
    cfg, out_dir, _ = ax_export
    from LBM.app import load_aot_manifest, validate_aot_config

    manifest = load_aot_manifest(os.path.join(out_dir, "manifest.json"))
    tuned = copy.deepcopy(cfg)
    tuned["timeControl"]["endTime"] = 12345.0  # 运行期:步数
    if "value" in tuned["boundaryCondition"]["right"].get("thermalSolid", {}):
        tuned["boundaryCondition"]["right"]["thermalSolid"]["value"] = 950.0  # 运行期:BC 数值
    validate_aot_config(manifest, tuned)  # 不 raise 即通过
