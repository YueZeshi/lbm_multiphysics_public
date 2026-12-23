"""全仓 ax 算例的 Re_adv 复核：哪些既有算例落在多孔对流窗外？

背景（ + AGENTS）：
strict `_geq` 把平衡态二阶项整组除 eps ⇒ Pi^eq 携带 rho*u*u/eps，孔隙区对流强度
被放大 1/eps；ε 界面两侧阻抗跳变超过显式对流的稳定限即失稳（实测 Re_adv=8 炸 /
≤3.2 干净）。控制量 **Re_adv = U·L/(eps·nu_lu)**，U 只取**声明**尺度（面 bc_v 的
LU 值，或体力被 Darcy/粘性两种平衡里更紧的那个界），L = 多孔区等面积圆盘半径。
首步告示 `_warn_porous_advective_window` 已实现；本表回答「现有算例有没有越界的」。

预筛用纯 Python 读 yaml（多孔 + 有声明尺度才可能报），候选各起一个子进程建求解器
并**直接调告示函数**（纯 host numpy，不步进、不触发大内核 JIT）。

用法：
    .venv/Scripts/python.exe scripts/experiments/ax_re_adv_survey.py            # 全扫
    .venv/Scripts/python.exe scripts/experiments/ax_re_adv_survey.py park      # 只扫名字含 park 的
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import yaml

ROOT = Path(__file__).resolve().parents[2]
MARK = "AX porous advection window"


def candidates(pattern: str | None) -> list[Path]:
    """ax + 多孔 + 至少一个声明速度尺度（入口 bc_v 或体力）的算例。"""
    out = []
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        if pattern and pattern not in path.name:
            continue
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        basic = cfg.get("basic") or {}
        if not (isinstance(basic, dict) and basic.get("axisym")):
            continue
        ic = ((cfg.get("initialCondition") or {}).get("solid") or {})
        porous = any(isinstance(v, dict) and "porosity" in v for v in ic.values()) \
            if isinstance(ic, dict) else False
        if not porous:
            continue
        bc = cfg.get("boundaryCondition") or {}
        has_v = any(isinstance(((bc.get(f) or {}).get("flow") or {}).get("velocity"),
                               (list, tuple))
                    and any(abs(float(c)) > 0 for c in
                            ((bc.get(f) or {}).get("flow") or {})["velocity"]
                            if isinstance(c, (int, float)))
                    for f in bc)
        bf = ((cfg.get("flowProperties") or {}).get("bodyForce") or {})
        has_f = any(abs(float(v)) > 0 for v in bf.values()
                    if isinstance(v, (int, float)))
        if has_v or has_f:
            out.append(path)
    return out


def probe(path: Path) -> dict:
    """子进程里建算例并直接调告示；返回 {re_adv 文本 / silent / error}。"""
    r = subprocess.run([sys.executable, str(Path(__file__)), "--_one",
                        str(path.relative_to(ROOT))],
                       capture_output=True, text=True, cwd=str(ROOT),
                       encoding="utf-8", errors="replace")
    for line in (r.stdout or "").splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    return {"note": (r.stderr or "")[-200:]}


def probe_one(rel: str) -> dict:
    import numpy as np
    import taichi as ti

    logging.basicConfig(level=logging.CRITICAL)
    sys.path.insert(0, str(ROOT / "src"))
    from ruamel.yaml import YAML

    from LBM.config._config_loader import normalise_numeric_strings
    from LBM.run.runner import SimulationRunner

    ti.init(arch=ti.cpu, offline_cache=False)
    cfg = YAML().load(open(ROOT / rel, encoding="utf-8"))
    cfg["basic"]["arch"] = "cpu"          # 核显档位 arch:gpu -> Vulkan u64 RUN-FAIL
    cfg["outputControl"]["vtk"]["interval"] = 1e30
    cfg["outputControl"]["log"]["interval"] = 1e30
    cfg, _ = normalise_numeric_strings(cfg)
    log = logging.getLogger("survey")
    recs: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda rec: recs.append(rec.getMessage())
    log.addHandler(handler)
    log.setLevel(logging.WARNING)

    runner = SimulationRunner(cfg, log)
    runner._load_all()
    runner._load_initial(None)
    lb = runner.lb
    # 告示写在**模块 logger** 上（`logging.getLogger(__name__)`），不是 runner 的
    # logger —— 挂错对象会让「在窗内」永远为真（第一版就是这么假阳的）。
    # 下面的 KNOWN-FIRED 自检腿就是为了钉住这一点。
    io_log = logging.getLogger("LBM.LBM_ax._io")
    io_log.addHandler(handler)
    io_log.setLevel(logging.WARNING)
    lb.solid.to_numpy()                   # 只喂告示需要的场，不步进
    lb._warn_porous_advective_window()
    hits = [m for m in recs if MARK in m]
    if not hits:
        eps = np.asarray(lb.solid.to_numpy())
        soft = (eps > 0.0) & (eps < 1.0)
        return {"note": "silent",
                "eps_min": (round(float(1.0 - eps[soft].max()), 4)
                            if soft.any() else None),
                "scale": str(lb._porous_velocity_scale(1.0))}
    num = hits[0].split("Re_adv = U*L/(eps*nu_lu) = ")[1].split(" ")[0]
    return {"note": "FIRED", "re_adv": float(num), "text": hits[0][:210]}


def main():
    # 仪器自检：这条是已知的越界腿（位级 A/B 里实测 Re_adv=5.81 FIRED）。
    # 它不 FIRED 就说明本脚本的抓取通道坏了，全部读数作废——不许往下读。
    ctrl = probe(ROOT / "configs" / "_vv_darcy_scan_base.yaml")
    if ctrl.get("note") != "FIRED":
        print(f"仪器自检失败：已知越界腿判成 {ctrl} ⇒ 本表的『在窗内』不可信，"
              f"先修脚本再读结果")
        return 2
    print(f"仪器自检通过：控制腿 _vv_darcy_scan_base 报 FIRED "
          f"(Re_adv={ctrl.get('re_adv')})\n")

    patt = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "--_one" else None
    cands = candidates(patt)
    print(f"候选算例（ax + 多孔 + 声明速度尺度）= {len(cands)} 个\n")
    print(f"{'config':52} {'判定':>8} {'Re_adv':>8}  备注")
    fired = 0
    for path in cands:
        rel = path.relative_to(ROOT).as_posix()
        r = ctrl if rel.endswith("_vv_darcy_scan_base.yaml") else probe(path)
        note = r.get("note", "?")
        if note == "FIRED":
            fired += 1
            print(f"{rel:52} {'越界':>8} {r['re_adv']:8.2f}  见告示")
        elif note == "silent":
            print(f"{rel:52} {'在窗内':>8} {'-':>8}  "
                  f"eps_min={r.get('eps_min')} scale={r.get('scale')}")
        else:
            print(f"{rel:52} {'未知':>8} {'-':>8}  {str(note)[:120]}")
    print(f"\n=> 越界 {fired} / {len(cands)}；"
          f"『在窗内』含两种：eps 足够大、或根本没有可判定速度尺度（后者是沉默不是安全）")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--_one":
        print("PROBE " + json.dumps(probe_one(sys.argv[2])))
    else:
        sys.exit(main())
