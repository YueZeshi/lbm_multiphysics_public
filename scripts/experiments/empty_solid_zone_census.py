"""数一遍：哪些在役配置声明了固相区、但那个区在网格里覆盖 **0 格**。

为什么需要它（）：追「benchmark 有点损坏」时，`configs/park_open_2d.yaml`
的 `--verify` 在第 0 步抛 A39 发射率守卫。守卫报的是后果：该腿的固相是
`type: cylinder` + `axis: [0,0,1]` + `center: [.., .., 0.15]`，而 2D 域在 z 方向只有
一格厚（z≈0）⇒ 体素化掩膜整场为零 ⇒ 没有固相、没有热解、没有气固换热、没有辐射面，
而所有有限性检查全绿。`loader` 现在会在 `_load_poro_solid` 里响亮拒绝
（`app.py`，门 = `tests/core/test_empty_solid_zone.py`），本工具回答下一个问题：
**这样的腿还有几条？**

一腿一进程：加载虽然不 JIT，但同进程堆到 ~9 个求解器在本机会在 kernel launch 上
访问违例（AGENTS 既有记载），崩溃会被读成「这条配置坏了」。

用法：
    .venv/Scripts/python.exe scripts/experiments/empty_solid_zone_census.py            # 全跑
    .venv/Scripts/python.exe scripts/experiments/empty_solid_zone_census.py --one <cfg>  # 子进程用
退出码：0 = 没有空区配置；1 = 至少一条（可直接当门）。
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD_TEXT = "covers 0 cells"


def tracked_configs() -> list[Path]:
    proc = subprocess.run(["git", "ls-files", "-z", "--", "configs"],
                          cwd=str(ROOT), capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise SystemExit(f"git ls-files failed: {proc.stderr[:200]!r}")
    out = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "replace")
        if rel.endswith((".yaml", ".yml")):
            p = ROOT / rel
            if p.is_file():
                out.append(p)
    return sorted(out)


def declares_solid(path: Path) -> bool:
    from ruamel.yaml import YAML
    try:
        cfg = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001
        return False
    if not isinstance(cfg, dict):
        return False
    ic = cfg.get("initialCondition")
    return isinstance(ic, dict) and isinstance(ic.get("solid"), dict)


def probe_one(rel: str) -> int:
    """Child process: load one config through both phases; print a verdict line."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")
    sys.path.insert(0, str(ROOT / "src"))
    import taichi as ti

    from LBM.run.runner import SimulationRunner

    ti.init(arch=ti.cpu)
    from ruamel.yaml import YAML
    cfg = YAML(typ="safe").load((ROOT / rel).read_text(encoding="utf-8"))
    if isinstance(cfg, dict) and isinstance(cfg.get("basic"), dict):
        # 一腿一进程的判据必须是可比的：架构跟着 yaml 走会让同一份配置在不同机器上
        # 走不同代码路径（本机 `arch: gpu` 还会静默落到 Vulkan，AGENTS 已记过）。
        cfg["basic"]["arch"] = "cpu"
    log = logging.getLogger("zone-census")
    log.addHandler(logging.NullHandler())
    log.setLevel(logging.CRITICAL)
    try:
        runner = SimulationRunner(cfg, log)
        runner._load_all()
        runner._load_initial()
    except Exception as exc:                         # noqa: BLE001
        text = " ".join(str(exc).split())
        if GUARD_TEXT in text:
            print(f"EMPTY-ZONE {rel}")
            return 2
        print(f"LOAD-ERROR {rel}: {type(exc).__name__}: {text[:160]}")
        return 3
    print(f"OK {rel}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None, help="child mode: one config path")
    args = ap.parse_args()
    if args.one:
        return probe_one(args.one)

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    empty: list[str] = []
    errors: list[tuple[str, str]] = []
    ok = 0
    targets = [p for p in tracked_configs() if declares_solid(p)]
    print(f"configs declaring initialCondition.solid: {len(targets)}")
    for i, path in enumerate(targets, 1):
        rel = path.relative_to(ROOT).as_posix()
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               "--one", rel], cwd=str(ROOT), env=env,
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=900)
        line = (proc.stdout or "").strip().splitlines()
        line = line[-1] if line else f"(no output, rc={proc.returncode})"
        if line.startswith("EMPTY-ZONE"):
            empty.append(rel)
        elif line.startswith("LOAD-ERROR"):
            errors.append((rel, line.split(":", 2)[2].strip() if ":" in line else line))
        elif line.startswith("OK"):
            ok += 1
        else:
            errors.append((rel, line))
        if i % 20 == 0 or i == len(targets):
            print(f"  {i}/{len(targets)} ok={ok} empty={len(empty)} err={len(errors)}")
    print(f"\nRESULT loaded-clean={ok}  empty-solid-zone={len(empty)}  "
          f"other-load-errors={len(errors)}")
    for rel in empty:
        print(f"  EMPTY-ZONE {rel}")
    for rel, msg in errors[:12]:
        print(f"  LOAD-ERROR {rel}: {msg[:150]}")
    return 1 if empty else 0


if __name__ == "__main__":
    sys.exit(main())
