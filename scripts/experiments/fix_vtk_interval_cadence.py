"""把「vtk interval 比整趟 run 还长」的研究腿改成真的能落盘的节奏。

病灶（AGENTS §25.7 记过一次，实测今天仍在）：`outputControl.vtk.interval` 的口径是
**物理秒**（`exportInterval = int(interval/lb.dt)`，循环只在 `tLattice % exportInterval == 0`
落盘），而这个家族从 dt=1 时代继承了 10000/20000/100000/150000 —— 在 DT=1e-3 的腿上那是
1 万～15 万**秒**，远超 endTime ⇒ 除 step-0 外永不落场。当初的代价是「跑完对标才发现没法
事后复核」（结论无法复核 = 报告只能靠当时那句话）。

本轮实测数（跟踪集 218 份、ax 189 份，按 YAML 解析值判）：

    interval > run length 的 ax 配置 = 94
      其中刻意关掉（interval >= 1e6，本仓「不要场」的写法）= 14   —— 本工具**不碰**
      其余 79 = 1e4/2e4/1e5/1.5e5/4e4/1e3/3e5 这类 dt=1 时代继承值     —— 本工具要修的就是这批

顺带纠正一条被当成阻塞前提的记载：P7（全家族重跑）**并不被这条阻塞** —— 对标判据
（te / char / T_eff）读的是 `*_S_global_integral.csv` 采样序列
（`scripts/experiments/ax_h300_of_compare.py` / `ax_thermochem_leg_anchors.py`），
不是 VTK 场。修 interval 买的是「跑完之后还能事后复核」，不是「能不能重跑」。

口径：新 interval = endTime / --frames（默认 10 帧，含 t=0 即 11 个场），并夹到 >= DT
（否则 `int(interval/dt)` 归零 = 每步都落，文件爆）。幂等；`--check` 门模式；
改完**重新判定一次**（仍越界的必须为 0，且解析树除该键外逐项相同，否则拒写并回滚）。

用法：
    .venv/Scripts/python.exe scripts/experiments/fix_vtk_interval_cadence.py --dry-run
    .venv/Scripts/python.exe scripts/experiments/fix_vtk_interval_cadence.py --frames 10
    .venv/Scripts/python.exe scripts/experiments/fix_vtk_interval_cadence.py --check
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
# 本仓「这腿不要场」的写法：interval 给一个远大于任何 run 的巨值。动它就违背作者意图。
# 同一阈值在 src/LBM/util/constant.py::VTK_INTERVAL_SUPPRESSION 与 app.vtk_cadence_advice 里。
DELIBERATE_SUPPRESSION = 1e6
_yaml = YAML(typ="safe")
_INTERVAL_RE = re.compile(r"^(\s*)interval(\s*):(\s*)([0-9.eE+-]+)(.*)$")


def tracked_configs() -> list[Path]:
    """所有入库配置（任意格式）——2D/3D/ax 都有同一个 dt=1 时代的继承病灶。"""
    proc = subprocess.run(["git", "ls-files", "-z", "--", "configs"],
                          cwd=str(ROOT), capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise SystemExit(
            f"git ls-files gave nothing ({proc.stderr.decode('utf-8','replace')[:160]});"
            " refusing to treat a working-tree glob as the shipped corpus")
    out = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "replace")
        if not rel.endswith((".yaml", ".yml")):
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        try:
            cfg = _yaml.load(path.read_text(encoding="utf-8"))
        except Exception:                                # noqa: BLE001
            continue
        run, interval = run_length_and_interval(cfg) if isinstance(cfg, dict) else (None, None)
        if run is None or interval is None:
            continue
        out.append(path)
    if not out:
        raise SystemExit("no tracked configs with timeControl+vtk.interval read:"
                         " a census of nothing is not a check")
    return out


def run_length_and_interval(cfg: dict) -> tuple[float | None, float | None]:
    tc = cfg.get("timeControl") or {}
    dt = tc.get("DT")
    if dt is None:
        return None, None
    dt = float(dt)
    if tc.get("endTime") is not None:
        run = float(tc["endTime"])
    elif tc.get("steps") is not None:
        run = float(tc["steps"]) * dt
    else:
        return None, None
    oc = (cfg.get("outputControl") or {}).get("vtk") or {}
    return run, (float(oc["interval"]) if oc.get("interval") is not None else None)


def offenders(frames: int) -> list[tuple[Path, float, float, float]]:
    """[(path, run_seconds, old_interval, new_interval)] —— 只列意外越界的那些。"""
    out = []
    for path in tracked_configs():
        cfg = _yaml.load(path.read_text(encoding="utf-8"))
        run, interval = run_length_and_interval(cfg)
        if run is None or interval is None:
            continue
        if interval <= run or interval >= DELIBERATE_SUPPRESSION:
            continue
        dt = float(cfg["timeControl"]["DT"])
        new = max(run / frames, dt)
        if abs(new - interval) / max(interval, 1e-30) < 1e-12:
            continue                       # already at the target cadence
        out.append((path, run, interval, new))
    return out


def _rewrite(path: Path, new_interval: float, *, dry: bool) -> bool:
    """只改 outputControl.vtk 块里那枚 interval —— 文本外科，不动别的键/注释/对齐。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    in_vtk = False
    vtk_indent = None
    hits = []
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        indent = len(ln) - len(ln.lstrip())
        if re.match(r"^outputControl\s*:", ln):
            in_vtk = True
            vtk_indent = indent
            continue
        if in_vtk and stripped and indent <= (vtk_indent if vtk_indent is not None else 0):
            in_vtk = False
        if in_vtk and re.match(r"^\s*vtk\s*:", ln):
            vtk_indent = indent
            hits.append(("vtk", i))
            continue
        m = _INTERVAL_RE.match(ln)
        if m and hits and hits[-1][0] == "vtk":
            hits.append(("interval", i))
    idxs = [i for kind, i in hits if kind == "interval"]
    if len(idxs) != 1:
        print(f"  skip {path.name}: vtk interval line not unique ({len(idxs)})")
        return False
    i = idxs[0]
    m = _INTERVAL_RE.match(lines[i])
    value = f"{new_interval:.6g}"
    lines[i] = f"{m.group(1)}interval{m.group(2)}:{m.group(3)}{value}{m.group(5)}"
    text = "\n".join(lines) + "\n"
    if not dry:
        before = _yaml.load(path.read_text(encoding="utf-8"))
        after = _yaml.load(text)
        got = float(((after.get("outputControl") or {}).get("vtk") or {})["interval"])
        if abs(got - float(value)) > 1e-12 * max(abs(got), 1.0):
            raise SystemExit(f"{path}: interval did not parse to {value}; refusing")

        def _neutralise(cfg):
            """把被改的那一枚叶子换成哨兵，其余结构逐项比 —— 别把 outputControl 整段跳过。"""
            clone = dict(cfg)
            oc = dict(clone.get("outputControl") or {})
            vtk = dict(oc.get("vtk") or {})
            vtk["interval"] = "SENTINEL"
            oc["vtk"] = vtk
            clone["outputControl"] = oc
            return clone

        if _neutralise(after) != _neutralise(before):
            raise SystemExit(f"{path}: something beyond vtk.interval changed; refusing")
        path.write_text(text, encoding="utf-8")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="exit 1 while an accidental over-long interval remains")
    args = ap.parse_args()

    found = offenders(args.frames)
    if args.check:
        if found:
            print(f"STALE-VTK: {len(found)} config(s) still write no field after step-0")
            for path, run, old, _new in found[:10]:
                print(f"  {path.relative_to(ROOT).as_posix()}: "
                      f"interval={old:g}s > run={run:g}s")
            return 1
        print(f"OK: no accidental over-long vtk interval among tracked configs "
              f"(suppression >= {DELIBERATE_SUPPRESSION:g}s is respected)")
        return 0

    done = [p for p, _run, _old, new in found if _rewrite(p, new, dry=args.dry_run)]
    print(f"{'would set' if args.dry_run else 'set'} vtk interval on {len(done)} "
          f"config(s) to endTime/{args.frames}")
    for path, run, old, new in found[:10]:
        print(f"  {path.relative_to(ROOT).as_posix()}: {old:g}s -> {new:.6g}s (run {run:g}s)")
    if not args.dry_run:
        still = offenders(args.frames)
        if still:
            print(f"AFTER-RERUN: {len(still)} still off -- did not converge")
            return 1
        print("AFTER-RERUN: 0 accidental over-long intervals left (re-judged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
