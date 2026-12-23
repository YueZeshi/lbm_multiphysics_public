"""把「写了非零流驱动键却没声明 ``basic.units``」的在役配置钉成显式口径。

为什么会有这批文件（ 实测）：SI-first 迁移工具
``scripts/migrate_yaml_units_si.py`` 的默认口径是 ``--glob configs/*.yaml`` ——
**非递归**，于是 ``configs/studies/**`` whole 一层从未被看过。本仓把同一枚
非递归 glob 的坑已经记过两次（公式普查漏文件、ax 键普查漏 studies），这次是第三处，
代价是 12 份跟踪配置处在「值写了、口径没说」的静默态：loader 按缺省 ``lattice``
把它们当 LU 读 —— 对这批归档腿**行为是对的**（它们本来就是 LU 时代写的），
但「对」是巧合而不是声明，而任何按 SI 重写的下游都会静默把它们当成 m/s。

判据（与 ``tests/core/test_yaml_units_si.py::unit_contract_violation`` 同一个三态契约）：
违规只有一种 = **非零流驱动键 + 没有 basic.units**。两种已声明（si / 显式 lattice）都合法。

为什么钉 ``lattice`` 而不是顺手迁成 SI：这批腿带已发表的归档读数，迁成 SI 要逐条验
``si = lu*dx/dt`` 的 f32 往返恒等（迁移工具的把戏），那是独立一批；本工具只做
**行为零变化**的一步 —— 显式声明它今天实际跑的口径，把静默态清空。

规矩照旧：文本外科（不用 ruamel 重放 —— 它会删挂在别处的注释并重排列对齐）、
幂等、`--check` 门模式、改完**重新判定一次**的收敛检查（解析树除新增键外逐项相同，
否则拒写并回滚）。

用法：
    .venv/Scripts/python.exe scripts/experiments/pin_nested_units_lattice.py          # 写
    .venv/Scripts/python.exe scripts/experiments/pin_nested_units_lattice.py --check  # 判
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
COMMENT = (
    "# units: pinned 2026-10-06 to what this leg actually runs (LU). It was written "
    "before\n# the SI-first migration and migrate_yaml_units_si.py's default "
    "--glob configs/*.yaml is\n# non-recursive, so configs/studies/** was never "
    "visited. Behaviour with this key absent is\n# identical (the loader defaults to "
    "lattice); the key exists so the choice is declared.\n")

_yaml = YAML(typ="safe")
DRIVER_LEAVES = ("velocity",)


def flow_driver_keys(cfg) -> list[str]:
    """Same three-state predicate as the gate: non-zero BC/IC velocity or bodyForce."""
    out: list[str] = []
    bc = cfg.get("boundaryCondition") or {}
    for face, fc in (bc or {}).items():
        fl = (fc or {}).get("flow") or {} if isinstance(fc, dict) else {}
        v = fl.get("velocity")
        if v and any(float(c) != 0 for c in v):
            out.append(f"{face}.velocity")
    ic_flow = ((cfg.get("initialCondition") or {}).get("flow") or {})
    iv = ic_flow.get("velocity") if isinstance(ic_flow, dict) else None
    if iv and any(float(c) != 0 for c in iv):
        out.append("initialCondition.flow.velocity")
    bf = (cfg.get("flowProperties") or {}).get("bodyForce") or {}
    if isinstance(bf, dict) and any(
            float(bf.get(k, 0) or 0) != 0 for k in ("x", "y", "z")):
        out.append("bodyForce")
    return out


def shipped_configs() -> list[Path]:
    proc = subprocess.run(["git", "ls-files", "-z", "--", "configs"],
                          cwd=str(ROOT), capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise SystemExit(
            f"git ls-files failed in {ROOT}: {proc.stderr.decode('utf-8','replace')[:200]}"
            "\nrefusing to fall back to a working-tree glob -- that is the bug class "
            "this tool exists to fix")
    paths = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "replace")
        if rel.endswith((".yaml", ".yml")):
            p = ROOT / rel
            if p.is_file():
                paths.append(p)
    return sorted(paths)


def offenders() -> list[tuple[Path, list[str]]]:
    out = []
    for path in shipped_configs():
        try:
            cfg = _yaml.load(path.read_text(encoding="utf-8"))
        except Exception:                                    # noqa: BLE001
            continue
        if not isinstance(cfg, dict):
            continue
        basic = cfg.get("basic")
        declared = basic.get("units") if isinstance(basic, dict) else None
        drivers = flow_driver_keys(cfg)
        if drivers and declared is None:
            out.append((path, drivers))
    return out


def _basic_block_bounds(lines: list[str]) -> tuple[int, int]:
    """(start, end) of the ``basic:`` block: header line index, first line after it."""
    try:
        start = next(i for i, ln in enumerate(lines)
                     if ln.rstrip() in ("basic:", "basic :"))
    except StopIteration:
        raise SystemExit("no basic: block found")
    end = len(lines)
    for j in range(start + 1, len(lines)):
        ln = lines[j]
        if ln.strip() and not ln.startswith((" ", "\t", "#")):
            end = j
            break
    return start, end


def _column_width(lines: list[str], start: int, end: int) -> int | None:
    """列对齐风格返回对齐列，普通风格返回 None。"""
    widths = []
    for ln in lines[start + 1:end]:
        body = ln.strip()
        if not body or body.startswith("#") or ":" not in body:
            continue
        key = body.split(":", 1)[0]
        col = ln.index(":", 1) if ":" in ln else None
        if col is not None and ln[:col].rstrip() != key.rstrip():
            widths.append(col)
    return min(widths) if widths else None


def pin(path: Path, *, dry: bool = False) -> bool:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    start, end = _basic_block_bounds(lines)
    if any(ln.strip().startswith(("units:", "units :")) for ln in lines[start + 1:end]):
        return False                                   # already declared: idempotent
    width = _column_width(lines, start, end)
    indent = "  "
    if width is None:
        key_line = f"{indent}units: lattice"
    else:
        key_line = f"{indent}{'units'.ljust(width - len(indent))}: lattice"
    comment = [f"{indent}{ln}" for ln in COMMENT.rstrip("\n").splitlines()]
    insert_at = end
    # 插在块尾（最后一个键之后）而不是块头，免得把 name/author 那几行挤下去
    while insert_at - 1 > start and not lines[insert_at - 1].strip():
        insert_at -= 1
    new_lines = lines[:insert_at] + comment + [key_line] + lines[insert_at:]
    new_text = "\n".join(new_lines) + ("\n" if text.endswith("\n") else "")
    if not dry:
        before = _yaml.load(text)
        after = _yaml.load(new_text)
        # 收敛检查：解析树必须「只多了 basic.units 这一个键」，其余逐项相同。
        b, a = dict(before or {}), dict(after or {})
        bb, ab = dict(b.get("basic") or {}), dict(a.get("basic") or {})
        if ab.pop("units", None) != "lattice":
            raise SystemExit(f"{path}: basic.units is not exactly 'lattice' after "
                             "the edit; refusing to write")
        if ab != bb:
            raise SystemExit(
                f"{path}: basic block changed beyond the added units key "
                f"({sorted(set(bb) ^ set(ab))}); refusing to write")
        b.pop("basic")
        a.pop("basic")
        if a != b:
            raise SystemExit(f"{path}: non-basic sections changed; refusing to write")
        path.write_text(new_text, encoding="utf-8")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="report only; exit 1 when a silent config remains")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    found = offenders()
    if args.check:
        if found:
            print(f"DECLARED-BUT-SILENT: {len(found)} tracked config(s) drive flow "
                  "without basic.units")
            for path, drivers in found:
                print(f"  {path.relative_to(ROOT).as_posix()}: {drivers}")
            return 1
        print(f"OK: every tracked config with non-zero flow drivers declares "
              f"basic.units ({len(shipped_configs())} configs scanned)")
        return 0

    changed = [path for path, _ in found if pin(path, dry=args.dry_run)]
    verb = "would pin" if args.dry_run else "pinned"
    print(f"{verb} {len(changed)} config(s) to units: lattice")
    for path in changed:
        print(f"  {path.relative_to(ROOT).as_posix()}")
    if not args.dry_run and changed:
        still = offenders()
        if still:
            print(f"AFTER-RERUN: {len(still)} still silent -- rerun did not converge")
            return 1
        print("AFTER-RERUN: 0 silent configs left (re-judged, not assumed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
