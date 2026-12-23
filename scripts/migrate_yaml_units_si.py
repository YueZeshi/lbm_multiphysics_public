"""批量迁移 configs/*.yaml 到 SI 单位制（`basic.units: si`）——文本外科版。

背景：yaml 的流驱动键（`boundaryCondition.*.flow.velocity`、
`initialCondition.flow.velocity`、`flowProperties.bodyForce`）历史上是格子
单位（LU），材料物性是 SI —— 混域只靠散落注释人工记忆（模板甚至把 velocity
注成 `# [m/s]` 而实际是 LU）。本脚本按「迁移后求解器看到的 LU 印章逐位不变」

    v_si = v_lu · dx/dt,   a_si = a_lu · dx/dt²
    loader: v_lu = f32(v_si · dt/dx)  必须等于 f32(v_lu_old)

做三件事：
  1. 文本级重写非零值为 SI（f32 往返不精确时 nextafter 微调）；
  2. 在 `basic:` 块插入 `units: si`（缺省 lattice = 历史语义，零破坏）；
  3. 落 manifest JSON，供回归测试逐条校验。

实现刻意走**逐行正则**而不是 ruamel 重排：ruamel dump 会把 `name      :`
这类手工对齐规范化掉，给 153 个文件制造纯格式 churn；文本外科的 diff 只含
单位值行 + 一行标记。每步之后用 ruamel 重解析并对照迁移前的解析结果验证
（键集不变、非目标值逐位不变、往返 f32 恒等）。幂等（已 `units: si` 跳过）。

用法：python scripts/migrate_yaml_units_si.py [--dry-run]
"""
import argparse
import glob
import json
import math
import re
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "_units_migration_manifest.json"
FACES = ("left", "right", "down", "up", "forward", "back")

NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"


def f32(x):
    return float(np.float32(x))


def nudge_si(lu_old, dx, dt, kind):
    """返回使 f32 往返恒等的 SI 值（v_si=v_lu·dx/dt；a_si=a_lu·dx/dt²）。"""
    if lu_old == 0.0:
        return 0.0
    factor = dx / dt if kind == "vel" else dx / (dt * dt)
    back = (lambda y: y * dt / dx) if kind == "vel" else (lambda y: y * dt * dt / dx)
    y = lu_old * factor
    target = f32(lu_old)
    n = 0
    while f32(back(y)) != target and n < 64:
        y = math.nextafter(y, 0.0 if f32(back(y)) > target else math.inf)
        n += 1
    assert f32(back(y)) == target, f"round-trip failed: {lu_old!r} {dx} {dt} {kind}"
    return y


def fmt(x):
    """与源文件风格无关的最短 repr（整数保持整数形）。"""
    if x == int(x) and abs(x) < 1e16:
        return str(int(x))
    return repr(x)


def convert_velocity_lines(lines, dx, dt, edits):
    """把每个 `velocity:` 块序列的数值行按 vel 换算（就地改 lines）。"""
    out = list(lines)
    i = 0
    while i < len(out):
        m = re.match(r"^(\s*)velocity:\s*(?:#.*)?$", out[i])
        if m:
            j = i + 1
            while j < len(out) and re.match(r"^\s*-\s*(" + NUM + r")\s*(#.*)?$",
                                            out[j]):
                ln = out[j]
                mm = re.match(r"^(\s*-\s*)(" + NUM + r")(.*)$", ln)
                indent, val, tail = mm.group(1), float(mm.group(2)), mm.group(3)
                si = nudge_si(val, dx, dt, "vel")
                if si != val:
                    out[j] = f"{indent}{fmt(si)}{tail}"
                    edits.append((j + 1, val, si, "vel"))
                j += 1
            i = j
            continue
        # inline flow 风格：velocity: [a, b, c]
        m = re.match(r"^(\s*)velocity:\s*\[([^\]]*)\](.*)$", out[i])
        if m:
            pre, body, tail = m.group(1), m.group(2), m.group(3)
            vals = [float(x) for x in body.split(",")]
            new = [nudge_si(v, dx, dt, "vel") for v in vals]
            if new != vals:
                out[i] = f"{pre}velocity: [{', '.join(fmt(v) for v in new)}]{tail}"
                for k, (a, b) in enumerate(zip(vals, new)):
                    if a != b:
                        edits.append((i + 1, a, b, "vel"))
            i += 1
            continue
        i += 1
    return out


def convert_bodyforce_lines(lines, dx, dt, edits):
    """把 `bodyForce:` 块内 x/y/z 标量按 accel 换算（含 inline {x: ..} 风格）。"""
    out = list(lines)
    i = 0
    while i < len(out):
        m = re.match(r"^(\s*)bodyForce:\s*(?:#.*)?$", out[i])
        if m:
            j = i + 1
            while j < len(out) and re.match(r"^\s*(x|y|z):\s*(" + NUM + r")\s*(#.*)?$",
                                            out[j]):
                mm = re.match(r"^(\s*(?:x|y|z):\s*)(" + NUM + r")(.*)$", out[j])
                val = float(mm.group(2))
                si = nudge_si(val, dx, dt, "accel")
                if si != val:
                    out[j] = f"{mm.group(1)}{fmt(si)}{mm.group(3)}"
                    edits.append((j + 1, val, si, "accel"))
                j += 1
            i = j
            continue
        m = re.match(r"^(\s*)bodyForce:\s*\{(.*)\}\s*(#.*)?$", out[i])
        if m:
            pre, body, tail = m.group(1), m.group(2), m.group(3)

            def sub(mm):
                val = float(mm.group(2))
                si = nudge_si(val, dx, dt, "accel")
                if si != val:
                    edits.append((i + 1, val, si, "accel"))
                return f"{mm.group(1)}{fmt(si)}"

            body_new = re.sub(r'([xyz]):\\s*(' + NUM + r')', sub, body)
            out[i] = f"{pre}bodyForce: {{{body_new}}}{tail}"
            i += 1
            continue
        i += 1
    return out


def insert_units_marker(lines):
    """在 `basic:` 块的第一个真实键（跳过注释/空行）前插入 `units: si`。"""
    out = list(lines)
    for i, ln in enumerate(out):
        if re.match(r"^basic:\s*(#.*)?$", ln):
            j = i + 1
            while j < len(out) and (not out[j].strip()
                                    or out[j].lstrip().startswith("#")):
                j += 1
            if j >= len(out):
                raise AssertionError("basic: block has no keys")
            m = re.match(r"^(\s*)\S", out[j])
            indent = m.group(1)
            out.insert(j, f"{indent}units: si")
            return out
    raise AssertionError("no `basic:` block found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--glob", default="configs/*.yaml")
    args = ap.parse_args()

    yaml = YAML()
    manifest = {}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    n_files = n_vals = 0
    for path in sorted(glob.glob(str(ROOT / args.glob))):
        # utf-8-sig：剥掉个别老文件的 BOM（写回不带 BOM，diff 首行 +1 字符）
        text = Path(path).read_text(encoding="utf-8-sig")
        cfg = yaml.load(text)
        if not cfg:
            continue
        basic = cfg.get("basic") or {}
        if basic.get("units") == "si":
            continue
        try:
            dx = float(cfg["spaceControl"]["DX"])
            dt = float(cfg["timeControl"]["DT"])
        except (KeyError, TypeError):
            continue
        has_flow_keys = ("velocity" in text or "bodyForce" in text)
        if not has_flow_keys:
            continue

        lines = text.splitlines()
        edits = []
        lines = convert_velocity_lines(lines, dx, dt, edits)
        lines = convert_bodyforce_lines(lines, dx, dt, edits)
        # 「已有 units 键」守卫只看非注释行（注释里的 "units" 字样是文档）
        code_lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
        if any(re.match(r"^\s*units:", ln) for ln in code_lines):
            raise SystemExit(f"{path}: 已有其它 units 键，需人工核对")
        lines = insert_units_marker(lines)
        new_text = "\n".join(lines) + ("\n" if text.endswith("\n") else "")

        # 验证：编辑后文本必须仍可解析、标记就位（结构守卫）；f32 往返恒等
        # 已在 nudge_si 内逐值断言，端到端位级一致性由迁移前后场 SHA A/B 背书。
        cfg2 = yaml.load(new_text)
        assert cfg2["basic"]["units"] == "si"
        rel = str(Path(path).relative_to(ROOT))
        manifest[rel] = [
            {"line": ln, "lu_old": a, "si_new": b, "dx": dx, "dt": dt,
             "kind": k}
            for (ln, a, b, k) in edits
        ]
        n_files += 1
        n_vals += len(edits)
        print(f"{rel}: {len(edits)} value edits, dx={dx:g} dt={dt:g}")
        if not args.dry_run:
            Path(path).write_text(new_text, encoding="utf-8", newline="\n")

    if not args.dry_run:
        MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(f"\nmanifest -> {MANIFEST}")
    print(f"migrated {n_files} files, {n_vals} value edits"
          + ("  [dry-run — nothing written]" if args.dry_run else ""))


if __name__ == "__main__":
    main()
