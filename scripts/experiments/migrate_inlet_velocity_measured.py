#!/usr/bin/env python
"""Restore the MEASURED inlet velocity on the particle-pyrolysis benchmark legs
(user ruling: 「入口速度等有实验值的量保持实验值」).

Zuk 2022 §5.5 / Table 10 sets the macro-TGA carrier-gas inlet at 0.01 m/s.  The
park/ax688 family has been running HALF of it -- 0.005 m/s -- since before the SI
migration, and the flagship config's own comment records it: "忠实值 = Zuk Table 10
入口风速 0.01 m/s，本家族历史腿跑的是它的一半 ... 气侧对流 62x 只动 te 2.6 %，故不改值、
只登记".  The registration was honest but the deviation then propagated to 91 configs
and became the family's implicit reference.

Population rule (same shape as migrate_tube300_.py): the particle-pyrolysis
benchmark cases, identified by an `si`-unit config carrying a `wood_particle`-style
solid zone with an inlet `velocity` whose magnitude is exactly the halved 0.005.
Excluded by name and left alone, because varying the flow IS their subject:
`*_diag_*`, `*_slow*`, `*ofvel*`, `*darcy*`, `*_probe*`, `vv_*`, `*_grid_*`.
19 such configs are listed by the dry run; among them the `ofvel` legs already run the
faithful 0.01, which is why the family has both readings.

Text surgery only on the velocity line(s) inside boundaryCondition -- a YAML
round-tripper reflows `key      :` alignment and drops comment blocks attached to a
rewritten key (measured during the emissivity migration).  Idempotent; dry run by
default, writes only with --apply.

    .venv/Scripts/python.exe scripts/experiments/migrate_inlet_velocity_measured.py
    .venv/Scripts/python.exe scripts/experiments/migrate_inlet_velocity_measured.py --apply
"""
from __future__ import annotations

import argparse
import glob
import pathlib
import re

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]

HALVED = 0.005
MEASURED = 0.01
NOTE = "# Zuk 2022 Table 10 measured carrier-gas inlet (was the halved 0.005)"
EXCLUDE = re.compile(r"diag|slow|ofvel|darcy|probe|grid_|^vv_|_vv_")


def is_target(cfg) -> bool:
    if not isinstance(cfg, dict):
        return False
    if (cfg.get("basic") or {}).get("units") != "si":
        return False
    for spec in (cfg.get("boundaryCondition") or {}).values():
        flow = (spec or {}).get("flow") if isinstance(spec, dict) else None
        v = flow.get("velocity") if isinstance(flow, dict) else None
        if isinstance(v, list) and v and max(abs(float(x)) for x in v) == HALVED:
            return True
    return False


def faces_to_fix(cfg) -> tuple[list[str], list[float] | None, str | None]:
    """(faces, new velocity vector, ambiguity-reason).

    The rewrite is text-level, so it must be provably unambiguous: exactly the BC
    inlet faces carry 0.005, and no other velocity in the file (e.g. the flow IC)
    does.  Otherwise the file is reported for manual handling instead of guessed.
    """
    faces: list[str] = []
    new_vec: list[float] | None = None
    for face, spec in (cfg.get("boundaryCondition") or {}).items():
        flow = (spec or {}).get("flow") if isinstance(spec, dict) else None
        v = flow.get("velocity") if isinstance(flow, dict) else None
        if isinstance(v, list) and v and max(abs(float(x)) for x in v) == HALVED:
            faces.append(face)
            cand = [MEASURED if abs(float(x)) == HALVED else float(x) for x in v]
            if new_vec is None:
                new_vec = cand
            elif new_vec != cand:
                return faces, None, "inlet faces disagree on the target vector"
    ic = ((cfg.get("initialCondition") or {}).get("flow") or {}).get("velocity")
    if isinstance(ic, list) and ic and max(abs(float(x)) for x in ic) == HALVED:
        return faces, None, "initialCondition.flow.velocity also holds the halved value"
    return faces, new_vec, None


def edit(path: pathlib.Path) -> int:
    """Rewrite the 0.005 entry of every `velocity:` line to 0.01.

    Handles both shapes the configs actually use: flow style
    (`velocity: [0.0, 0.005]`) and block style (`velocity:` then `- 0.005`).
    Returns the number of rewritten lines; the caller has already proven the file
    contains nothing but the intended targets.
    """
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    changed = 0
    for ln in lines:
        m = re.match(r"^(\s*)(velocity\s*:\s*)(\[[^\]]*\])(\s*(?:#.*)?)$", ln)
        if m and _has_halved(m.group(3)):
            body = re.sub(r"(?<![\d.])0\.005(?![\d])", f"{MEASURED:g}", m.group(3))
            out.append(f"{m.group(1)}{m.group(2)}{body}{m.group(4)} {NOTE}\n")
            changed += 1
            continue
        if HALVED in _floats(ln) and re.match(r"^\s*-\s*[-\d.]", ln):
            parent = next((o for o in reversed(out) if "velocity" in o), "")
            if re.search(r"velocity\s*:\s*$", parent):
                new = re.sub(r"(?<![\d.])0\.005(?![\d])", f"{MEASURED:g}", ln)
                out.append(new.rstrip("\n") + f"  {NOTE}\n")
                changed += 1
                continue
        out.append(ln)
    if not changed:
        raise AssertionError(f"{path.name}: no velocity line matched")
    path.write_text("".join(out), encoding="utf-8")
    return changed


def _floats(text: str) -> list[float]:
    vals = []
    for tok in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", text):
        try:
            vals.append(abs(float(tok)))
        except ValueError:
            pass
    return vals


def _has_halved(body: str) -> bool:
    return HALVED in _floats(body)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    targets, excluded, ambiguous = [], [], []
    for path in sorted(glob.glob(str(ROOT / "configs" / "**" / "*.yaml"), recursive=True)):
        p = pathlib.Path(path)
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not is_target(cfg):
            continue
        faces, new_vec, why = faces_to_fix(cfg)
        if new_vec is None:
            ambiguous.append((p.name, why))
            continue
        (excluded if EXCLUDE.search(p.name) else targets).append((p, new_vec))

    found = len(targets) + len(excluded) + len(ambiguous)
    print(f"configs with the halved 0.005 m/s inlet : {found}")
    print(f"  to migrate -> {MEASURED} m/s          : {len(targets)}")
    print(f"  excluded (flow-varying diagnostics)   : {len(excluded)}")
    print(f"  refused (ambiguous target)            : {len(ambiguous)}")
    for p, _ in excluded:
        print(f"    keep  {p.name}")
    for name, why in ambiguous:
        print(f"    SKIP  {name}: {why}")
    if ambiguous:
        print("\nrefusing --apply while any file is ambiguous.")
        return 2 if args.apply else 0
    if not args.apply:
        print("\ndry run -- nothing written.")
        return 0
    total = 0
    for p, _vec in targets:
        total += edit(p)
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        if is_target(cfg):
            print(f"  !! still halved after edit: {p.name}")
            return 1
    print(f"\napplied: {len(targets)} files, {total} velocity lines rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
