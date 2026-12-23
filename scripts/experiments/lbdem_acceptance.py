#!/usr/bin/env python3
"""Registry-driven judge for the LBM-DEM pyrolysis acceptance battery.

Role:   Read `scripts/experiments/lbdem_cases.yaml` (the pre-registered criteria) and a
        `result.json` produced by a case runner, then return one of four verdicts:
        PASS (0), FAIL (1), NO TEETH (2), VOID (3).  The judge never computes physics and
        never fills a missing number: missing data is NO TEETH, a pending case is VOID.
Callers: `python scripts/experiments/lbdem_acceptance.py --validate|--selftest|--judge`,
        `tests/core/test_lbdem_acceptance.py`, and the downstream validation node.

Why a registry instead of one script per case: the repo already has ~30 bespoke
`*_judge.py` files, and the recurring failure mode is a criterion that drifts away from the
reading it was registered against.  Here the criterion, its pinned operating point and its
analytic anchor live in one YAML file; `--validate` recomputes every anchor through
`lbdem_reference.py`, so a criterion cannot quote a number the instrument no longer produces.

Result schema (schema=1):
    {"schema": 1, "case_id": "V1.1", "registry_version": "lbdem-2026-11-30",
     "commit": "...", "created_utc": "...",
     "reference": {"<anchor name>": 0.277...},
     "floor": {"<measured metric>": 0.0004},
     "metrics": {"<case-scope metric>": 0.0},
     "legs": [{"name": "n80", "params": {"Bi": 1e9, "Fo": 0.2},
               "metrics": {"T_center_rel_err": 0.003}, "artifacts": ["..."]}]}

Exit codes are the contract: 0 PASS, 1 FAIL, 2 NO TEETH (instrument/data problem),
3 VOID (case not runnable yet).  A FAIL is a physics verdict; a NO TEETH is never a pass.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "scripts" / "experiments" / "lbdem_cases.yaml"
REFERENCE_MODULE = ROOT / "scripts" / "experiments" / "lbdem_reference.py"

VALID_STATUS = ("ready", "pending-config", "pending-code", "pending-data", "inherited")
VALID_OPS = ("le", "ge", "between")
VALID_SCOPES = (None, "leg", "case")
MIN_CASES = 20  # activity leg: a registry smaller than this is not the acceptance battery


def _load_reference():
    spec = importlib.util.spec_from_file_location("lbdem_reference", REFERENCE_MODULE)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load {REFERENCE_MODULE}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def load_registry(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return data


def _criterion_width(crit: dict) -> float:
    if crit["op"] == "between":
        return (float(crit["high"]) - float(crit["low"])) / 2.0
    return abs(float(crit["threshold"]))


def _check_anchor(anchor, ref, where: str, errors: list[str]) -> None:
    if anchor is None:
        return
    if not isinstance(anchor, dict):
        errors.append(f"{where}: reference.anchor must be a mapping or null")
        return
    name = anchor.get("name")
    value = anchor.get("value")
    tol = anchor.get("rel_tol")
    if not isinstance(name, str) or not name:
        errors.append(f"{where}: anchor.name missing")
        return
    if not _finite(value):
        errors.append(f"{where}: anchor.value must be finite")
        return
    if not _finite(tol) or tol <= 0.0:
        errors.append(f"{where}: anchor.rel_tol must be > 0")
        return
    try:
        recomputed = ref.evaluate(name)
    except KeyError as exc:
        errors.append(f"{where}: {exc}")
        return
    if _rel(recomputed, float(value)) > float(tol):
        errors.append(
            f"{where}: anchor {name} drifted: pinned {value!r} but reference computes {recomputed!r} "
            f"(rel={_rel(recomputed, float(value)):.3e} > {tol})"
        )


def validate_registry(reg: dict, ref) -> tuple[list[str], dict]:
    """Structural + anchor validation.  Returns (errors, counts)."""
    errors: list[str] = []
    if reg.get("schema") != 1:
        errors.append(f"registry.schema must be 1, got {reg.get('schema')!r}")
    if not isinstance(reg.get("version"), str) or not reg["version"]:
        errors.append("registry.version missing")
    cases = reg.get("cases")
    if not isinstance(cases, list) or not cases:
        errors.append("registry.cases must be a non-empty list")
        return errors, {"cases": 0}

    seen_ids: set[str] = set()
    seen_criteria: set[str] = set()
    counts: dict[str, int] = {s: 0 for s in VALID_STATUS}
    n_criteria = 0
    n_anchors = 0

    for i, case in enumerate(cases):
        where = f"cases[{i}]"
        if not isinstance(case, dict):
            errors.append(f"{where}: not a mapping")
            continue
        cid = case.get("id")
        if not isinstance(cid, str) or not cid:
            errors.append(f"{where}: id missing")
            continue
        where = f"case {cid}"
        if cid in seen_ids:
            errors.append(f"{where}: duplicate id")
        seen_ids.add(cid)
        if not str(case.get("level", "")).startswith(("V", "S")):
            errors.append(f"{where}: level must start with V or S, got {case.get('level')!r}")
        for key in ("title", "question", "runner"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                errors.append(f"{where}: {key} missing")
        status = case.get("status")
        if status not in VALID_STATUS:
            errors.append(f"{where}: status {status!r} not in {VALID_STATUS}")
            continue
        counts[status] += 1

        legs = case.get("legs")
        if not isinstance(legs, dict):
            errors.append(f"{where}: legs must be a mapping")
            continue
        required = legs.get("required")
        names = legs.get("names")
        if not isinstance(required, int) or required < 1:
            errors.append(f"{where}: legs.required must be a positive int")
        if names is not None:
            if not isinstance(names, list) or len(names) != required:
                errors.append(f"{where}: legs.names must have exactly {required} entries")
            elif len(set(names)) != len(names):
                errors.append(f"{where}: legs.names has duplicates")
        leg_params = legs.get("params") or {}
        if leg_params and names is not None:
            unknown = set(leg_params) - set(names)
            if unknown:
                errors.append(f"{where}: legs.params names not in legs.names: {sorted(unknown)}")

        pins = case.get("pins") or {}
        for key, rng in pins.items():
            if not isinstance(rng, list) or len(rng) != 2 or not all(_finite(v) for v in rng):
                errors.append(f"{where}: pin {key!r} must be [low, high]")
            elif rng[0] > rng[1]:
                errors.append(f"{where}: pin {key!r} low > high")

        criteria = case.get("criteria")
        if not isinstance(criteria, list):
            errors.append(f"{where}: criteria must be a list")
            continue
        if status == "ready" and not criteria:
            errors.append(f"{where}: a ready case must carry at least one criterion")
        for j, crit in enumerate(criteria):
            cwhere = f"{where} criterion[{j}]"
            if not isinstance(crit, dict):
                errors.append(f"{cwhere}: not a mapping")
                continue
            crit_id = crit.get("id")
            if not isinstance(crit_id, str) or not crit_id:
                errors.append(f"{cwhere}: id missing")
            elif crit_id in seen_criteria:
                errors.append(f"{cwhere}: duplicate criterion id {crit_id}")
            else:
                seen_criteria.add(crit_id)
            n_criteria += 1
            if not isinstance(crit.get("metric"), str) or not crit["metric"]:
                errors.append(f"{cwhere}: metric missing")
            if crit.get("op") not in VALID_OPS:
                errors.append(f"{cwhere}: op {crit.get('op')!r} not in {VALID_OPS}")
            if crit.get("scope") not in VALID_SCOPES:
                errors.append(f"{cwhere}: scope must be absent, 'leg' or 'case'")
            if crit.get("op") in ("le", "ge"):
                if not _finite(crit.get("threshold")):
                    errors.append(f"{cwhere}: threshold must be finite for op={crit.get('op')}")
            if crit.get("op") == "between":
                lo, hi = crit.get("low"), crit.get("high")
                if not (_finite(lo) and _finite(hi)) or lo > hi:
                    errors.append(f"{cwhere}: between needs finite low <= high")
            if not isinstance(crit.get("unit"), str) or not crit["unit"]:
                errors.append(f"{cwhere}: unit missing")
            floor = crit.get("floor")
            if not isinstance(floor, dict) or floor.get("kind") not in ("analytic", "measured"):
                errors.append(f"{cwhere}: floor.kind must be analytic or measured")
            elif not isinstance(floor.get("basis"), str) or not floor["basis"].strip():
                errors.append(f"{cwhere}: floor.basis must explain where the tolerance comes from")
            if crit.get("leg") is not None and names is not None and crit["leg"] not in names:
                errors.append(f"{cwhere}: leg {crit['leg']!r} not in legs.names")

        anchor = (case.get("reference") or {}).get("anchor")
        if anchor is not None:
            n_anchors += 1
            _check_anchor(anchor, ref, where, errors)

        if status.startswith("pending"):
            if not isinstance(case.get("blocked_by"), str) or not case["blocked_by"].strip():
                errors.append(f"{where}: a {status} case must name blocked_by")
        if status == "inherited":
            gate = case.get("gate")
            if not isinstance(gate, str) or not (ROOT / gate).is_file():
                errors.append(f"{where}: inherited case needs an existing gate path, got {gate!r}")
        if status == "ready":
            cfg = case.get("config")
            harness = case.get("harness")
            runnable = False
            if isinstance(cfg, str) and (ROOT / cfg).is_file():
                runnable = True
            if isinstance(harness, str) and (ROOT / harness).is_file():
                runnable = True
            if not runnable:
                errors.append(f"{where}: ready case has no existing config/harness path")

    if len(cases) < MIN_CASES:
        errors.append(f"NO TEETH: registry has {len(cases)} cases (<{MIN_CASES})")
    if counts["ready"] < 1:
        errors.append("NO TEETH: no ready case; nothing can be judged today")
    if counts["inherited"] < 1:
        errors.append("NO TEETH: no inherited case; the existing battery is not referenced")
    if counts["pending-code"] < 1 and counts["pending-config"] < 1:
        errors.append("NO TEETH: no pending case; the unimplemented modules are not registered")

    counts.update({"cases": len(cases), "criteria": n_criteria, "anchors": n_anchors})
    return errors, counts


def _legs_by_name(case: dict, result: dict) -> tuple[dict[str, dict], list[str]]:
    problems: list[str] = []
    legs = result.get("legs")
    if not isinstance(legs, list):
        return {}, ["result.legs missing or not a list"]
    by_name: dict[str, dict] = {}
    for leg in legs:
        if not isinstance(leg, dict):
            problems.append("a result leg is not a mapping")
            continue
        name = leg.get("name")
        if not isinstance(name, str) or not name:
            problems.append("a result leg has no name")
            continue
        if name in by_name:
            problems.append(f"duplicate result leg {name!r}")
        by_name[name] = leg
    spec = case.get("legs") or {}
    required = spec.get("required")
    names = spec.get("names")
    if isinstance(required, int) and len(by_name) != required:
        problems.append(f"expected {required} legs, got {len(by_name)}")
    if names is not None and set(by_name) != set(names):
        problems.append(f"leg names {sorted(by_name)} != registered {sorted(names)}")
    return by_name, problems


def _check_pins(case: dict, by_name: dict[str, dict]) -> list[str]:
    problems: list[str] = []
    global_pins = case.get("pins") or {}
    per_leg = (case.get("legs") or {}).get("params") or {}
    for name, leg in by_name.items():
        params = leg.get("params")
        if not isinstance(params, dict):
            problems.append(f"leg {name!r} has no params mapping")
            continue
        merged = dict(global_pins)
        merged.update(per_leg.get(name) or {})
        for key, rng in merged.items():
            value = params.get(key)
            if not _finite(value):
                problems.append(f"leg {name!r}: pinned parameter {key!r} missing")
            elif not (float(rng[0]) <= float(value) <= float(rng[1])):
                problems.append(
                    f"leg {name!r}: {key}={value!r} outside pinned [{rng[0]}, {rng[1]}]"
                )
    return problems


def _floor_problems(case: dict, result: dict) -> list[str]:
    problems: list[str] = []
    floor_block = result.get("floor") or {}
    if not isinstance(floor_block, dict):
        return ["result.floor must be a mapping"]
    for crit in case.get("criteria") or []:
        floor = crit.get("floor") or {}
        if floor.get("kind") != "measured":
            continue
        metric = crit.get("metric")
        measured = floor_block.get(metric)
        if not _finite(measured):
            problems.append(
                f"criterion {crit.get('id')}: measured floor for {metric!r} missing in result"
            )
            continue
        factor = float(floor.get("factor", 3.0))
        width = _criterion_width(crit)
        if width < factor * float(measured):
            problems.append(
                f"criterion {crit.get('id')}: tolerance {width:g} < {factor:g}x measured floor "
                f"{measured:g} ({metric}); criterion is inside the noise"
            )
    return problems


def _evaluate_criteria(case: dict, result: dict, by_name: dict[str, dict]) -> list[tuple]:
    rows: list[tuple] = []
    case_metrics = result.get("metrics") or {}
    for crit in case.get("criteria") or []:
        scope = crit.get("scope", "leg")
        targets: list[tuple[str, dict]] = []
        if scope == "case":
            targets = [("case", case_metrics)]
        elif crit.get("leg"):
            targets = [(crit["leg"], by_name[crit["leg"]].get("metrics") or {})]
        else:
            targets = [(n, leg.get("metrics") or {}) for n, leg in by_name.items()]
        for where, metrics in targets:
            metric = crit["metric"]
            if not isinstance(metrics, dict) or metric not in metrics:
                rows.append((crit, where, None, f"metric {metric!r} missing"))
                continue
            value = metrics[metric]
            if not _finite(value):
                rows.append((crit, where, value, "metric is not finite"))
                continue
            if crit["op"] == "le":
                ok = float(value) <= float(crit["threshold"])
                rule = f"<= {crit['threshold']:g}"
            elif crit["op"] == "ge":
                ok = float(value) >= float(crit["threshold"])
                rule = f">= {crit['threshold']:g}"
            else:
                ok = float(crit["low"]) <= float(value) <= float(crit["high"])
                rule = f"in [{crit['low']:g}, {crit['high']:g}]"
            rows.append((crit, where, value, "ok" if ok else f"violates {rule}"))
    return rows


def judge_case(case: dict, result: dict, registry_version: str) -> tuple[int, str, list[str]]:
    """Return (exit_code, verdict, reasons)."""
    status = case.get("status")
    if isinstance(status, str) and status.startswith("pending"):
        return 3, "VOID", [f"case is {status}: {case.get('blocked_by', '')}"]
    if status == "inherited":
        return 3, "VOID", [f"inherited gate: {case.get('gate')} (run it, not this judge)"]
    if status != "ready":
        return 2, "NO TEETH", [f"unknown status {status!r}"]

    reasons: list[str] = []
    if not isinstance(result, dict):
        return 2, "NO TEETH", ["result is not a mapping"]
    if result.get("schema") != 1:
        reasons.append(f"result.schema must be 1, got {result.get('schema')!r}")
    if result.get("case_id") != case.get("id"):
        reasons.append(f"result.case_id {result.get('case_id')!r} != {case.get('id')!r}")
    if result.get("registry_version") != registry_version:
        reasons.append(
            f"result.registry_version {result.get('registry_version')!r} != {registry_version!r} "
            "(stale result)"
        )
    if reasons:
        return 2, "NO TEETH", reasons

    by_name, leg_problems = _legs_by_name(case, result)
    if leg_problems:
        return 2, "NO TEETH", leg_problems
    pin_problems = _check_pins(case, by_name)
    if pin_problems:
        return 2, "NO TEETH", pin_problems
    floor_problems = _floor_problems(case, result)
    if floor_problems:
        return 2, "NO TEETH", floor_problems

    anchor = (case.get("reference") or {}).get("anchor")
    if anchor is not None:
        name = anchor["name"]
        got = (result.get("reference") or {}).get(name)
        if not _finite(got):
            return 2, "NO TEETH", [f"result.reference[{name!r}] missing"]
        tol = float(anchor["rel_tol"])
        if _rel(float(got), float(anchor["value"])) > tol:
            return 2, "NO TEETH", [
                f"anchor {name} drifted: result {got!r} vs registry {anchor['value']!r}"
            ]

    rows = _evaluate_criteria(case, result, by_name)
    if not rows:
        return 2, "NO TEETH", ["case has no criteria to evaluate"]
    detail: list[str] = []
    failures: list[str] = []
    for crit, where, value, note in rows:
        label = f"{crit.get('id')} {where}"
        if value is None or note == "metric is not finite":
            return 2, "NO TEETH", [f"{label}: {note}"]
        detail.append(f"  {label:24s} {crit['metric']}={float(value):.10g} {note}")
        if note != "ok":
            failures.append(f"{label}: {crit['metric']}={float(value):.10g} {note}")
    if failures:
        return 1, "FAIL", failures + detail
    return 0, "PASS", detail


def find_case(reg: dict, case_id: str) -> dict:
    for case in reg.get("cases") or []:
        if case.get("id") == case_id:
            return case
    raise KeyError(f"case {case_id!r} not in registry")


def emit_template(case: dict) -> dict:
    names = (case.get("legs") or {}).get("names") or []
    required = int((case.get("legs") or {}).get("required", 1))
    if not names:
        names = [f"leg{i + 1}" for i in range(required)]
    global_pins = case.get("pins") or {}
    per_leg = (case.get("legs") or {}).get("params") or {}
    legs = []
    for name in names:
        params = {}
        for key, rng in global_pins.items():
            params[key] = 0.5 * (float(rng[0]) + float(rng[1]))
        for key, rng in (per_leg.get(name) or {}).items():
            params[key] = 0.5 * (float(rng[0]) + float(rng[1]))
        metrics = {}
        for crit in case.get("criteria") or []:
            if crit.get("scope") == "case":
                continue
            if crit.get("leg") in (None, name):
                metrics[crit["metric"]] = None
        legs.append({"name": name, "params": params, "metrics": metrics, "artifacts": []})
    metrics = {}
    for crit in case.get("criteria") or []:
        if crit.get("scope") == "case":
            metrics[crit["metric"]] = None
    anchor = (case.get("reference") or {}).get("anchor")
    floor = {}
    for crit in case.get("criteria") or []:
        if (crit.get("floor") or {}).get("kind") == "measured":
            floor[crit["metric"]] = None
    return {
        "schema": 1,
        "case_id": case["id"],
        "registry_version": None,
        "commit": None,
        "created_utc": None,
        "reference": {anchor["name"]: anchor["value"]} if anchor else {},
        "floor": floor,
        "metrics": metrics,
        "legs": legs,
    }


# ---------------------------------------------------------------------------------------------
# self-test: the judge itself must be able to produce all four verdicts for known reasons.
# ---------------------------------------------------------------------------------------------
def _selftest_case() -> dict:
    return {
        "id": "T1",
        "level": "V1",
        "title": "selftest",
        "status": "ready",
        "runner": "unit",
        "question": "does the judge discriminate?",
        "reference": {
            "anchor": {
                "name": "sphere_center_theta_Fo0p2",
                "value": 0.277077610191473,
                "rel_tol": 1.0e-09,
            }
        },
        "pins": {"Bi": [1.0e9, 1.0e12], "Fo": [0.2, 0.2]},
        "legs": {"required": 2, "names": ["a", "b"]},
        "criteria": [
            {
                "id": "T1a", "metric": "m1", "op": "le", "threshold": 1.0, "unit": "1",
                "floor": {"kind": "analytic", "basis": "selftest"},
            },
            {
                "id": "T1b", "metric": "m2", "op": "ge", "threshold": 1.0, "unit": "1",
                "floor": {"kind": "measured", "basis": "selftest"},
            },
        ],
    }


def _selftest_result() -> dict:
    return {
        "schema": 1,
        "case_id": "T1",
        "registry_version": "selftest",
        "reference": {"sphere_center_theta_Fo0p2": 0.277077610191473},
        "floor": {"m2": 0.01},
        "metrics": {},
        "legs": [
            {"name": "a", "params": {"Bi": 1.0e9, "Fo": 0.2}, "metrics": {"m1": 0.5, "m2": 1.2}},
            {"name": "b", "params": {"Bi": 1.0e9, "Fo": 0.2}, "metrics": {"m1": 0.5, "m2": 1.2}},
        ],
    }


def run_selftest() -> int:
    case = _selftest_case()
    good = _selftest_result()
    variants: list[tuple[str, dict, int]] = []

    variants.append(("exact pass", copy.deepcopy(good), 0))

    bad = copy.deepcopy(good)
    bad["legs"][0]["metrics"]["m1"] = 1.5
    variants.append(("threshold violation", bad, 1))

    bad = copy.deepcopy(good)
    del bad["legs"][0]["metrics"]["m1"]
    variants.append(("missing metric", bad, 2))

    bad = copy.deepcopy(good)
    bad["legs"][0]["params"]["Fo"] = 0.3
    variants.append(("pin outside", bad, 2))

    bad = copy.deepcopy(good)
    bad["reference"]["sphere_center_theta_Fo0p2"] *= 1.1
    variants.append(("anchor drift", bad, 2))

    bad = copy.deepcopy(good)
    del bad["floor"]["m2"]
    variants.append(("measured floor missing", bad, 2))

    bad = copy.deepcopy(good)
    bad["floor"]["m2"] = 0.5
    variants.append(("tolerance inside noise", bad, 2))

    pending = copy.deepcopy(case)
    pending["status"] = "pending-code"
    pending["blocked_by"] = "selftest"
    variants.append(("pending case", copy.deepcopy(good), 3))
    # judge_case takes the case, so the pending variant needs its own call below.

    bad = copy.deepcopy(good)
    bad["case_id"] = "T2"
    variants.append(("wrong case id", bad, 2))

    bad = copy.deepcopy(good)
    bad["legs"] = bad["legs"][:1]
    variants.append(("short leg list", bad, 2))

    failures = 0
    for i, (label, result, expected) in enumerate(variants):
        c = pending if label == "pending case" else case
        got, _verdict, why = judge_case(c, result, "selftest")
        ok = got == expected
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  selftest[{i}] {label:28s} "
              f"expected={expected} got={got} {'' if ok else ' | '.join(why)}")
    if failures:
        print(f"SELFTEST FAIL {len(variants) - failures}/{len(variants)}")
        return 1
    print(f"SELFTEST OK {len(variants)}/{len(variants)}")
    return 0


# ---------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LBM-DEM pyrolysis acceptance judge")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validate", action="store_true", help="check registry structure and anchors")
    g.add_argument("--selftest", action="store_true", help="prove the judge can emit all verdicts")
    g.add_argument("--list", action="store_true", help="list cases")
    g.add_argument("--emit-template", metavar="CASE", help="print a result.json template")
    g.add_argument("--judge", metavar="CASE", help="judge one result.json")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--result", help="result.json for --judge")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    try:
        reg = load_registry(Path(args.registry))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"NO TEETH: cannot read registry: {exc}", file=sys.stderr)
        return 2

    ref = _load_reference()
    errors, counts = validate_registry(reg, ref)

    if args.validate:
        print(f"cases={counts.get('cases', 0)} criteria={counts['criteria']} "
              f"anchors={counts['anchors']} status="
              + " ".join(f"{k}:{counts[k]}" for k in VALID_STATUS))
        if errors:
            for err in errors:
                print(f"FAIL  {err}", file=sys.stderr)
            print("VERDICT: NO TEETH", file=sys.stderr)
            return 2
        print("VERDICT: VALID")
        return 0

    if args.list:
        for case in reg.get("cases") or []:
            lane = (case.get("cost") or {}).get("lane", "-")
            print(f"{case['id']:5s} {case.get('level', '?'):3s} {case.get('status', '?'):14s} "
                  f"legs={case['legs']['required']:<2d} crit={len(case.get('criteria') or []):<2d} "
                  f"lane={lane}")
        return 0

    if args.emit_template:
        try:
            case = find_case(reg, args.emit_template)
        except KeyError as exc:
            print(f"NO TEETH: {exc}", file=sys.stderr)
            return 2
        template = emit_template(case)
        template["registry_version"] = reg.get("version")
        print(json.dumps(template, indent=2, ensure_ascii=False))
        return 0

    if args.judge:
        if not args.result:
            print("NO TEETH: --judge needs --result", file=sys.stderr)
            return 2
        try:
            case = find_case(reg, args.judge)
            with Path(args.result).open("r", encoding="utf-8") as fh:
                result = json.load(fh)
        except (KeyError, OSError, json.JSONDecodeError) as exc:
            print(f"NO TEETH: {exc}", file=sys.stderr)
            return 2
        code, verdict, reasons = judge_case(case, result, str(reg.get("version")))
        for line in reasons:
            print(line)
        print(f"VERDICT: {verdict} ({case['id']})")
        return code

    print("NO TEETH: no action selected", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
