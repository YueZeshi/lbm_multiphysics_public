"""Gate for the LBM-DEM acceptance registry and its judge.

Role:   Prove that `scripts/experiments/lbdem_cases.yaml` is a live, pre-registered battery and
        that `scripts/experiments/lbdem_acceptance.py` discriminates PASS / FAIL / NO TEETH /
        VOID for the reasons it claims.  Teeth: the judge's own selftest, a mutation leg that
        corrupts a pinned anchor and a status and must be rejected, and a ready-case template
        round-trip that catches a criterion whose metric never reaches a result file.
Callers: `pytest tests/core/test_lbdem_acceptance.py` (default lane; no Taichi, no solver).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
JUDGE = ROOT / "scripts" / "experiments" / "lbdem_acceptance.py"
REFERENCE = ROOT / "scripts" / "experiments" / "lbdem_reference.py"
REGISTRY = ROOT / "scripts" / "experiments" / "lbdem_cases.yaml"
PYTHON = sys.executable
TIMEOUT = 120


def _run(*args: str, timeout: int = TIMEOUT) -> subprocess.CompletedProcess:
    assert JUDGE.is_file(), f"judge missing: {JUDGE}"
    assert REFERENCE.is_file(), f"reference missing: {REFERENCE}"
    return subprocess.run(
        [PYTHON, str(JUDGE), *args],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=timeout,
    )


def _load_registry() -> dict:
    with REGISTRY.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    assert isinstance(data, dict) and isinstance(data.get("cases"), list)
    return data


def _load_reference():
    spec = importlib.util.spec_from_file_location("lbdem_reference", REFERENCE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_registry(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "lbdem_cases.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _result_for(case: dict, *, version: str | None = None) -> dict:
    """Build an all-zero result that satisfies structure, pins and anchors (not criteria).

    The registry version is read from the file, never hardcoded: a revision bump must turn a
    stale result into NO TEETH here, not silently keep the fixture alive (R72).
    """
    if version is None:
        version = _load_registry()["version"]
    legs = case.get("legs") or {}
    names = legs.get("names") or [f"leg{i + 1}" for i in range(int(legs.get("required", 1)))]
    params: dict = {}
    for key, rng in (case.get("pins") or {}).items():
        params[key] = 0.5 * (float(rng[0]) + float(rng[1]))
    result_legs = []
    for name in names:
        leg_params = dict(params)
        for key, rng in ((legs.get("params") or {}).get(name) or {}).items():
            leg_params[key] = 0.5 * (float(rng[0]) + float(rng[1]))
        result_legs.append({"name": name, "params": leg_params, "metrics": {}})
    anchor = (case.get("reference") or {}).get("anchor")
    return {
        "schema": 1,
        "case_id": case["id"],
        "registry_version": version,
        "reference": {anchor["name"]: anchor["value"]} if anchor else {},
        "floor": {},
        "metrics": {},
        "legs": result_legs,
    }


def test_registry_validates_with_counts() -> None:
    proc = _run("--validate")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "VERDICT: VALID" in out
    # activity leg: a registry that silently shrank to nothing must not validate.
    fields = dict(part.split("=", 1) for part in out.split()[0:3])
    assert int(fields["cases"]) >= 25, out
    assert int(fields["criteria"]) >= 60, out
    assert int(fields["anchors"]) >= 10, out
    assert "ready:" in out and "inherited:" in out and "pending-code:" in out


def test_judge_selftest_reaches_all_verdicts() -> None:
    proc = _run("--selftest")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SELFTEST OK" in proc.stdout
    assert proc.stdout.count("PASS  selftest[") >= 10


def test_every_registered_anchor_recomputes() -> None:
    ref = _load_reference()
    data = _load_registry()
    seen = 0
    for case in data["cases"]:
        anchor = (case.get("reference") or {}).get("anchor")
        if not anchor:
            continue
        got = ref.evaluate(anchor["name"])
        rel = abs(got - float(anchor["value"])) / max(abs(float(anchor["value"])), 1.0e-30)
        assert rel <= float(anchor["rel_tol"]), (
            f"{case['id']}: anchor {anchor['name']} registry={anchor['value']!r} "
            f"reference={got!r} rel={rel:.3e}"
        )
        seen += 1
    assert seen >= 10, f"only {seen} anchors recomputed; the registry lost its numbers"


def test_ready_case_template_carries_every_criterion_metric() -> None:
    data = _load_registry()
    ready = [c for c in data["cases"] if c.get("status") == "ready"]
    assert ready, "no ready case: nothing can be judged today"
    for case in ready:
        proc = _run("--emit-template", case["id"])
        assert proc.returncode == 0, proc.stderr
        tmpl = json.loads(proc.stdout)
        assert tmpl["case_id"] == case["id"]
        assert tmpl["registry_version"] == data["version"]
        legs = {leg["name"]: leg for leg in tmpl["legs"]}
        for crit in case.get("criteria") or []:
            metric = crit["metric"]
            if crit.get("scope") == "case":
                assert metric in tmpl["metrics"], f"{case['id']}: {metric} missing from metrics"
            elif crit.get("leg"):
                assert metric in legs[crit["leg"]]["metrics"], (
                    f"{case['id']}: {metric} missing from leg {crit['leg']}"
                )
            else:
                for name in legs:
                    assert metric in legs[name]["metrics"], (
                        f"{case['id']}: {metric} missing from leg {name}"
                    )
            if (crit.get("floor") or {}).get("kind") == "measured":
                assert metric in tmpl["floor"], f"{case['id']}: {metric} missing from floor"


def test_pending_and_inherited_cases_are_void_not_fail(tmp_path: Path) -> None:
    data = _load_registry()
    pending = next(c for c in data["cases"] if c.get("status") == "pending-code")
    inherited = next(c for c in data["cases"] if c.get("status") == "inherited")
    for case in (pending, inherited):
        result = _result_for(case)
        proc = _run("--judge", case["id"], "--result", str(_write_result(tmp_path, case, result)))
        assert proc.returncode == 3, proc.stdout + proc.stderr
        assert "VOID" in proc.stdout


def _write_result(directory: Path, case: dict, result: dict) -> Path:
    path = directory / f"{case['id']}_void.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def test_judge_discriminates_on_a_ready_case(tmp_path: Path) -> None:
    data = _load_registry()
    case = next(c for c in data["cases"] if c.get("status") == "ready")
    good = _result_for(case)
    # fill every criterion metric with an in-band value
    for crit in case.get("criteria") or []:
        value = _in_band(crit)
        if crit.get("scope") == "case":
            good["metrics"][crit["metric"]] = value
        else:
            for leg in good["legs"]:
                if crit.get("leg") in (None, leg["name"]):
                    leg["metrics"][crit["metric"]] = value
            if crit.get("floor") and crit["floor"].get("kind") == "measured":
                good["floor"][crit["metric"]] = 0.0
    ok_path = _write_result(tmp_path, case, good)
    proc = _run("--judge", case["id"], "--result", str(ok_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout

    bad = json.loads(json.dumps(good))
    bad["legs"][0]["metrics"][(case["criteria"][0])["metric"]] = 1.0e9
    bad_path = tmp_path / f"{case['id']}_fail.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    proc = _run("--judge", case["id"], "--result", str(bad_path))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "FAIL" in proc.stdout

    stale = json.loads(json.dumps(good))
    stale["registry_version"] = "stale"
    stale_path = tmp_path / f"{case['id']}_stale.json"
    stale_path.write_text(json.dumps(stale), encoding="utf-8")
    proc = _run("--judge", case["id"], "--result", str(stale_path))
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "NO TEETH" in proc.stdout


def _in_band(crit: dict) -> float:
    if crit["op"] == "le":
        return float(crit["threshold"]) / 2.0
    if crit["op"] == "ge":
        return float(crit["threshold"]) * 2.0
    return 0.5 * (float(crit["low"]) + float(crit["high"]))


def test_validation_has_teeth_against_a_corrupted_registry(tmp_path: Path) -> None:
    data = _load_registry()
    case = next(c for c in data["cases"] if (c.get("reference") or {}).get("anchor"))
    case["reference"]["anchor"]["value"] = float(case["reference"]["anchor"]["value"]) * 1.1
    path = _write_registry(tmp_path, data)
    proc = _run("--validate", "--registry", str(path))
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "drifted" in proc.stderr

    data = _load_registry()
    pending = next(c for c in data["cases"] if c.get("status") == "pending-code")
    pending.pop("blocked_by", None)
    path = _write_registry(tmp_path, data)
    proc = _run("--validate", "--registry", str(path))
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "blocked_by" in proc.stderr
