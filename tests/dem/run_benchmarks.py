"""Evidence runner for the DEM validation gates.

Role:
    Run every gate, print its check table and write one evidence report with
    the environment header (branch, commit, dirty flag, date, interpreter,
    Taichi version) plus a JSON payload. SKIP is reported, never hidden, and a
    FAIL is the only reason for a non-zero exit unless ``--strict`` asks for
    SKIP to fail too.
Callers:
    manual / integration runs; output lands in ``tests/docs/experiments/``
"""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from tests.dem import _cases, _gates


def _git(*args):
    try:
        done = subprocess.run(
            ["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
    except OSError:
        return "unknown"
    return done.stdout.strip() or "unknown"


def environment():
    try:
        import taichi as ti

        ti_version = ti.__version__
    except Exception:  # noqa: BLE001 - the header must survive a broken install
        ti_version = "unavailable"
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "branch": _git("branch", "--show-current"),
        "commit": _git("rev-parse", "--short", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "taichi": ti_version,
    }


def _plan(args, *, apply_only=True):
    chosen = [name.strip() for name in (args.only or "").split(",") if name.strip()]
    dims = (2, 3) if args.ndim == "both" else (int(args.ndim),)
    plan = [("harness", _gates.gate_harness, {})]
    for ndim in dims:
        plan += [
            ("freefall", _gates.gate_freefall, {"ndim": ndim}),
            ("null-coupler", _gates.gate_null_coupler, {"ndim": ndim}),
            ("restitution", _gates.gate_restitution, {"ndim": ndim, "e": 0.9}),
            ("restitution", _gates.gate_restitution, {"ndim": ndim, "e": 0.5}),
            ("coulomb", _gates.gate_coulomb, {"ndim": ndim}),
            ("coulomb-mu0", _gates.gate_coulomb_frictionless, {"ndim": ndim}),
            ("wall", _gates.gate_wall, {"ndim": ndim}),
            ("checkpoint", _gates.gate_checkpoint, {"ndim": ndim}),
        ]
        if ndim == 2:
            plan += [
                ("coupling", _gates.gate_coupling, {}),
                ("coupling-control", _gates.gate_coupling_control, {}),
                ("one-way", _gates.gate_one_way_non_reacting, {}),
            ]
    plan.append(("decoupling", _gates.gate_decoupling, {}))
    if not args.quick:
        for key in _cases.keys():
            plan.append((f"packing[{key}]", _gates.gate_packing, {"key": key}))
    if chosen and apply_only:
        plan = [row for row in plan if row[0] in chosen]
    return plan


def _summary_rows(reports):
    rows = []
    for report in reports:
        checks = report.get("checks") or []
        ok = sum(1 for chk in checks if chk["ok"])
        rows.append(
            {
                "gate": report["gate"],
                "ndim": report["ndim"],
                "status": report["status"],
                "n_particles": report.get("n_particles", 0),
                "checks": f"{ok}/{len(checks)}",
                "note": report.get("note", ""),
            }
        )
    return rows


def _render(env, rows, reports, planned):
    lines = ["# DEM validation evidence", ""]
    lines.append(f"- date: {env['date']}")
    lines.append(f"- branch: `{env['branch']}` at `{env['commit']}` (dirty={env['dirty']})")
    lines.append(f"- python: {env['python']} ({env['executable']})")
    lines.append(f"- taichi: {env['taichi']} on {env['platform']}")
    covered = len(rows)
    complete = covered == planned
    lines.append(
        f"- coverage: {covered}/{planned} gates" + (" (complete)" if complete else " (PARTIAL)")
    )
    failed = sum(1 for row in rows if row["status"] == "FAIL")
    skipped = sum(1 for row in rows if row["status"] == "SKIP")
    lines.append(f"- summary: {len(rows)} gates, {failed} FAIL, {skipped} SKIP")
    lines.append("")
    lines.append(
        "Status is `PASS` only when every check passed; `SKIP` means the DEM package or an API "
        "entry was missing and is never counted as green (R59)."
    )
    lines.append("")
    lines.append("| gate | ndim | status | n_particles | checks | note |")
    lines.append("|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| {row['gate']} | {row['ndim']} | {row['status']} | {row['n_particles']} | "
            f"{row['checks']} | {row['note']} |"
        )
    lines.append("")
    for report in reports:
        lines.append(f"## {report['gate']} (ndim={report['ndim']})")
        lines.append("")
        lines.append("```text")
        lines.append(_gates.format_report(report))
        lines.append("```")
        if report.get("adaptations"):
            lines.append("")
            lines.append(f"adaptations: {report['adaptations']}")
        lines.append("")
    return "\n".join(lines)


def _crash_report(label, gate_name, returncode, stderr_tail):
    """A gate that killed its own interpreter is a FAIL, never a verdict-less gap."""
    return {
        "gate": label,
        "ndim": 0,
        "status": "FAIL",
        "n_particles": 0,
        "checks": [
            {
                "name": "process_completed",
                "value": 0.0,
                "target": 1.0,
                "error": 1.0,
                "ok": False,
                "unit": "bool",
                "note": f"{gate_name} aborted with exit {returncode}",
            }
        ],
        "metrics": {"returncode": returncode, "stderr_tail": stderr_tail[-800:]},
        "adaptations": [],
        "note": f"process aborted (exit {returncode}); see stderr tail",
    }


def _run_isolated(spec, timeout=120.0):
    """Run one gate in its own interpreter so a Taichi abort cannot kill the run."""
    with tempfile.TemporaryDirectory() as tmp:
        emit = Path(tmp) / "report.json"
        argv = [
            sys.executable,
            "-m",
            "tests.dem.run_benchmarks",
            "--single",
            json.dumps(spec),
            "--emit",
            str(emit),
        ]
        try:
            done = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            report = _crash_report(spec["label"], spec["gate"], 124, "timeout")
            report["note"] = f"timed out after {timeout:.0f} s"
            report["metrics"]["stderr_tail"] = str(exc)[-800:]
            return report
        if done.returncode == 0 and emit.is_file():
            return json.loads(emit.read_text(encoding="utf-8"))
        return _crash_report(spec["label"], spec["gate"], done.returncode, done.stderr or "")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="", help="comma separated gate names")
    parser.add_argument("--ndim", default="both", choices=("2", "3", "both"))
    parser.add_argument("--quick", action="store_true", help="skip the slow packing gates")
    parser.add_argument("--strict", action="store_true", help="treat SKIP as a non-zero exit")
    parser.add_argument("--isolate", action="store_true", help="run every gate in its own process")
    parser.add_argument("--gate-timeout", type=float, default=120.0, help="per-gate budget in isolate mode")
    parser.add_argument("--single", default="", help="internal: run one gate spec (JSON) and emit")
    parser.add_argument("--emit", default="", help="internal: report destination for --single")
    parser.add_argument("--out", default="", help="markdown evidence path")
    parser.add_argument("--json", default="", help="JSON evidence path")
    args = parser.parse_args(argv)

    env = environment()

    if args.single:
        spec = json.loads(args.single)
        gate = getattr(_gates, spec["gate"])
        report = gate(**spec.get("kwargs", {}))
        text = json.dumps(report, indent=2, sort_keys=True)
        if args.emit:
            Path(args.emit).write_text(text + "\n", encoding="utf-8", newline="\n")
        print(_gates.format_report(report))
        return 0

    reports = []
    plan = _plan(args)
    planned = len(_plan(args, apply_only=False))
    for name, gate, kwargs in plan:
        print(f"\n=== {name} {kwargs} ===")
        if args.isolate:
            report = _run_isolated(
                {"label": name, "gate": gate.__name__, "kwargs": kwargs}, timeout=args.gate_timeout
            )
        else:
            report = gate(**kwargs)
        print(_gates.format_report(report))
        reports.append(report)

    rows = _summary_rows(reports)
    stamp = datetime.now().strftime("%Y-%m-%d")
    out = Path(args.out or f"tests/docs/experiments/dem_validation_benchmarks_{stamp}.md")
    payload = Path(args.json or out.with_suffix(".json"))
    text = _render(env, rows, reports, planned)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8", newline="\n")
    payload.write_text(
        json.dumps(
            {
                "environment": env,
                "coverage": {
                    "covered": len(rows),
                    "planned": planned,
                    "complete": len(rows) == planned,
                },
                "rows": rows,
                "reports": reports,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"\nwrote {out}\nwrote {payload}")

    failed = [row for row in rows if row["status"] == "FAIL"]
    skipped = [row for row in rows if row["status"] == "SKIP"]
    tag = "complete" if len(rows) == planned else "PARTIAL"
    print(f"coverage: {len(rows)}/{planned} gates ({tag})")
    print(f"summary: {len(rows)} gates, {len(failed)} FAIL, {len(skipped)} SKIP")
    if failed:
        return 1
    if skipped and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
