"""Audit that evidence JSONs referenced by a dated devlog exist and parse.

R87 (``ran but the verdict was not left`` == ``did not run``) applied at scale:
a devlog note citing a JSON that is unparseable, or a file that exists but is
an empty stub, is a broken evidence chain. Forward references to pending
outputs (a queued job's not-yet-written JSON) are reported separately as
``missing``, not as broken — they are honest TODOs, not lost results.

stdlib only; read-only. Exit 2 with NO TEETH if the devlog is missing or the
scan finds zero references (so it cannot rule "integrity OK" on an empty
corpus).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DEVLOG = REPO / "docs/devlog/2026-12/2026-12-06.md"
REF_RE = re.compile(r"(tests/docs/experiments/[A-Za-z0-9_./-]+\.json)")


def audit(devlog: pathlib.Path) -> dict:
    if not devlog.exists():
        return {"kind": "evidence_integrity_audit", "devlog": str(devlog),
                "refs_found": 0, "missing": [], "broken": [], "rows": [],
                "verdict": "NO_TEETH", "note": "devlog not found"}
    text = devlog.read_text(encoding="utf-8")
    refs = sorted(set(REF_RE.findall(text.replace("\\", "/"))))
    rows, missing, broken = [], [], []
    for ref in refs:
        p = REPO / ref
        row = {"ref": ref, "exists": p.exists()}
        if not p.exists():
            missing.append(ref)
            rows.append(row)
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - report any parse failure
            row.update(parses=False, error=f"{type(exc).__name__}: {exc}")
            broken.append(ref)
            rows.append(row)
            continue
        # A substantive payload: an explicit verdict/result/checks/measurements
        # key, any of several domain keys, or simply a non-trivial object.
        payload_keys = {"verdict", "result", "checks", "measurements",
                        "census", "verification", "measured", "rows",
                        "arms", "per_case", "arms", "provenance"}
        substantive = (isinstance(data, dict)
                       and (bool(payload_keys & set(data)) or len(data) >= 4))
        row.update(parses=True, substantive=bool(substantive),
                   keys=len(data) if isinstance(data, dict) else None)
        if not substantive:
            broken.append(ref)
        rows.append(row)
    verdict = ("NO_TEETH" if not refs else
               "BROKEN_CHAIN" if broken else "OK")
    return {
        "kind": "evidence_integrity_audit",
        "devlog": str(devlog.relative_to(REPO)) if devlog.is_relative_to(REPO) else str(devlog),
        "refs_found": len(refs),
        "missing": missing,
        "broken": broken,
        "rows": rows,
        "verdict": verdict,
        "note": ("missing = forward reference to a pending output (e.g. a queued job); "
                 "broken = exists but unparseable or empty stub."),
    }


DEVLOG_ROOT = REPO / "docs/devlog"
INDEX_NAMES = {"INDEX.md", "README.md"}


def audit_all(root: pathlib.Path | None = None) -> dict:
    """Sweep every dated devlog, aggregating the per-file evidence audits.

    A file with zero canonical refs contributes nothing (it is not itself a
    NO TEETH: many devlogs cite evidence by bare filename or a directory).
    The aggregate is NO TEETH only if the whole corpus yields zero refs — so
    a too-narrow citation regex cannot silently pass.
    """
    root = pathlib.Path(root) if root is not None else DEVLOG_ROOT
    per_file, broken_all, missing_all = [], [], []
    total_refs = 0
    for f in sorted(root.rglob("*.md")):
        if f.name in INDEX_NAMES:
            continue
        r = audit(f)
        if not r["refs_found"]:
            continue
        total_refs += r["refs_found"]
        per_file.append({"devlog": r["devlog"], "refs": r["refs_found"],
                         "missing": r["missing"], "broken": r["broken"]})
        broken_all.extend(f"{r['devlog']}:{x}" for x in r["broken"])
        missing_all.extend(f"{r['devlog']}:{x}" for x in r["missing"])
    verdict = ("NO_TEETH" if not total_refs else
               "BROKEN_CHAIN" if broken_all else "OK")
    return {
        "kind": "evidence_integrity_audit_all",
        "root": str(root.relative_to(REPO)) if root.is_relative_to(REPO) else str(root),
        "devlogs_with_refs": len(per_file),
        "total_refs": total_refs,
        "missing": missing_all,
        "broken": broken_all,
        "per_file": per_file,
        "verdict": verdict,
        "note": ("only canonical 'tests/docs/experiments/*.json' inline refs are "
                 "scanned; bare filenames/directory citations are out of scope."),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devlog", default=str(DEFAULT_DEVLOG))
    ap.add_argument("--all", action="store_true",
                    help="sweep every dated devlog instead of a single file")
    ap.add_argument("--out")
    a = ap.parse_args()
    report = audit_all() if a.all else audit(pathlib.Path(a.devlog))
    if a.out:
        pathlib.Path(a.out).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.all:
        print(f"devlogs_with_refs={report['devlogs_with_refs']} "
              f"total_refs={report['total_refs']} missing={len(report['missing'])} "
              f"broken={len(report['broken'])} verdict={report['verdict']}")
    else:
        print(f"refs={report['refs_found']} missing={len(report['missing'])} "
              f"broken={len(report['broken'])} verdict={report['verdict']}")
    if report["verdict"] == "NO_TEETH":
        return 2
    return 1 if report["broken"] else 0


if __name__ == "__main__":
    sys.exit(main())
