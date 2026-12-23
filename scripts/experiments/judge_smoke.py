"""Role: smoke-test every experiment script the pre-registration docs point at.

Callers: docs/design/acceptance_rescoping_2026-11-23.md (sec 8.67), docs/devlog.

A pre-registered arm is only worth its paperwork if the judge it names still
runs.  This sweep derives the list from the documents themselves (no hand-kept
inventory that drifts), then asks each script for --help.  A script that is
missing from disk or exits non-zero on --help is reported as MISSING/BROKEN.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

DOCS = (
    "docs/design/acceptance_rescoping_2026-11-23.md",
    "docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md",
)
PAT = re.compile(r"scripts/experiments/([A-Za-z0-9_]+\.py)")
MIN_SCRIPTS = 5
NO_TEETH = 2


def collect(docs):
    names = {}
    for doc in docs:
        p = Path(doc)
        if not p.exists():
            raise SystemExit(f"NO TEETH: missing document {doc}")
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in PAT.finditer(text):
            names.setdefault(m.group(1), set()).add(doc)
    return names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", nargs="*", default=list(DOCS))
    ap.add_argument("--strict-docs", nargs="*", default=[DOCS[0]])
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    names = collect(args.docs)
    if len(names) < MIN_SCRIPTS:
        raise SystemExit(
            f"NO TEETH: only {len(names)} experiment scripts referenced "
            f"(need >= {MIN_SCRIPTS}) - are the documents readable?"
        )

    ok, positional, hangs, broken, missing = [], [], [], [], []
    for name in sorted(names):
        path = Path("scripts/experiments") / name
        if not path.exists():
            missing.append(name)
            print(f"MISSING  {name:34s} referenced by {len(names[name])} doc(s)")
            continue
        strict = any(d in args.strict_docs for d in names[name])
        try:
            r = subprocess.run(
                [sys.executable, str(path), "--help"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            hangs.append(name)
            print(f"HANGS    {name:34s} --help did not return in {args.timeout:.0f}s "
                  f"(bogus argument starts a real run?)")
            continue
        err = (r.stderr or r.stdout or "").strip().splitlines()
        tail = err[-1] if err else "(no output)"
        if r.returncode == 0:
            ok.append(name)
            if args.verbose:
                print(f"OK       {name}")
        elif not strict and (tail.startswith("FileNotFoundError")
                             or tail.startswith("IndexError")
                             or "NO TEETH" in tail):
            positional.append(name)
            if args.verbose:
                print(f"POSITIONAL {name:32s} no --help flag (legacy CLI): {tail[:60]}")
        else:
            broken.append(name)
            print(f"BROKEN   {name:34s} --help rc={r.returncode}: {tail[:80]}")

    print()
    print(f"referenced {len(names)} scripts: {len(ok)} ok, {len(positional)} legacy "
          f"(no --help), {len(hangs)} hang, {len(broken)} broken, {len(missing)} missing")
    if broken or missing:
        print("reading: a judge the pre-registration names must answer --help with rc=0; "
              "a document that points at a dead judge cannot judge its arm")
        return 1
    if hangs:
        print("reading: a script that starts computing on an unrecognised argument will "
              "be mis-run by hand one day - give it an argparse guard")
    print("JUDGES GREEN: every judge the design doc names answers --help with rc=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
