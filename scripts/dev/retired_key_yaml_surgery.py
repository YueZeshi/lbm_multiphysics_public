#!/usr/bin/env python3
"""Text surgery: drop the retired YAML keys ``flowFormat`` / ``scalarStreamMode``.

WHY THIS EXISTS
---------------
``basic.flowFormat`` and ``basic.scalarStreamMode`` were deleted from the solver
schema (R40): ax has exactly one flow format (strict transformed Guo 2009) and
one scalar stream closure (mode 20).  Both keys are gone from the loader, so any
config still carrying them is unloadable (R16: unknown key = loud failure).
This tool removed them from the shipped corpus (configs/, benchmarks/, data/,
tests/docs/, scripts/, examples/) in one pass.

WHAT IT DELETES
---------------
* any line whose YAML *mapping key* is exactly ``flowFormat`` or
  ``scalarStreamMode`` -- any indentation, quoted or plain, also as a
  ``- key: value`` sequence item;
* standalone comment lines of the form ``# flowFormat: ...`` /
  ``# basic.scalarStreamMode: ...`` when they sit inside a ``basic:`` block
  (they document only the deleted key).

It does NOT touch other keys, ordering, quoting or unrelated comments, and it
never round-trips YAML (R50): the file is read as utf-8, split on LF, filtered,
and written back, so every retained line is byte-identical (CRLF and BOM are
preserved as found).

HOW TO RE-RUN
-------------
    .venv\\Scripts\\python.exe scripts/dev/retired_key_yaml_surgery.py --out report.json
    .venv\\Scripts\\python.exe scripts/dev/retired_key_yaml_surgery.py --apply --out report.json

Survey mode (default) only writes the JSON report; ``--apply`` rewrites files.
Proof that nothing else changed comes from ``git diff --numstat`` (additions
must stay 0) and from ``scripts/dev/retired_key_yaml_verify.py`` (reparse +
structural equality against the pre-change tree).

NOTE: comment/prose mentions that are *not* of the strict ``key: value`` form
(e.g. a header bullet that says this key is mandatory, or a sentence explaining
the format choice) are not matched here.  In the 2026-11 change those residual
mentions were removed by hand and are gated by the "leftover token" leg of the
verify script; do not re-add text that advertises the dead keys (R52: a comment
must not speak for a retired contract).
"""

import argparse
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCOPES = ["configs", "benchmarks", "data", "tests/docs", "scripts", "examples"]
KEY_NAMES = ("flowFormat", "scalarStreamMode")
KEY_ALT = "|".join(KEY_NAMES)
QUOTED = "|".join(f'{q}{k}{q}' for k in KEY_NAMES for q in ("'", '"'))

KEY_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<seq>-[ \t]+)?"
    r"(?P<key>" + QUOTED + "|" + KEY_ALT + r")[ \t]*:"
)
COMMENT_RE = re.compile(
    r"^[ \t]*#[ \t]*(?:basic\.)?(?:" + KEY_ALT + r")[ \t]*:"
)
MAP_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<seq>-[ \t]+)?"
    r"(?P<key>[A-Za-z0-9_./-]+|\"[^\"]+\"|'[^']+')[ \t]*:(?P<rest>.*)$"
)
BLOCK_SCALAR_RE = re.compile(r"^[ \t]*[|>][-+]?[0-9]?[ \t]*(?:#.*)?$")
SKIP_SEGMENTS = {".git", ".venv", "_tmp", "__pycache__", "node_modules"}


def iter_yaml_files(root: Path, scopes):
    seen = set()
    for scope in scopes:
        base = root / scope
        if not base.is_dir():
            continue
        for pat in ("*.yaml", "*.yml"):
            for p in base.rglob(pat):
                parts = p.relative_to(root).parts
                if any(seg in SKIP_SEGMENTS for seg in parts):
                    continue
                if p not in seen:
                    seen.add(p)
                    yield p


def analyse_lines(lines):
    """Classify every line: which mapping keys and which key-only comments exist.

    ``lines`` is text split on ``\\n`` (elements may carry a trailing ``\\r``).
    Returns dicts with ``kind`` in {``key``, ``comment``} plus the parent key
    stack, so the caller can tell whether a finding is inside a ``basic:`` block.
    """
    stack = []  # list of (indent, key)
    block_indent = None  # indent of a block-scalar header, None outside
    findings = []
    for idx, raw in enumerate(lines):
        line = raw[:-1] if raw.endswith("\r") else raw
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" \t"))
        if block_indent is not None:
            if stripped == "" or indent > block_indent:
                continue
            block_indent = None
        if stripped == "" or line.lstrip().startswith("#"):
            m = COMMENT_RE.match(line)
            if m:
                parent = [k for _, k in stack]
                findings.append({
                    "kind": "comment", "line_no": idx + 1, "raw": line,
                    "parent": parent, "in_basic": "basic" in parent,
                })
            continue
        m = KEY_RE.match(line)
        if m:
            seq = m.group("seq")
            eff_indent = indent + (len(seq) if seq else 0)
            while stack and stack[-1][0] >= eff_indent:
                stack.pop()
            parent = [k for _, k in stack]
            key = m.group("key").strip("'\"")
            findings.append({
                "kind": "key", "line_no": idx + 1, "raw": line, "key": key,
                "parent": parent, "in_basic": "basic" in parent,
                "inline": bool(seq),
            })
            rest = line[m.end():]
            if BLOCK_SCALAR_RE.match(rest) or BLOCK_SCALAR_RE.match(rest.strip()) \
                    or rest.strip() in ("|", ">", "|-", ">-"):
                block_indent = eff_indent
            continue
        m = MAP_LINE_RE.match(line)
        if not m:
            continue
        seq = m.group("seq")
        eff_indent = indent + (len(seq) if seq else 0)
        while stack and stack[-1][0] >= eff_indent:
            stack.pop()
        key = m.group("key").strip("'\"")
        if key in KEY_NAMES:
            findings.append({
                "kind": "key", "line_no": idx + 1, "raw": line, "key": key,
                "parent": [k for _, k in stack],
                "in_basic": "basic" in [k for _, k in stack],
                "inline": bool(seq),
            })
            rest = m.group("rest")
            if BLOCK_SCALAR_RE.match(rest):
                block_indent = eff_indent
            continue
        stack.append((eff_indent, key))
        if BLOCK_SCALAR_RE.match(m.group("rest")):
            block_indent = eff_indent
    return findings


def walk_keys(node, path=()):
    if isinstance(node, Mapping):
        for k, v in node.items():
            if isinstance(k, str) and k in KEY_NAMES:
                yield path + (k,)
            yield from walk_keys(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk_keys(v, path + (i,))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true",
                    help="rewrite files (default: survey only)")
    ap.add_argument("--only", default=None,
                    help="comma-separated repo-relative paths to restrict to")
    ap.add_argument("--scopes", default=",".join(DEFAULT_SCOPES),
                    help="comma-separated corpus roots (default: %(default)s)")
    ap.add_argument("--root", default=str(ROOT), help="repo root (default: %(default)s)")
    ap.add_argument("--out", default=None, help="JSON report path (utf-8)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    only = set(args.only.split(",")) if args.only else None
    scopes = [s for s in args.scopes.split(",") if s]
    report = {
        "files_scanned": 0, "files_with_hits": 0, "files_changed": 0,
        "key_lines": {k: 0 for k in KEY_NAMES},
        "key_files": {k: 0 for k in KEY_NAMES},
        "comment_deleted": 0, "comment_left_outside_basic": [],
        "non_basic_key": [], "decode_errors": [], "bom_files": [], "crlf_files": [],
        "apply_errors": [], "changes": {},
    }

    for p in iter_yaml_files(root, scopes):
        rel = p.relative_to(root).as_posix()
        if only is not None and rel not in only:
            continue
        data = p.read_bytes()
        if b"flowFormat" not in data and b"scalarStreamMode" not in data:
            continue
        report["files_scanned"] += 1
        bom = data.startswith(b"\xef\xbb\xbf")
        body = data[3:] if bom else data
        if bom:
            report["bom_files"].append(rel)
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            report["decode_errors"].append(f"{rel}: {exc}")
            continue
        lines = text.split("\n")
        findings = analyse_lines(lines)
        if not findings:
            continue
        report["files_with_hits"] += 1

        drop = set()
        file_rec = {"key_deleted": [], "comment_deleted": [], "comment_left": [],
                    "crlf": b"\r\n" in data}
        if file_rec["crlf"]:
            report["crlf_files"].append(rel)
        keys_seen = set()
        for f in findings:
            if f["kind"] == "key":
                drop.add(f["line_no"])
                file_rec["key_deleted"].append(
                    {"line_no": f["line_no"], "key": f["key"], "raw": f["raw"],
                     "in_basic": f["in_basic"], "parent": f["parent"],
                     "inline": f["inline"]})
                report["key_lines"][f["key"]] += 1
                keys_seen.add(f["key"])
                if not f["in_basic"]:
                    report["non_basic_key"].append(
                        {"file": rel, "line_no": f["line_no"], "key": f["key"],
                         "parent": f["parent"], "raw": f["raw"]})
            elif f["in_basic"]:
                drop.add(f["line_no"])
                file_rec["comment_deleted"].append(
                    {"line_no": f["line_no"], "raw": f["raw"]})
                report["comment_deleted"] += 1
            else:
                file_rec["comment_left"].append(
                    {"line_no": f["line_no"], "raw": f["raw"]})
                report["comment_left_outside_basic"].append(
                    {"file": rel, "line_no": f["line_no"], "raw": f["raw"]})
        for k in keys_seen:
            report["key_files"][k] += 1

        if not drop:
            continue
        new_text = "\n".join(ln for i, ln in enumerate(lines, 1) if i not in drop)
        report["changes"][rel] = file_rec
        report["files_changed"] += 1
        if args.apply:
            out = (b"\xef\xbb\xbf" if bom else b"") + new_text.encode("utf-8")
            if out == data:
                report["apply_errors"].append(f"{rel}: no-op write")
                continue
            p.write_bytes(out)
            file_rec["written"] = True

    payload = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print("files_scanned:", report["files_scanned"])
    print("files_with_hits:", report["files_with_hits"],
          "files_changed:", report["files_changed"])
    print("key_lines:", report["key_lines"], "key_files:", report["key_files"])
    print("comment_deleted:", report["comment_deleted"],
          "comment_outside_basic:", len(report["comment_left_outside_basic"]),
          "non_basic_key:", len(report["non_basic_key"]))
    print("decode_errors:", len(report["decode_errors"]),
          "apply_errors:", len(report["apply_errors"]),
          "crlf_files:", len(report["crlf_files"]))
    ok = not report["decode_errors"] and not report["apply_errors"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
