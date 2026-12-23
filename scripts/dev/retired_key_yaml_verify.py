#!/usr/bin/env python3
"""Verify the retired-key YAML surgery: no keys left, YAML still parses, rest intact.

WHAT IT PROVES
--------------
For every YAML file changed by ``retired_key_yaml_surgery.py`` (tracked files:
``git diff <base> -- '*.yaml' '*.yml'``; plus untracked corpus files):

1. no line still has ``flowFormat`` / ``scalarStreamMode`` as a mapping key
   (line scan with the same block-stack logic the surgery used);
2. ruamel round-trip (``typ="rt"``) still parses the file;
3. structural equality: the ``<base>`` blob with those keys removed recursively
   parses to the *same* document as the current working tree -- i.e. the edit
   deleted only those keys and changed no other value, list or mapping;
4. any remaining token mention (comment/prose) is listed for review.

``<base>`` must be the pre-change tree (default ``HEAD``).  When the change is a
commit already, pass ``--base <parent-sha>``.  Untracked files have no baseline
blob; with ``--baseline-dir <dir>`` the script looks for a copy named by
``rel path with '/' replaced by '__'`` (that is how the 2026-11 run backed up
the 13 gitignored local configs); otherwise they get the parse + key-line legs
only.

HOW TO RE-RUN
-------------
    .venv\\Scripts\\python.exe scripts/dev/retired_key_yaml_verify.py --base HEAD
    .venv\\Scripts\\python.exe scripts/dev/retired_key_yaml_verify.py \\
        --base <pre-change-sha> --baseline-dir <dir with untracked originals> --out report.json

Exit code is 0 only when parse problems, structural mismatches and remaining key
lines are all zero.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCOPES = ["configs", "benchmarks", "data", "tests/docs", "scripts", "examples"]
KEY_NAMES = ("flowFormat", "scalarStreamMode")
TOKENS = KEY_NAMES
SKIP_SEGMENTS = {".git", ".venv", "_tmp", "__pycache__", "node_modules"}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retired_key_yaml_surgery import analyse_lines  # noqa: E402


def run_git(root, *args, text=False):
    out = subprocess.run(["git", *args], capture_output=True, cwd=root)
    if out.returncode != 0:
        return None
    return out.stdout.decode("utf-8") if text else out.stdout


def load_document(raw, label, problems):
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        problems.append(f"{label}: utf-8 decode error: {exc}")
        return None
    try:
        return YAML(typ="rt").load(text)
    except Exception as exc:  # noqa: BLE001 - any ruamel failure is a parse problem
        problems.append(f"{label}: ruamel parse error: {type(exc).__name__}: {exc}")
        return None


def plain(node):
    if isinstance(node, Mapping):
        return {str(k): plain(v) for k, v in node.items()}
    if isinstance(node, list):
        return [plain(v) for v in node]
    if isinstance(node, (str, int, float, bool)) or node is None:
        return node
    return repr(node)


def drop_keys(node):
    if isinstance(node, dict):
        return {k: drop_keys(v) for k, v in node.items() if k not in KEY_NAMES}
    if isinstance(node, list):
        return [drop_keys(v) for v in node]
    return node


def in_scopes(rel, scopes):
    return any(rel == s or rel.startswith(s + "/") for s in scopes)


def scoped_yaml_files(root, scopes):
    for scope in scopes:
        base = root / scope
        if not base.is_dir():
            continue
        for pat in ("*.yaml", "*.yml"):
            for p in sorted(base.rglob(pat)):
                rel = p.relative_to(root).as_posix()
                if any(seg in SKIP_SEGMENTS for seg in p.relative_to(root).parts):
                    continue
                yield rel, p


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="HEAD",
                    help="pre-change tree (commit/ref) to compare against; default HEAD")
    ap.add_argument("--scopes", default=",".join(DEFAULT_SCOPES))
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--baseline-dir", default=None,
                    help="dir holding byte copies of untracked originals "
                         "(name = rel with '/'->'__')")
    ap.add_argument("--include-ignored", action="store_true",
                    help="also discover gitignored corpus YAML (local configs such as "
                         "configs/my_case.yaml are loaded by `make run`)")
    ap.add_argument("--out", default=None, help="JSON report path (utf-8)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    scopes = [s for s in args.scopes.split(",") if s]
    base = args.base

    untracked = set()
    std = [] if args.include_ignored else ["--exclude-standard"]
    listing = run_git(root, "ls-files", "--others", *std,
                      "--", "*.yaml", "*.yml", text=True) or ""
    for rel in listing.splitlines():
        if in_scopes(rel, scopes):
            untracked.add(rel)

    changed = run_git(root, "diff", "--name-only", base, "--", "*.yaml", "*.yml",
                      text=True) or ""
    changed_tracked = [r for r in changed.splitlines() if r and in_scopes(r, scopes)]
    changed_untracked = set()
    for rel in untracked:
        baseline = (Path(args.baseline_dir) / rel.replace("/", "__")
                    if args.baseline_dir else None)
        if baseline is not None and baseline.is_file():
            changed_untracked.add(rel)
        elif _has_token(root, rel):
            changed_untracked.add(rel)
    changed_files = sorted(set(changed_tracked) | changed_untracked)

    problems, mismatches, parsed = [], [], 0
    parse_only = []
    for rel in changed_files:
        cur_raw = (root / rel).read_bytes()
        cur = load_document(cur_raw, rel, problems)
        if cur is None:
            continue
        parsed += 1
        orig_raw = run_git(root, "show", f"{base}:{rel}")
        if orig_raw is None and args.baseline_dir:
            candidate = Path(args.baseline_dir) / rel.replace("/", "__")
            orig_raw = candidate.read_bytes() if candidate.is_file() else None
        if orig_raw is None:
            parse_only.append(rel)
            continue
        orig = load_document(orig_raw, rel + " (base)", problems)
        if orig is None:
            continue
        if drop_keys(plain(orig)) != plain(cur):
            mismatches.append(rel)

    # whole-corpus scan: remaining mapping-key lines + leftover token mentions
    key_lines, leftovers = [], []
    for rel, p in scoped_yaml_files(root, scopes):
        raw = p.read_bytes()
        if b"flowFormat" not in raw and b"scalarStreamMode" not in raw:
            continue
        text = raw.decode("utf-8", "replace")
        for f in analyse_lines(text.split("\n")):
            if f["kind"] == "key":
                key_lines.append({"file": rel, "line_no": f["line_no"],
                                  "key": f["key"], "raw": f["raw"]})
        for i, line in enumerate(text.split("\n"), 1):
            if any(tok in line for tok in TOKENS):
                leftovers.append({"file": rel, "line_no": i,
                                  "is_comment": line.lstrip().startswith("#"),
                                  "raw": line.rstrip("\r")})

    report = {
        "base": base,
        "changed_files": changed_files,
        "untracked_in_changed": sorted(set(changed_files) & untracked),
        "parsed": parsed,
        "parse_only_no_baseline": parse_only,
        "parse_problems": problems,
        "structural_mismatches": mismatches,
        "remaining_key_lines": key_lines,
        "leftover_token_mentions": leftovers,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")

    print(f"base={base}")
    print(f"changed_files={len(changed_files)} "
          f"(untracked={len(report['untracked_in_changed'])}) parsed={parsed} "
          f"parse_only_no_baseline={len(parse_only)}")
    print(f"parse_problems={len(problems)} structural_mismatches={len(mismatches)} "
          f"remaining_key_lines={len(key_lines)} leftover_token_mentions={len(leftovers)}")
    for item in problems[:20]:
        print("PROBLEM", item)
    for item in mismatches[:20]:
        print("MISMATCH", item)
    for item in key_lines[:20]:
        print("KEYLINE", item["file"], item["line_no"], item["key"], repr(item["raw"][:120]))
    for item in leftovers[:40]:
        print("LEFT", item["file"], item["line_no"],
              "comment" if item["is_comment"] else "NONCOMMENT",
              repr(item["raw"][:120]))
    ok = not problems and not mismatches and not key_lines
    print("VERDICT", "OK" if ok else "FAIL")
    return 0 if ok else 1


def _has_token(root, rel):
    raw = (root / rel).read_bytes()
    return any(tok.encode() in raw for tok in TOKENS)


if __name__ == "__main__":
    sys.exit(main())
