#!/usr/bin/env python3
"""Gate: comment/docstring anchors that tests assert on must survive edits.

Dozens of tests in this repo read ``src/**/*.py`` as TEXT and assert that a
phrase is present (``assert 'X' in src_text``). Those phrases are often the
prose of a comment or docstring, not code -- so a comment cleanup can turn a
test red without touching a single executable line.

This gate freezes the anchor set: extract every string constant tests compare
against a source-text variable, keep only the ones that are NOT recoverable
from code (i.e. the phrase lives in a comment/docstring and nowhere in code),
and check each still occurs after an edit.

Usage:
    python scripts/dev/check_comment_anchors.py              # check
    python scripts/dev/check_comment_anchors.py --update     # re-freeze

Exit codes: 0 anchors intact, 1 anchor lost, 2 nothing scanned.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "scripts" / "dev" / "comment_anchors.json"
SRC_GLOB = "src/**/*.py"

# A phrase that also occurs in executable code cannot be killed by deleting
# comments, so it is useless as a gate and is dropped as noise.
NOISE = {
    "return", "raise ValueError", "ti.f32", "streaming_model", "porous_R",
    "OMEGA_BGK_MAX", "solid[", "rho_lattice", "STREAMING_MODEL.AB",
    "syngas", "capacityReference", "_p_capacity_ref", "instantaneous",
    "diffusivityDensity", "variableSoundSpeed", "fluidCapacityVolumetric",
    "porousMedia", "collision_model is None", "streaming_model is not None",
}


def source_files():
    return sorted(ROOT.glob(SRC_GLOB))


def classify(path: Path):
    """Split a file's lines into (doc_line_numbers, comment_line_numbers)."""
    src = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = src.splitlines()
    doc = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef)):
                if node.body and isinstance(node.body[0], ast.Expr) \
                        and isinstance(node.body[0].value, ast.Constant) \
                        and isinstance(node.body[0].value.value, str):
                    b = node.body[0]
                    doc.update(range(b.lineno, b.end_lineno + 1))
    comment = {i for i, ln in enumerate(lines, 1) if ln.strip().startswith("#")}
    return lines, doc, comment


def load_src_index():
    """path -> (lines, doc_lines, comment_lines, all_text)."""
    index = {}
    for p in source_files():
        lines, doc, comment = classify(p)
        index[p.as_posix()] = (lines, doc, comment, "\n".join(lines))
    return index


def test_anchors():
    """Every string constant tests compare against a source-text variable."""
    out = set()
    for tp in sorted(ROOT.glob("tests/**/*.py")):
        try:
            tree = ast.parse(tp.read_text(encoding="utf-8-sig", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 \
                    and isinstance(node.ops[0], ast.In):
                pairs = ((node.comparators[0], node.left), (node.left, node.comparators[0]))
                for a, b in pairs:
                    if not (isinstance(a, ast.Constant) and isinstance(a.value, str)):
                        continue
                    if len(a.value) < 6:
                        continue
                    name = ""
                    if isinstance(b, ast.Name):
                        name = b.id
                    elif isinstance(b, ast.Attribute):
                        name = b.attr
                    elif isinstance(b, ast.Subscript):
                        name = ast.unparse(b)
                    if any(k in name.lower() for k in
                           ("src", "text", "code", "loader", "source", "content", "body")):
                        out.add(a.value)
            if isinstance(node, ast.Call):
                f = node.func
                nm = f.attr if isinstance(f, ast.Attribute) else (
                    f.id if isinstance(f, ast.Name) else "")
                if nm in ("assertIn", "assertNotIn") and node.args:
                    a = node.args[0]
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) \
                            and len(a.value) >= 6:
                        out.add(a.value)
    return out


def freeze(index):
    """Anchors whose every occurrence is in a comment or docstring."""
    anchors = test_anchors() - NOISE
    kept = {}
    for a in sorted(anchors):
        spots = []
        for rel, (lines, doc, comment, _all) in index.items():
            for i, ln in enumerate(lines, 1):
                if a in ln:
                    spots.append((rel, i, "doc" if i in doc else
                                  ("comment" if i in comment else "code")))
        if not spots:
            continue  # not in src at all (asserts on docs/configs) -> not ours
        if any(s[2] == "code" for s in spots):
            continue  # survives any comment edit -> noise
        kept[a] = spots
    return kept


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="re-freeze the baseline")
    args = parser.parse_args(argv)

    index = load_src_index()
    if not index:
        print("NO TEETH: no source files scanned")
        return 2

    if args.update:
        kept = freeze(index)
        BASELINE.write_text(
            json.dumps(kept, ensure_ascii=False, indent=1, sort_keys=True),
            encoding="utf-8", newline="\n")
        print("baseline written: %d anchor(s) -> %s" % (len(kept), BASELINE))
        for a, spots in kept.items():
            print("  %-60s %s:%d [%s] x%d" % (a[:58], spots[0][0], spots[0][1],
                                               spots[0][2], len(spots)))
        return 0

    if not BASELINE.is_file():
        print("NO TEETH: baseline missing; run with --update first")
        return 2
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    lost = []
    for a, spots in sorted(baseline.items()):
        blobs = [index[rel][3] for rel in {s[0] for s in spots} if rel in index]
        if not any(a in b for b in blobs):
            lost.append((a, spots))
    print("anchors checked: %d" % len(baseline))
    if lost:
        for a, spots in lost:
            print("LOST %-58s was at %s:%d" % (a[:58], spots[0][0], spots[0][1]))
        print("LOST ANCHORS: %d" % len(lost))
        return 1
    print("OK: every comment/docstring anchor still present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
