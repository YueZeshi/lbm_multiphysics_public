"""module_role_header_audit.py — A2 evidence gate for the Role:/Callers: headers.

Two mechanical falsification checks over the header block that A2 wrote into
every LBM_ax / LBM2D / LBM3D module docstring:

  (1) ghost identifier — any code-looking name the header points at must exist
      in the live tree. A header that names `ChemicalManager` after that class
      was removed is a proven-false sentence, which is the exact defect class A2
      exists to remove.
  (2) role-vs-members — every symbol the header claims the module "owns" has to
      be a top-level symbol of that file.

The live set is built from the AST of src/ only (def/class names, Name,
Attribute, arg, import alias, keyword) PLUS module stems and package dir names,
because prose refers to other modules by stem and an AST walk never yields a
stem. It is never built from raw source text: the docstrings under test would
put every ghost in the live set and the gate would be vacuously green.

Scanning is restricted to the Role:/Callers: block, not the whole docstring.
Older maths prose (symbols like `G_i`, `F_cyl` from the pre-strict derivation
that A2 deliberately did not rewrite) is out of scope for this gate -- the
header is what a reader trusts, so the header alone is held to it.

Usage (repo root):
    .venv/Scripts/python.exe scripts/experiments/module_role_header_audit.py
    .venv/Scripts/python.exe scripts/experiments/module_role_header_audit.py --self-test

AST-only: no Taichi, no JIT, no field allocation.
"""
from __future__ import annotations

import ast
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ["LBM_ax", "LBM2D", "LBM3D"]
# Physical separation (2026-12-01): DEM is now a top-level package, sibling of
# LBM. Its modules carry the same Role:/Callers: headers and join the audit.
EXTRA_PACKAGES = [ROOT / "src" / "DEM"]
ROLE_MARK = "Role:"
CALLERS_MARK = "Callers:"

TOKEN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
# prose is mostly English; only tokens carrying code shape are candidates
CODE_SHAPE = re.compile(r"(_[a-z]|[A-Z][a-z].*[A-Z])")
# `set_*`, `F_cyl_*`, `step_flow_point_*` = intentional wildcards in prose
WILDCARD = re.compile(r"\s*\*")


def read(path: Path) -> str:
    # newline='' keeps the tree's mixed CRLF/LF intact for ast.parse
    return io.open(path, encoding="utf-8", newline="").read()


def module_files() -> list[Path]:
    out = []
    for layer in LAYERS:
        d = ROOT / "src" / "LBM" / layer
        out.extend(sorted(p for p in d.glob("*.py") if "__pycache__" not in p.parts))
    for d in EXTRA_PACKAGES:
        out.extend(sorted(p for p in d.glob("*.py") if "__pycache__" not in p.parts))
    return out


def py_files(base: Path) -> list[Path]:
    return sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


def parse(path: Path) -> ast.Module:
    return ast.parse(read(path), filename=str(path))


def role_block(doc: str) -> str:
    """Text from the `Role:` line through the end of the `Callers:` block."""
    lines = doc.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == ROLE_MARK)
    except StopIteration:
        return ""
    body = [lines[start]]
    seen_callers = False
    for line in lines[start + 1:]:
        if line.strip() == CALLERS_MARK:
            seen_callers = True
        elif line and not line[0].isspace() and seen_callers:
            break          # dedent back to column 0 after Callers: = block over
        body.append(line)
    return "\n".join(body)


def live_identifiers() -> set[str]:
    names: set[str] = set()
    for path in py_files(ROOT / "src"):
        try:
            tree = parse(path)
        except SyntaxError:
            print(f"!! unparseable source: {path}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.alias):
                names.add((node.asname or node.name).split(".")[0])
            elif isinstance(node, ast.keyword) and node.arg:
                names.add(node.arg)
    for base in ("src", "scripts", "tests"):
        for path in (ROOT / base).rglob("*"):
            if "__pycache__" in path.parts or ".venv" in path.parts:
                continue
            if path.is_file() and path.suffix == ".py":
                names.add(path.stem)
            elif path.is_dir():
                names.add(path.name)
    return names


def ghosts(doc: str, live: set[str]) -> list[str]:
    found = []
    for match in TOKEN.finditer(role_block(doc)):
        token = match.group(0)
        if not CODE_SHAPE.search(token) or WILDCARD.match(match.string[match.end():]):
            continue
        if token not in live:
            found.append(token)
    return sorted(set(found))


def top_level_symbols(tree: ast.Module) -> set[str]:
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            out.add(node.name)
            out.update(f.name for f in node.body if isinstance(f, ast.FunctionDef))
        elif isinstance(node, ast.FunctionDef):
            out.add(node.name)
    return out


def claims(doc: str) -> set[str]:
    """Symbols the header says this file owns ("Owns X", "X lives here")."""
    owned = set()
    for sentence in re.split(r"[.;]\s+", role_block(doc)):
        if not re.search(r"\b(owns?|defines?|holds|carries|hosts|lives here)\b", sentence, re.I):
            continue
        for token in TOKEN.findall(sentence):
            if CODE_SHAPE.search(token) and not WILDCARD.match(sentence[sentence.index(token) + len(token):]):
                owned.add(token)
    return owned


def check() -> int:
    live = live_identifiers()
    files = module_files()
    if len(files) == 0:
        print("A2 audit has NO TEETH: 0 module files found (wrong ROOT?)")
        return 1
    ghost_hits: list[str] = []
    claim_hits: list[str] = []
    for path in files:
        tree = parse(path)
        doc = ast.get_docstring(tree) or ""
        rel = str(path.relative_to(ROOT))
        found = ghosts(doc, live)
        if found:
            ghost_hits.append(f"{rel}: {', '.join(found)}")
        symbols = top_level_symbols(tree)
        foreign = sorted(c for c in claims(doc)
                         if c not in live and c not in symbols)
        if foreign:
            claim_hits.append(f"{rel}: claims {', '.join(foreign)} (not a top-level symbol here)")
    print(f"A2 header audit: {len(files)} modules, {len(live)} live identifiers")
    for line in ghost_hits + claim_hits:
        print("  GHOST " + line)
    if ghost_hits or claim_hits:
        print(f"A2 header audit FAILED ({len(ghost_hits) + len(claim_hits)} module(s))")
        return 1
    print("A2 header audit OK: every identifier named in a Role:/Callers: block is live.")
    return 0


def self_test() -> int:
    """Prove the scanner has teeth: an injected ghost must be caught, and an
    identical module docstring outside the block must be ignored."""
    live = {"real_kernel", "LBM2DBase"}
    in_block = "Title\n\nRole:\n    Owns vanished_kernel and real_kernel.\nCallers:\n    nobody.\n\nprose"
    out_of_block = "Title\n\nRole:\n    uses real_kernel.\nCallers:\n    nobody.\n\n" \
        "Legacy prose naming vanished_kernel is out of scope."
    caught = ghosts(in_block, live)
    ignored = ghosts(out_of_block, live)
    ok = True
    if "vanished_kernel" not in caught:
        print("SELF-TEST FAIL: ghost inside Role:/Callers: not caught")
        ok = False
    if "real_kernel" in caught:
        print("SELF-TEST FAIL: live name reported as ghost")
        ok = False
    if "vanished_kernel" in ignored:
        print("SELF-TEST FAIL: prose outside the block is being scanned")
        ok = False
    wildcarded = ghosts("Role:\n    the _seed_* stamp helpers.\nCallers:\n    x.\n", live)
    if wildcarded:
        print(f"SELF-TEST FAIL: wildcard prose counted as ghost: {wildcarded}")
        ok = False
    print("A2 audit self-test OK (block-scoped, wildcard-exempt, live names pass)" if ok
          else "A2 audit self-test FAILED")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    return self_test() if "--self-test" in argv else check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
