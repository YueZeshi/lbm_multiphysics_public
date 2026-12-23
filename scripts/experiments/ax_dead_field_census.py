"""Dead-field census for LBM_ax: state the solver writes that nothing reads.

A review question ("ax BGK 热解是否完全符合物理") turned up knobs whose declaration
selects nothing.  Sealing the three I happened to think of would leave the rest,
so this walks the store/load graph instead of a guess-list:

  1. every attribute assigned anywhere in `LBM_ax/*.py` (`self.X = ...`,
     `lb.X = ...`), i.e. the write set;
  2. every mention of those attribute names outside a write to itself, i.e. the
     read set -- including reads inside `ti.static(...)`, f-string debug output
     and checkpoint export, which are all ways a flag can genuinely matter;
  3. the intersection is empty => the field is dead: something writes a switch
     that no kernel, no host path and no archive ever consults.

Then each dead field is joined back to the loader: the config key that reaches
it (via the setter that writes it), and how many tracked configs declare that
key.  That last column is what separates a毛刺 that hurts (declared and inert)
from one that only wastes a line (`--check` fails on the former).

Known blind spot, by design: a field read only through `getattr(obj, "x")` with
a computed string is invisible to a name scan.  `--probe` therefore tests both
directions -- blanking the reader corpus must collapse every verdict, and
deleting one real reader line must move its own field's reader count -- because a
census that cannot be wrong cannot warn.

    python scripts/experiments/ax_dead_field_census.py
    python scripts/experiments/ax_dead_field_census.py --json out.json
    python scripts/experiments/ax_dead_field_census.py --check   # fail if inert+declared
    python scripts/experiments/ax_dead_field_census.py --probe
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AX = ROOT / "src" / "LBM" / "LBM_ax"
LOADER = ROOT / "src" / "LBM" / "config" / "_config_loader.py"
CONFIGS = ROOT / "configs"
# Fields that are write-only *on purpose, and registered as such*.  An entry
# needs a stated reason; "the scan complains about it" is not one.  Each one is
# a follow-up item, not a clean bill of health -- the census keeps reporting
# them as LIVE only so that `--check` stays a signal you act on.
WHITELIST: dict[str, str] = {
    # Which radiation model a run uses is decided INSIDE `set_radiation` (it
    # writes different surface/Rosseland field values for SURFACE_UNIFORM vs
    # ROSSELAND), so the label is provenance, not a dispatch input.  Deleting it
    # would erase the only record of which model produced an archived leg.
    # The open item is the opposite direction -- ax's Rosseland branch reads the
    # static field while the surface block reads the UDF (retirement report P4),
    # which is a reader that must be ADDED, not this field being removed.
    "TS_radiation_model": "set_radiation dispatches by argument, not by this field; "
                          "kept as run provenance; P4 needs a reader added",
    # Allocated at single-buffer shape (1,1) and asserted as such by
    # tests/axisym/strict/test_axisym_aa_config_single_buffer.py and
    # test_guo2009_aa_single_buffer_taichi.py: those legs guard the AA memory
    # claim ("AA uses half the distribution storage").  No kernel reads it --
    # that is the point of the assertion.  Removing the field would mean
    # rewriting those two legs to assert absence, which belongs to the AA/WIP
    # lane decision, not to this seal.
    "G_buffer2": "single-buffer AA placeholder; two slow-lane legs assert its "
                 "(1,1) shape as the memory claim; AA lane is WIP",
}


def _py_files():
    """Where an ax field can be WRITTEN: the axial package only."""
    for p in sorted(AX.glob("*.py")):
        yield p.relative_to(ROOT).as_posix().replace("\\", "/"), p


def _reader_files():
    """Where an ax field can be READ: the whole solver tree.

    Scoping this to LBM_ax/ alone would call `nx`/`ny` dead because the shared
    mixins in `common/` are the ones that consume them -- a false positive that
    would then license deleting live state.  Writes stay ax-scoped; reads are
    repo-wide within src/LBM.
    """
    for p in sorted((ROOT / "src" / "LBM").rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix().replace("\\", "/")
        if "__pycache__" in rel:
            continue
        yield rel, p


def _corpus(extra_skip: str | None = None):
    """(rel, lineno, stripped_text) over every reader-visible source line."""
    rows = []
    for rel, p in _reader_files():
        if rel == extra_skip:
            continue
        for i, ln in enumerate(
                p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            s = ln.strip()
            if s and not s.startswith("#"):
                rows.append((rel, i, s))
    return rows


def _writes(corpus):
    """attr -> {(rel, lineno)} that assign it, from the AST (not string guessing)."""
    out: dict[str, set[tuple[str, int]]] = {}
    for rel, p in _py_files():
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        for sub in ast.walk(tree):
            targets = []
            if isinstance(sub, ast.Assign):
                targets = sub.targets
            elif isinstance(sub, ast.AugAssign):
                targets = [sub.target]
            for t in targets:
                if isinstance(t, ast.Attribute) \
                        and isinstance(t.value, ast.Name) \
                        and t.value.id in ("self", "lbm", "lb", "solver", "s"):
                    out.setdefault(t.attr, set()).add((rel, t.lineno))
    return out


def _readers(name: str, corpus, writes: set[tuple[str, int]]) -> list[str]:
    hits = []
    for rel, i, s in corpus:
        if (rel, i) in writes:
            continue
        if f".{name}" in s or f"'{name}'" in s or f'"{name}"' in s:
            # exclude the assignment form even if the line was reformatted
            if s.startswith(("self.", "lbm.", "lb.", "solver.", "s.")) \
                    and f"{name} =" in s and s.index(name) < 12:
                continue
            hits.append(f"{rel}:{i}")
    return hits


def _loader_dispatch_keys() -> dict[str, list[str]]:
    """setter/attr name -> config keys read in the same if-block that calls it."""
    tree = ast.parse(LOADER.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.If, ast.Try)):
            continue
        keys = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                    and sub.func.attr == "get" and sub.args \
                    and isinstance(sub.args[0], ast.Constant) \
                    and isinstance(sub.args[0].value, str):
                keys.add(sub.args[0].value)
            if isinstance(sub, ast.Compare) and isinstance(sub.left, ast.Constant) \
                    and isinstance(sub.left.value, str):
                keys.add(sub.left.value)
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                    and isinstance(sub.func.value, ast.Name) \
                    and sub.func.value.id in ("lb", "lbm", "solver"):
                out.setdefault(sub.func.attr, set()).update(keys)
            if isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) \
                            and t.value.id in ("lb", "lbm", "solver"):
                        out.setdefault(f"attr:{t.attr}", set()).update(keys)
    return {k: sorted(v) for k, v in out.items()}


def _setter_writes() -> dict[str, set[str]]:
    """setter method name -> attributes it writes (in LBM_ax classes)."""
    out: dict[str, set[str]] = {}
    for rel, p in _py_files():
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for fn in cls.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                written = {t.attr for sub in ast.walk(fn) if isinstance(sub, ast.Assign)
                           for t in sub.targets
                           if isinstance(t, ast.Attribute)
                           and isinstance(t.value, ast.Name) and t.value.id == "self"}
                if written:
                    out.setdefault(fn.name, set()).update(written)
    return out


def tracked_configs() -> list[Path]:
    """The **shipped** config corpus: git-tracked, recursive.

    Independent implementation of the same口径 the gates use
    (``tests/config_corpus.py``); ``tests/misc/test_ax_dead_field_census.py`` has a
    leg requiring the two sets to agree -- two instruments claiming to census
    "every shipped config" must read the same file list.  The previous form was
    ``CONFIGS.rglob("*.yaml")`` over the working tree, which counts the gitignored
    scratch ``configs/my_case.yaml`` as shipped: a local artifact could (and on did elsewhere in the repo) flip a verdict here.
    """
    proc = subprocess.run(["git", "ls-files", "-z", "--", "configs"],
                          cwd=str(ROOT), capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise SystemExit(
            "git ls-files gave no tracked configs -- refusing to read a working-tree "
            "glob as the shipped corpus")
    paths = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "replace")
        if rel.endswith((".yaml", ".yml")):
            candidate = ROOT / rel
            if candidate.is_file():
                paths.append(candidate)
    if not paths:
        raise SystemExit("tracked config corpus is empty: a census of nothing")
    return sorted(paths)


def _declared_counts() -> dict[str, int]:
    from ruamel.yaml import YAML
    yaml = YAML(typ="safe")
    counts: dict[str, int] = {}
    for path in tracked_configs():
        try:
            cfg = yaml.load(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        # One level down: every mapping value's keys are config keys.
        for block in cfg.values():
            if isinstance(block, dict):
                for k in block:
                    counts[str(k)] = counts.get(str(k), 0) + 1
    return counts


def census(corpus=None, declared=None) -> list[dict]:
    corpus = _corpus() if corpus is None else corpus
    declared = _declared_counts() if declared is None else declared
    writes = _writes(corpus)
    dispatch = _loader_dispatch_keys()
    sw = _setter_writes()
    # which attributes can be reached from the loader at all
    reachable: dict[str, set[str]] = {}
    for setter, attrs in sw.items():
        for key in dispatch.get(setter, []):
            for a in attrs:
                reachable.setdefault(a, set()).add(key)
    for key, names in dispatch.items():
        if key.startswith("attr:"):
            attr = key.split(":", 1)[1]
            reachable.setdefault(attr, set()).update(names)
    rows = []
    for name, sites in sorted(writes.items()):
        # No name filter: the first cut of this tool skipped non-lowercase
        # attributes, which is precisely where the config-facing fields live
        # (`inertSpecie` and `sp_isInert` are both mixed-case and were invisible
        # to it).  A scan that quietly drops part of the vocabulary reports
        # "clean" for the part it kept.
        hits = _readers(name, corpus, sites)
        keys = sorted(reachable.get(name, set()))
        rows.append({
            "field": name,
            "writes": [f"{r}:{i}" for r, i in sorted(sites)],
            "readers": hits,
            "loader_keys": keys,
            "declared_configs": sum(declared.get(k, 0) for k in keys),
            "verdict": ("LIVE" if hits or name in WHITELIST
                        else ("DEAD-DECLARED" if keys and
                              sum(declared.get(k, 0) for k in keys)
                              else "DEAD-UNDECLARED")),
        })
    return rows


def _probe() -> int:
    corpus = _corpus()
    base = census(corpus, declared={})
    live = sum(1 for r in base if r["verdict"] == "LIVE")
    print(f"fields scanned        : {len(base)}")
    print(f"baseline LIVE         : {live}")
    if live == 0:
        print("PROBE FAILED: nothing is LIVE, so the scan is blind")
        return 1
    # (1) blank the reader corpus -> no field may stay LIVE except the
    #     registered exemptions, which are policed by their own legs elsewhere
    collapsed = [r["field"] for r in census([], declared={})
                 if r["verdict"] == "LIVE" and r["field"] not in WHITELIST]
    print(f"empty-corpus LIVE     : {len(collapsed)} stray (must be 0)")
    if collapsed:
        print(f"PROBE FAILED: verdict does not depend on the reader scan: {collapsed[:5]}")
        return 1
    # (2) delete one real reader line -> that field's reader count must drop
    target = next((r for r in base if r["readers"] and len(r["readers"]) == 1), None)
    if target is None:
        print("probe (2) skipped: no single-reader field to attack")
        return 0
    rel, lineno = target["readers"][0].rsplit(":", 1)
    path = ROOT / rel
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines[int(lineno) - 1] = f"# tampered: sole reader of {target['field']}"
    tampered = [(r, i, s) for (r, i, s) in corpus
                if not (r == rel and i == int(lineno))]
    after = {r["field"]: r for r in census(tampered, declared={})}
    got = after[target["field"]]
    print(f"probe (2) target      : {target['field']} (reader {target['readers'][0]})")
    print(f"probe (2) after       : readers={len(got['readers'])} "
          f"verdict={got['verdict']}")
    return 0 if len(got["readers"]) < len(target["readers"]) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=None)
    ap.add_argument("--check", action="store_true",
                    help="fail if any field is written, reachable from a config "
                         "key, and read by nothing")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)

    if args.probe:
        return _probe()

    rows = census()
    live = [r for r in rows if r["verdict"] == "LIVE"]
    dead_decl = [r for r in rows if r["verdict"] == "DEAD-DECLARED"]
    dead_undecl = [r for r in rows if r["verdict"] == "DEAD-UNDECLARED"]
    print(f"ax fields             : {len(rows)}")
    print(f"LIVE                  : {len(live)}")
    print(f"DEAD-UNDECLARED       : {len(dead_undecl)}")
    print(f"DEAD-DECLARED         : {len(dead_decl)}   <-- declared and inert: act on these")
    for r in dead_decl:
        print(f"   {r['field']:<34} keys={','.join(r['loader_keys']) or '?':<32}"
              f" writes={r['writes'][0]}")
    for r in dead_undecl:
        print(f"   (undeclared) {r['field']}")
    if args.json:
        Path(args.json).write_text(
            json.dumps({"rows": rows}, indent=2) + "\n", encoding="utf-8")
        print(f"json -> {args.json}")
    if args.check and dead_decl:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
