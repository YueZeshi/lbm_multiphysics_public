"""Migrate every run-output path under configs/ into the single `runs/` root.

The workspace tidy (branch ``chore/run-outputs-under-runs``) moves all generated
run data into one git-ignored ``runs/`` directory.  This script rewrites the four
output-path keys in every ``configs/**/*.yaml``:

    outputControl.vtk.path          vtk_X     -> runs/vtk_X
    outputControl.checkpoint.path    ckpt_X     -> runs/ckpt_X
    outputControl.snapshot.path     snap_X.yaml -> runs/snap_X.yaml
    sampling.output_dir             sampling_X  -> runs/sampling_X

Only the VALUE is rewritten, and only when it is a *bare relative name* (no
separator, not absolute, not already under ``runs/``).  A value that already
carries a directory prefix (e.g. ``examples/**/vtk_*`` or an absolute console
path) is left untouched and reported, so nothing silently changes meaning.

Double ``.yaml.yaml`` suffixes on snapshot paths are collapsed in the same pass
(they were typos, see configs/ax688_armA_ea_only.yaml).

The rewrite is done on raw BYTES split by b"\\n" and re-joined by b"\\n", so
CRLF files keep their CRLF, LF files keep their LF, and untouched bytes are
returned verbatim.  (An earlier text-mode version dropped the terminator on
every rewritten line and glued it to the next one — ``--self-test`` now pins
byte-exactness, EOL preservation and idempotence.)
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"

KEYS = ("path:", "output_dir:")


def classify(value: str) -> str:
    """Why is this value not a plain bare name?"""
    if value.startswith("runs/"):
        return "already"
    if "/" in value or "\\" in value:
        return "nested"
    if value in ("", ".", ".."):
        return "degenerate"
    if Path(value).is_absolute():
        return "absolute"
    return "bare"


def _rewrite_value(key: str, raw: str) -> tuple[str, str]:
    """Return (new_value, note) for a bare output name."""
    new = "runs/" + raw
    if key == "path:" and raw.startswith("snap_") and raw.endswith(".yaml.yaml"):
        collapsed = raw[: -len(".yaml")]
        return "runs/" + collapsed, f"snapshot double-suffix collapsed: {raw} -> {collapsed}"
    return new, f"{key} {raw} -> {new}"


def rewrite_line(line: str, lineno: int) -> tuple[str, str]:
    """Rewrite one source line; return (new_line, note) — note is '' if unchanged."""
    stripped = line.strip()
    for key in KEYS:
        if not stripped.startswith(key):
            continue
        raw = stripped[len(key):].strip()
        comment = ""
        if "#" in raw:  # keep the trailing rationale comment verbatim
            raw, comment = raw.split("#", 1)
            raw = raw.rstrip()
            comment = "  #" + comment
        raw = raw.strip("\"'")
        kind = classify(raw)
        if kind == "bare":
            new, note = _rewrite_value(key, raw)
            indent = line[: len(line) - len(line.lstrip())]
            return f"{indent}{key} {new}{comment}", note
        if kind == "already":
            return line, ""
        return line, f"LEFT AS-IS [{kind}] {raw}"
    return line, ""


def migrate_bytes(data: bytes) -> tuple[bytes, list[str]]:
    """Rewrite bare output names; return (new_bytes, notes). Byte-exact otherwise."""
    notes: list[str] = []
    out: list[bytes] = []
    for i, chunk in enumerate(data.split(b"\n"), start=1):
        had_cr = chunk.endswith(b"\r")  # CRLF: split() leaves the \r at the end
        body = chunk[:-1] if had_cr else chunk
        line = body.decode("utf-8")
        new_line, note = rewrite_line(line, i)
        if note:
            notes.append(f"L{i}: {note}")
        out.append(new_line.encode("utf-8") + (b"\r" if had_cr else b""))
    return b"\n".join(out), notes


def migrate_file(path: Path, apply: bool) -> tuple[bool, list[str]]:
    """Returns (changed, notes)."""
    data = path.read_bytes()
    new, notes = migrate_bytes(data)
    if new == data:
        return False, notes
    if apply:
        path.write_bytes(new)
    return True, notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true",
                    help="write the rewrite (default: dry run)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--self-test", action="store_true",
                    help="run the byte-exactness / EOL / idempotence probes and exit")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()

    files = sorted(CONFIGS.rglob("*.yaml"))
    if not files:
        print("NO TEETH: no configs found under configs/", file=sys.stderr)
        return 1

    edited = total = 0
    for f in files:
        changed, notes = migrate_file(f, args.apply)
        if changed:
            edited += 1
            total += sum(1 for n in notes if "->" in n)
            if args.verbose:
                print(f"{'WROTE' if args.apply else 'WOULD WRITE'} {f.relative_to(REPO)}")
                for n in notes:
                    print("   ", n)
        elif args.verbose:
            for n in notes:
                if "LEFT AS-IS" in n:
                    print(f"KEPT  {f.relative_to(REPO)}: {n}")

    print(f"configs scanned : {len(files)}")
    print(f"configs edited  : {edited}")
    print(f"configs untouched: {len(files) - edited}")
    print(f"path rewrites   : {total}")
    if not args.apply:
        print("(dry run — pass --apply to write)")
    return 0


def _self_test() -> int:
    """Teeth for the writer itself: without these a broken rewrite looks green."""
    crlf = (
        b"outputControl:\r\n"
        b"  vtk:\r\n"
        b"    interval: 20.0\r\n"
        b"    path: vtk_probe  # why\r\n"
        b"    LOD: 1\r\n"
        b"  snapshot:\r\n"
        b"    path: snap_probe.yaml.yaml\r\n"
        b"sampling:\r\n"
        b"  output_dir: sampling_probe\r\n"
        b"  items:\r\n"
        b"  - field: wood.S\r\n"
    )
    lf = crlf.replace(b"\r\n", b"\n")
    odd = crlf.replace(b"\r\n", b"\n", 3)  # mixed endings on purpose

    cases = {
        "crlf preserved": (crlf, crlf),
        "lf preserved": (lf, lf),
        "mixed preserved": (odd, odd),
    }
    for name, (src, _) in cases.items():
        got, notes = migrate_bytes(src)
        if b"\r\n" in src and b"\r\n" not in got:
            print(f"FAIL {name}: CRLF destroyed", file=sys.stderr)
            return 1
        if got.count(b"\n") != src.count(b"\n"):
            print(f"FAIL {name}: line count {got.count(chr(10).encode())} != {src.count(chr(10).encode())}",
                  file=sys.stderr)
            return 1
        # every original byte sequence that is NOT a value line must survive
        for line in src.split(b"\n"):
            body = line[:-1] if line.endswith(b"\r") else line
            if b"path:" not in body and b"output_dir:" not in body and body:
                if body not in got:
                    print(f"FAIL {name}: lost line {body!r}", file=sys.stderr)
                    return 1
        # the rewritten values must be present, with the comment kept
        for want in (b"path: runs/vtk_probe  # why", b"path: runs/snap_probe.yaml",
                     b"output_dir: runs/sampling_probe"):
            if want not in got:
                print(f"FAIL {name}: missing {want!r}", file=sys.stderr)
                return 1
        # idempotence
        again, _ = migrate_bytes(got)
        if again != got:
            print(f"FAIL {name}: not idempotent", file=sys.stderr)
            return 1
        # no note about a rewrite on the second pass
        _, notes2 = migrate_bytes(got)
        if any("->" in n for n in notes2):
            print(f"FAIL {name}: second pass still rewrites", file=sys.stderr)
            return 1
        # LOD must still be on its OWN line (the glued-line bug)
        if b"runs/vtk_probe  # why    LOD" in got or b"runs/vtk_probe    LOD" in got:
            print(f"FAIL {name}: rewritten line glued to the next one", file=sys.stderr)
            return 1
        if b"runs/snap_probe.yaml  sampling" in got or b"runs/sampling_probe  items" in got:
            print(f"FAIL {name}: terminator lost", file=sys.stderr)
            return 1

    # a nested / absolute value must be reported, not rewritten
    nested = b"    path: examples/x/vtk_y\n"
    got, notes = migrate_bytes(nested)
    if got != nested or not any("LEFT AS-IS [nested]" in n for n in notes):
        print("FAIL nested: nested value was rewritten or not reported", file=sys.stderr)
        return 1

    # end-to-end through a real file, in both EOL flavours
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "c.yaml"
        for name, blob in (("crlf", crlf), ("lf", lf)):
            p.write_bytes(blob)
            changed, _ = migrate_file(p, apply=True)
            if not changed:
                print(f"FAIL file-{name}: no change reported", file=sys.stderr)
                return 1
            first = p.read_bytes()
            changed2, _ = migrate_file(p, apply=True)
            if changed2 or p.read_bytes() != first:
                print(f"FAIL file-{name}: not idempotent on disk", file=sys.stderr)
                return 1
            if (b"\r\n" in first) != (b"\r\n" in blob):
                print(f"FAIL file-{name}: EOL flavour changed", file=sys.stderr)
                return 1

    print("self-test OK: byte-exact, EOL-preserving, idempotent, reports nested values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
