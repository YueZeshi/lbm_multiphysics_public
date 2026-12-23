"""Source encoding audit: find and repair double-encoded (mojibake) Chinese.

WHY THIS EXISTS (measured, branch `feat/ax-idealgas-expansion-source`)
A write path that pushed UTF-8 bytes through a GBK decode left **mojibake** in
source text: Chinese comments stored as the codepoints you get from decoding
UTF-8 bytes with the wrong codec. Damage is concentrated in commit `5ccf164e`
(the one that retuned the scalar omega floor): `src/LBM/util/constant.py` lost 21
comment lines there, and `src/LBM/LBM_ax/_io.py` carries more. `constant.py` is
where the user's ruling on `OMEGA_SCALAR_MAX` is recorded, so the
damage sits on load-bearing documentation, and it is invisible to every other
gate in this repo (compileall, ruff, AST gates -- comments are not code).

DETECTION IS A ROUND TRIP, NOT A RANGE TEST
The line is damage iff re-encoding it through a candidate codec and decoding the
result as UTF-8 gives readable Chinese back:

    damaged := rec >= 3 and rec >= DAMAGE_SCORE_FLOOR * (rec + holes)

with `rec` the CJK characters recovered and `holes` the U+FFFD that the original
lossy decode left behind. Two measured reasons for choosing this over the
obvious codepoint-range test:

* range tests false-positive on *legitimate* Chinese: 门 U+95E8, 间 U+95F4,
  钳 U+94B3, 键 U+952E are everyday characters inside the "looks like mojibake"
  band. The first version of this tool called
  `src/LBM/LBM_ax/_step_sources.py:1849` (a perfectly readable comment) damaged.
* range tests false-negative on real damage: `src/LBM/LBM_ax/_io.py:894` round
  trips to "AGENTS「低 darcy 发散」section" with zero holes and was never flagged.

Measured separation on this corpus: damaged lines score 0.80..1.00, legitimate
Chinese lines score 0.00..0.33 (max over 8 sampled files) -- the 0.5 threshold
sits in the gap, not on a gradient.

RECOVERY IS HONEST ABOUT HOLES
Most damage went through `errors='replace'`, so some bytes are gone for good
(visible as '?' and private-use characters that no encoder accepts). Three
repair lanes, in order of trustworthiness:

  1. `strict`  -- re-encode + strict UTF-8 decode succeeds: lossless, applied.
  2. `ancestor` -- the same line (identical ASCII skeleton) exists clean in the
     file's git history: restored verbatim from there, never reworded.
  3. `draft`    -- lenient round trip with the holes marked; a human/agent fills
     them from context. Reported, never auto-applied.

Modes
    scan [--check]         per-file damage counts (comment vs string split)
    recover [--apply]      lane 1: apply lossless reversals
    ancestors              lane 2: show clean-ancestor candidates
    ancestors --apply      lane 2: apply them
    draft                  lane 3: lenient text with holes, for manual repair
    self-test              prove the detector reads the right things both ways

Console output is ASCII-escaped throughout: this machine's native console is GBK,
and printing the damaged text is what killed three earlier versions of this tool
after all the computation had already run.
"""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIRS = ("src", "scripts", "tests", "frontend", "GEO", "examples")

# Candidate wrong codecs, most-damaging first (this repo's damage is GBK-family).
CODECS = ("gbk", "cp936", "cp1252", "latin-1")
RECOVER_MIN_CJK = 3
DAMAGE_SCORE_FLOOR = 0.5
CJK_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF))


def cjk_count(text: str) -> int:
    return sum(1 for ch in text
               if any(lo <= ord(ch) <= hi for lo, hi in CJK_RANGES))


def roundtrip(line: str, codec: str) -> tuple[str, int, int] | None:
    """Inverse of the damaging decode: re-encode, then decode as UTF-8."""
    try:
        raw = line.encode(codec, errors="replace")
    except (UnicodeEncodeError, LookupError):
        return None
    back = raw.decode("utf-8", errors="replace")
    rec = cjk_count(back)
    holes = back.count("\ufffd")
    return back, rec, holes


def score(line: str) -> tuple[float, str, int, int]:
    """Best (score, codec, recovered CJK, holes) over the candidate codecs."""
    best = (0.0, "none", 0, 0)
    if not any(ord(ch) > 127 for ch in line):
        return best
    for codec in CODECS:
        rt = roundtrip(line, codec)
        if rt is None:
            continue
        _back, rec, holes = rt
        denom = rec + holes
        if denom == 0:
            continue
        s = rec / denom
        if s > best[0]:
            best = (s, codec, rec, holes)
    return best


def is_damaged(line: str) -> tuple[bool, str, float]:
    s, codec, rec, _holes = score(line)
    return (rec >= RECOVER_MIN_CJK and s >= DAMAGE_SCORE_FLOOR), codec, s


# --------------------------------------------------------------------------
# Second detector: vocabulary outliers.
#
# The round-trip test needs enough Chinese on the line to outvote its ASCII, so
# it is blind to exactly the lines that are *mostly* code:
# `constant.py:147` ("# 原 `OMEGA_SCALAR_MAX = 1.95` 的注释写的是…", mangled)
# round-trips to fewer than 3 CJK and was not flagged. Measured: 6 of the 26
# damaged lines in `constant.py` are of that shape.
#
# The outlier test has the opposite weakness and the opposite strength: mojibake
# ideographs (鍘 鐨 鏍 寤 儐 …) essentially never occur in the repo's clean
# Chinese prose, while everyday characters (门 间 钳 键) do. Two distinct outlier
# characters on one line is therefore damage, whatever the ASCII weight.
# --------------------------------------------------------------------------

OUTLIER_MIN = 2


def build_vocabulary(paths: list[Path]) -> set[int]:
    """Codepoints used by the corpus's own (non-round-tripping) Chinese.

    Lines that the round-trip detector already calls damage are excluded from
    the vocabulary, otherwise the mojibake characters teach the second detector
    to accept themselves.
    """
    vocab: set[int] = set()
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line in text.splitlines():
            if is_damaged(line)[0]:
                continue
            for ch in line:
                if any(lo <= ord(ch) <= hi for lo, hi in CJK_RANGES):
                    vocab.add(ord(ch))
    return vocab


def outlier_count(line: str, vocab: set[int]) -> list[str]:
    seen: list[str] = []
    for ch in line:
        if any(lo <= ord(ch) <= hi for lo, hi in CJK_RANGES) and ord(ch) not in vocab:
            if ch not in seen:
                seen.append(ch)
    return seen


def flag_lines(text: str, vocab: set[int] | None = None) -> list[int]:
    """1-based rows carrying double-encoded Chinese (either detector)."""
    rows = []
    for i, line in enumerate(text.splitlines(), start=1):
        if is_damaged(line)[0]:
            rows.append(i)
        elif vocab is not None and len(outlier_count(line, vocab)) >= OUTLIER_MIN:
            rows.append(i)
    return rows


def comment_rows(text: str) -> set[int]:
    rows: set[int] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                rows.add(tok.start[0])
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return rows
    return rows


def string_rows(text: str) -> set[int]:
    rows: set[int] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING:
                rows.update(range(tok.start[0], tok.end[0] + 1))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return rows
    return rows


def classify(text: str, rows: list[int]) -> dict[str, list[int]]:
    """Split by the owning token. STRING wins over COMMENT when both touch the
    row: user-facing text is the more severe bucket, and mis-bucketing it as an
    inert comment is how a broken log message ships (measured -- the first
    version of `classify` did exactly that by searching for '#')."""
    crow, srow = comment_rows(text), string_rows(text)
    out = {"string": [], "comment": [], "other": []}
    for r in rows:
        if r in srow:
            out["string"].append(r)
        elif r in crow:
            out["comment"].append(r)
        else:
            out["other"].append(r)
    return out


def strict_reverse(line: str) -> tuple[str, str] | None:
    """Lossless recovery, when no byte was destroyed.

    The candidate must have the same ASCII skeleton as the damaged line: the
    damage never touched ASCII, so a "recovery" through the wrong codec (which
    can also produce three CJK characters by accident) is rejected instead of
    being written into the file as the author's text.
    """
    want = ascii_skeleton(line)
    for codec in CODECS:
        try:
            cand = line.encode(codec, errors="strict").decode("utf-8", errors="strict")
        except (UnicodeEncodeError, UnicodeDecodeError, LookupError):
            continue
        if cjk_count(cand) >= RECOVER_MIN_CJK and ascii_skeleton(cand) == want:
            return cand, codec
    return None


def ascii_skeleton(line: str) -> str:
    """The line with all non-ASCII removed and whitespace collapsed.

    The damage never touched ASCII, so the skeleton identifies "the same line"
    across revisions: numbers, identifiers, punctuation are all preserved.
    """
    keep = "".join(ch for ch in line if ord(ch) < 128)
    return re.sub(r"\s+", " ", keep).strip()


def tracked_py(dirs: tuple[str, ...]) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z", *dirs], capture_output=True,
                         cwd=str(ROOT), check=True).stdout.decode("utf-8")
    paths = []
    for rel in out.split("\0"):
        if rel.endswith(".py"):
            p = ROOT / rel
            if p.is_file():
                paths.append(p)
    return sorted(paths)


def a(text: object) -> str:
    """ASCII-escape anything for the GBK console."""
    return repr(text).encode("ascii", "backslashreplace").decode("ascii")


def damaged_files(paths: list[Path],
                  vocab: set[int] | None = None) -> list[tuple[Path, list[int], dict]]:
    if vocab is None:
        vocab = build_vocabulary(paths)
    hits = []
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            hits.append((p, [], {"unreadable": [1]}))
            continue
        rows = flag_lines(text, vocab)
        if rows:
            hits.append((p, rows, classify(text, rows)))
    return hits


def cmd_scan(paths: list[Path], check: bool) -> int:
    vocab = build_vocabulary(paths)
    hits = damaged_files(paths, vocab)
    n_lines = sum(len(r) for _p, r, _c in hits)
    n_str = sum(len(c["string"]) + len(c["other"]) for _p, _r, c in hits)
    print(f"tracked .py scanned: {len(paths)}  vocabulary: {len(vocab)} codepoints")
    print(f"files with double-encoded Chinese: {len(hits)}  lines: {n_lines}  "
          f"(comment-only: {n_lines - n_str}, string/other: {n_str})")
    for p, rows, cls in sorted(hits, key=lambda t: -len(t[1])):
        print(f"  {len(rows):4d} lines  string={len(cls['string'])} "
              f"other={len(cls['other'])}  {p.relative_to(ROOT).as_posix()}")
    if check:
        if n_lines:
            print("CHECK: FAIL -- damage present (recover, then ancestors, then draft)")
            return 1
        print("CHECK: OK -- no tracked source line is the image of UTF-8 under a wrong codec")
    return 0


def cmd_recover(paths: list[Path], apply: bool) -> int:
    vocab = build_vocabulary(paths)
    n_strict = n_left = 0
    for p, rows, _cls in damaged_files(paths, vocab):
        lines = p.read_text(encoding="utf-8").splitlines()
        changed = False
        for r in rows:
            rev = strict_reverse(lines[r - 1])
            if rev is None:
                n_left += 1
                continue
            lines[r - 1] = rev[0]
            n_strict += 1
            changed = True
            print(f"{p.relative_to(ROOT).as_posix()}:{r} lossless via {rev[1]}")
        if apply and changed:
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"lossless recovered={n_strict} still damaged={n_left} "
          f"({'applied' if apply else 'dry run -- pass --apply'})")
    return 0


ANCESTOR_REVISION_CAP = 30  # per file: the newest 30 revisions that touched it


def ancestor_versions(rel: str) -> list[str]:
    out = subprocess.run(["git", "log", f"--max-count={ANCESTOR_REVISION_CAP}",
                          "--format=%H", "--", rel],
                         capture_output=True, cwd=str(ROOT), check=True,
                         text=True).stdout
    return [h for h in out.split() if h]


def ancestor_text(rev: str, rel: str) -> str | None:
    res = subprocess.run(["git", "show", f"{rev}:{rel}"], capture_output=True,
                         cwd=str(ROOT))
    if res.returncode != 0:
        return None
    try:
        return res.stdout.decode("utf-8")
    except UnicodeDecodeError:
        return None


def find_ancestor(rel: str, line: str, vocab: set[int] | None = None,
                  ) -> tuple[str, int, str] | None:
    """Newest clean ancestor line with the same ASCII skeleton.

    Matching on the skeleton means the *code* part is byte-identical, so a hit
    restores the author's own wording rather than a paraphrase of it.
    """
    want = ascii_skeleton(line)
    if not want:
        return None
    for rev in ancestor_versions(rel):
        text = ancestor_text(rev, rel)
        if text is None:
            continue
        for i, cand in enumerate(text.splitlines(), start=1):
            if ascii_skeleton(cand) != want:
                continue
            clean = not is_damaged(cand)[0] and (
                vocab is None or len(outlier_count(cand, vocab)) < OUTLIER_MIN)
            if clean and cjk_count(cand) >= 1:
                return rev, i, cand
    return None


def cmd_ancestors(paths: list[Path], apply: bool) -> int:
    vocab = build_vocabulary(paths)
    n_found = n_missing = n_applied = 0
    for p, rows, _cls in damaged_files(paths, vocab):
        rel = p.relative_to(ROOT).as_posix()
        lines = p.read_text(encoding="utf-8").splitlines()
        changed = False
        for r in rows:
            line = lines[r - 1]
            if strict_reverse(line) is not None:
                continue  # lane 1 owns this one
            hit = find_ancestor(rel, line, vocab)
            if hit is None:
                n_missing += 1
                print(f"NO-ANCESTOR {rel}:{r}  {a(line.strip()[:60])}")
                continue
            rev, _i, cand = hit
            n_found += 1
            print(f"ANCESTOR    {rel}:{r} <- {rev[:8]}  {a(cand.strip()[:60])}")
            if apply:
                lines[r - 1] = cand
                changed = True
                n_applied += 1
        if apply and changed:
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"ancestor candidates={n_found} applied={n_applied} without ancestor={n_missing} "
          f"({'applied' if apply else 'dry run -- pass --apply'})")
    return 0


def cmd_draft(paths: list[Path]) -> int:
    """Lane 3: lenient round trip with holes marked, for manual completion."""
    vocab = build_vocabulary(paths)
    total = 0
    for p, rows, _cls in damaged_files(paths, vocab):
        rel = p.relative_to(ROOT).as_posix()
        lines = p.read_text(encoding="utf-8").splitlines()
        for r in rows:
            line = lines[r - 1]
            if strict_reverse(line) is not None or find_ancestor(rel, line, vocab):
                continue
            _s, codec, rec, holes = score(line)
            rt = roundtrip(line, codec) or ("", 0, 0)
            total += 1
            print(f"{rel}:{r} codec={codec} rec={rec} holes={holes}")
            print(f"   damaged {a(line.strip()[:78])}")
            print(f"   draft   {a(str(rt[0]).strip()[:78])}")
    print(f"lines needing hand repair={total}")
    return 0


def _mangle(text: str) -> tuple[str, str, bool] | None:
    """Run text through the pipeline that damaged this repo: UTF-8 bytes decoded
    by the wrong codec. Returns (mangled, codec, lossless) for the first codec
    whose output the detector recognises as damage.

    Damage samples are generated, never embedded: a literal copy of mangled text
    inside this file would make the instrument flag its own source, and a gate
    that is red on its own tool cannot run in the default lane.
    """
    raw = text.encode("utf-8")
    for codec in CODECS:
        try:
            mangled = raw.decode(codec)
        except UnicodeDecodeError:
            mangled = raw.decode(codec, errors="replace")
        lossless = False
        try:
            lossless = mangled.encode(codec) == raw
        except UnicodeEncodeError:
            lossless = False
        if is_damaged(mangled)[0]:
            return mangled, codec, lossless
    return None


def cmd_self_test() -> int:
    failures: list[str] = []

    # 1. A legitimate Chinese comment that the range test called damage -- kept
    #    verbatim from src/LBM/LBM_ax/_step_sources.py:1849 as a regression pin.
    legit = ("#   \u51c0\u52a0\u70ed(\u95ed\u5408\u63a2\u9488\u5b9e\u6d4b 3.6\u00d7 "
             "\u5047\u70ed, Bessel \u51b7\u74e3\u88ab\u9489\u6b7b\u5728\n")
    if flag_lines(legit):
        failures.append("legitimate Chinese flagged (the range-test false positive is back)")

    # 2. Damage produced by the real pipeline must be caught, and the strict lane
    #    must apply only when it can be exact.
    samples = [
        "# \u4e09\u5957 BGK \u6d41\u52a8\u5185\u6838\u90fd\u5728\u8fd9\u4e2a\u503c\u4e0a\u53d6 min",
        "# \u96c6\u4e2d\u5728\u540c\u4e00\u5904\uff0c\u907f\u514d\u5404\u6c42\u89e3\u5668"
        "\u6a21\u5757\u6563\u843d\u9b54\u6cd5\u6570\u5b57 (code audit R6)",
        "# \u6e29\u5ea6\u8fb9\u754c\u5728\u6b64\u5904\u91cd\u5199\uff0c\u89c1 \u00a717.4",
    ]
    caught = 0
    for sample in samples:
        m = _mangle(sample)
        if m is None:
            failures.append("detector blind to real pipeline output for a sample")
            continue
        mangled, codec, lossless = m
        caught += 1
        rev = strict_reverse(mangled)
        if lossless:
            if rev is None or rev[0] != sample:
                failures.append(f"lossless mangle (codec={codec}) not recovered exactly")
        elif rev is not None:
            failures.append(f"lossy mangle (codec={codec}) reported as recovered "
                            f"-> {a(rev[0][:40])}")
    if caught == 0:
        failures.append("NO TEETH: no synthetic damage sample was caught")

    # 3. Symbol-dense English (math) must not be flagged.
    math_line = ("# \u2202_t u + u.\u2202_x u = \u03bd(\u2202_xx + (1/r)\u2202_r) u,"
                 "  \u03c4 ~ 1e-6,  \u2248 |O(Ma\u00b2)|,  \u03b1 \u2192 0\n")
    if flag_lines(math_line):
        failures.append("symbol-dense English line flagged")

    # 4. classify() must not call in-string damage a comment.
    m = _mangle("# \u6c47\u603b\u8d26\u5355\u5728\u8fd9\u91cc\u6253\u5370")
    if m is not None:
        body = m[0].lstrip("# ").replace('"', "")
        src = ('x = 1  # \u4e2d\u6587\u7a33\u5b9a\u6027\u8bf4\u660e\n'
               'msg = "' + body + '"\n')
        rows = flag_lines(src)
        cls = classify(src, rows)
        if not rows:
            failures.append("in-string damage not detected at all")
        elif not cls["string"]:
            failures.append(f"in-string damage mis-bucketed as comment: {cls}")

    # 5. The tool must read files at all (repo rule: prove it read something).
    if not tracked_py(DEFAULT_DIRS):
        failures.append("NO TEETH: tracked file list is empty")

    # 6. The round-trip detector is blind to ASCII-heavy damage, which is exactly
    #    the shape of `constant.py:147`. The vocabulary-outlier detector must catch
    #    it, and must NOT catch the same line's clean form.
    vocab = build_vocabulary(tracked_py(DEFAULT_DIRS))
    if len(vocab) < 500:
        failures.append(f"NO TEETH: vocabulary only {len(vocab)} codepoints")
    heavy_clean = "# \u89c1 `OMEGA_SCALAR_MAX = 1.95` \u6ce8"  # 2 CJK, rest ASCII
    heavy = heavy_clean.encode("utf-8").decode("gbk", errors="replace")
    if is_damaged(heavy)[0]:
        failures.append("ASCII-heavy damage caught by round trip (probe would be vacuous)")
    if not flag_lines(heavy, vocab):
        failures.append("ASCII-heavy damage escaped BOTH detectors (no teeth)")
    if flag_lines(heavy_clean + "\n", vocab):
        failures.append("vocabulary outlier flagged a clean line (false positive)")

    print("self-test:", "OK (6 probe groups)" if not failures else f"{len(failures)} failed")
    for f in failures:
        print("  FAIL: " + f)
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="scan",
                    choices=["scan", "recover", "ancestors", "draft", "self-test"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--root", default=None)
    args = ap.parse_args(argv)

    if args.mode == "self-test":
        return cmd_self_test()
    if args.root:
        paths = sorted(Path(args.root).resolve().rglob("*.py"))
    else:
        paths = tracked_py(DEFAULT_DIRS)
    if not paths:
        print("NO TEETH: the audit read no files at all", file=sys.stderr)
        return 1
    if args.mode == "recover":
        return cmd_recover(paths, args.apply)
    if args.mode == "ancestors":
        return cmd_ancestors(paths, args.apply)
    if args.mode == "draft":
        return cmd_draft(paths)
    return cmd_scan(paths, args.check)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
