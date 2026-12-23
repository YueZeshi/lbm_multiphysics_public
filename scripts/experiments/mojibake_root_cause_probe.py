"""Prove or refute the root cause: a patcher that read the file with the locale
codec (GBK on this machine) and wrote it back as UTF-8.

Hypothesis: damaged_5ccf164e == utf8(gbk_decode(utf8_bytes(clean_2fac4f53)))
Tested line-by-line against the real blobs, not asserted.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path("D:/yzs/lbm")
PATH = "src/LBM/util/constant.py"
CLEAN_REV = "2fac4f53"
DAMAGED_REV = "5ccf164e"


def blob(rev: str) -> bytes:
    return subprocess.run(["git", "show", f"{rev}:{PATH}"], capture_output=True,
                          check=True, cwd=str(REPO)).stdout


def main() -> int:
    clean = blob(CLEAN_REV).decode("utf-8")
    damaged = blob(DAMAGED_REV).decode("utf-8")
    cl, dl = clean.splitlines(), damaged.splitlines()
    print(f"clean lines={len(cl)} damaged lines={len(dl)}")

    # The pipeline under test, spelled out: read_text() with no encoding on a
    # GBK machine == bytes.decode('gbk', errors='replace'); a later
    # write_text(..., encoding='utf-8') then stores those characters as UTF-8.
    simulate = clean.encode("utf-8").decode("gbk", errors="replace")
    print("simulated whole-file misread differs from the damaged blob in "
          f"{sum(1 for a, b in zip(simulate.splitlines(), dl) if a != b)} of "
          f"{min(len(simulate.splitlines()), len(dl))} index-aligned lines "
          "(index alignment is not the evidence; membership below is)")

    # Per-line, the decisive direction: for every NON-ASCII line the clean blob
    # has, does its GBK-misread appear verbatim in the damaged blob? Membership
    # (not index alignment) is used because 5ccf164e also inserted lines.
    damaged_set = set(dl)
    proven = not_found = 0
    examples: list[str] = []
    for line in cl:
        if line.isascii():
            continue
        mis = line.encode("utf-8").decode("gbk", errors="replace")
        if mis in damaged_set:
            proven += 1
            if len(examples) < 2:
                examples.append(mis[:48])
        elif line in damaged_set:
            continue  # unchanged by this commit; tells us nothing
        else:
            not_found += 1
    # Exact pipeline search: which (codec, error-handler) turns the clean blob
    # into the damaged blob? Naming the pipeline is what makes the defect a
    # mechanism rather than a story, and it decides whether recovery can be
    # lossless at all.
    handlers = ("strict", "replace", "ignore", "backslashreplace")
    codecs = ("gbk", "cp936", "gb18030", "gb2312", "cp950", "big5", "cp1252", "latin-1",
              "utf-16-le", "utf-8")
    winners: list[tuple[str, str, int]] = []
    for codec in codecs:
        for handler in handlers:
            n = 0
            for line in cl:
                if line.isascii():
                    continue
                try:
                    if handler == "strict":
                        mis = line.encode("utf-8").decode(codec)
                    else:
                        mis = line.encode("utf-8").decode(codec, errors=handler)
                except (UnicodeDecodeError, LookupError, UnicodeEncodeError):
                    mis = None
                if mis is not None and mis in damaged_set:
                    n += 1
            if n:
                winners.append((codec, handler, n))
    winners.sort(key=lambda t: -t[2])
    total_nonascii = sum(1 for line in cl if not line.isascii())
    print(f"pipeline search over {len(codecs)}x{len(handlers)} candidates, "
          f"clean non-ascii lines = {total_nonascii}")
    for codec, handler, n in winners[:6]:
        print(f"   {codec}/{handler}: {n}/{total_nonascii} lines reproduced exactly")
    if not winners:
        print("   no single (codec, handler) reproduces any line -- the write path "
              "mangled the text through more than one step")
    print(f"clean non-ascii lines whose GBK-misread is present verbatim in the "
          f"damaged blob: {proven};  lines neither kept nor explained: {not_found}")
    for ex in examples:
        print("   e.g. " + repr(ex).encode("ascii", "backslashreplace").decode())

    # The reverse check that would FALSIFY the hypothesis: if the damage were a
    # per-line typo rather than a whole-file re-encode, most clean Chinese lines
    # would still be present unchanged in the damaged blob.
    kept_clean = sum(1 for line in cl if not line.isascii() and line in damaged_set)
    print(f"clean non-ascii lines still present unchanged in the damaged blob: "
          f"{kept_clean}")
    hits = miss = 0
    for line in dl:
        if line.isascii():
            continue
        try:
            back = line.encode("gbk", errors="strict").decode("utf-8", errors="strict")
        except (UnicodeEncodeError, UnicodeDecodeError):
            back = None
        if back is not None and back in set(cl):
            hits += 1
        else:
            miss += 1
    print(f"damaged lines reversable *losslessly* to a clean ancestor line: {hits}, "
          f"lossy-or-unexplained: {miss}  (lossy = bytes destroyed by errors='replace')")

    # And the reverse direction: does the damaged file, read the same way twice,
    # stay damaged (idempotence explains why later commits did not fix it)?
    twice = damaged.encode("utf-8").decode("gbk", errors="replace")
    print("reading the damaged file through the same path again gives "
          f"{sum(1 for ch in twice if 0x9300 <= ord(ch) <= 0x95FF)} landing-zone chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
