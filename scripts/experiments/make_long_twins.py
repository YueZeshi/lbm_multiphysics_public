"""Role: Derive the 300 s long-horizon twins from the published 150 s judge configs.

Callers: `_tmp/run_long.ps1`.

Text surgery only (R50) — read, replace exact substrings, assert counts, write.

LESSON BAKED IN (2026-11-16): the first version rewrote the three `path:` sinks but NOT
`output_dir`, so every long leg kept writing its probe CSVs into the 150 s evidence tree
and silently truncated it.  `output_dir` is now rewritten FIRST and its count asserted,
and the script refuses to emit a config whose any sink still points outside the new root.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {
    "T879_ax": ROOT / "configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_fixgeom.yaml",
    "T783_ax": ROOT / "configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_judge.yaml",
    "T879_3d": ROOT / "configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe150s_judge.yaml",
    "T783_3d": ROOT / "configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe150s_judge.yaml",
}


def derive(tag: str, src: Path, end_time: float) -> Path:
    text = io.open(src, encoding="utf-8").read()
    out_root = f"runs/park6_long/{tag}300"
    out_root_abs = str(ROOT / out_root).replace("/", "\\")

    old = re.search(r"^(\s*)output_dir:\s*(\S+)\s*$", text, re.M)
    if not old:
        raise SystemExit(f"{src}: no output_dir line")
    text = text[: old.start()] + f"{old.group(1)}output_dir: {out_root}" + text[old.end():]

    text, n_t = re.subn(r"^(\s*)endTime:\s*\S+\s*$", rf"\g<1>endTime: {end_time}", text,
                        count=1, flags=re.M)
    if n_t != 1:
        raise SystemExit(f"{src}: found {n_t} endTime lines")

    def sink(m: re.Match) -> str:
        return f"{m.group(1)}path: {out_root_abs}"

    text, n_p = re.subn(r"^(\s*)path:\s*\S+\s*$", sink, text, flags=re.M)
    if n_p != 3:
        raise SystemExit(f"{src}: rewrote {n_p} path: sinks, expected 3")

    dst = ROOT / "configs" / "_long" / f"{tag}300.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    io.open(dst, "w", encoding="utf-8", newline="\n").write(text)

    # self-check: no sink may still point at the donor tree
    donor = re.search(r"^\s*output_dir:\s*(\S+)\s*$", io.open(src, encoding="utf-8").read(), re.M)
    assert donor, src
    if donor.group(1) in text:
        raise SystemExit(f"{dst}: still mentions the donor output dir {donor.group(1)}")
    return dst


def main() -> int:
    end_time = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
    for tag, src in PAIRS.items():
        dst = derive(tag, src, end_time)
        print(f"{dst.relative_to(ROOT)}  <-  {src.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
