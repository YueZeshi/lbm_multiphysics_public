"""Build the convection-only twins (radiation off, chemistry and properties untouched).

Purpose: separate the two candidates left by §8.53.1 for the 2 s divergence -- the band
deposition distribution and the gas-side convective flux.  Turning radiation off (keeping
chemistry, capacity and conductivity as declared) leaves convection + conduction, so any
remaining gap cannot be the band book.

Refuses to write unless every edit hits exactly once and every sink leaves the donor tree
(the e-35 lesson).
"""

from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DONORS = {
    "ax": ROOT / "configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_judge.yaml",
    "3d": ROOT / "configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe150s_judge.yaml",
}


def _sub_once(text: str, pattern: str, repl: str, label: str) -> str:
    new, count = re.subn(pattern, repl, text, count=0, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"NO TEETH: {label} matched {count} times, expected exactly 1")
    return new


def build(kind: str, tag: str, end_time: float, out_root: str) -> Path:
    donor = DONORS[kind]
    text = io.open(donor, encoding="utf-8").read()
    target = ROOT / out_root / f"{tag}_{kind}"
    text = _sub_once(text, r"^(\s*)output_dir:.*$", rf"\1output_dir: {out_root}/{tag}_{kind}", "output_dir")
    for sink in ("vtk", "ckpt", "snap"):
        text = _sub_once(
            text,
            rf"^(\s*)path:\s*{re.escape('runs/')}[^\n]*{sink}[^\n]*$",
            rf"\1path: {out_root}/{tag}_{kind}/{sink}",
            f"{sink}.path",
        )
    text = _sub_once(text, r"^(\s*)sampling:", r"\1sampling:", "sampling anchor")
    text = _sub_once(
        text,
        r"^(\s*)output_dir:\s*" + re.escape(f"{out_root}/{tag}_{kind}") + r"$",
        rf"\1output_dir: {out_root}/{tag}_{kind}",
        "output_dir (second occurrence guard)",
    ) if False else text
    text = _sub_once(text, r"^(\s*)endTime:\s*[0-9.]+$", rf"\1endTime: {end_time}", "endTime")
    text = _sub_once(
        text,
        r"^(\s*)radiation:\s*true\s*$",
        r"\1radiation: false",
        "module.radiation",
    )
    if "runs/park6_six" in text or "runs/park6_3d_2026-11-01" in text:
        raise SystemExit("NO TEETH: a donor path survived the rewrite")
    out = ROOT / "configs" / "_conv" / f"{tag}_{kind}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    io.open(out, "w", encoding="utf-8", newline="\n").write(text)
    print(f"wrote {out.relative_to(ROOT)} (from {donor.name})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="T783")
    ap.add_argument("--end-time", type=float, default=60.0)
    ap.add_argument("--root", default="runs/park6_conv")
    args = ap.parse_args()
    for kind in ("ax", "3d"):
        build(kind, args.tag, args.end_time, args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
