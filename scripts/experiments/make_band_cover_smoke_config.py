"""Write the short 'census smoke' config from the 500 s park3 leg (text surgery)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def sub_once(pattern: str, repl: str, text: str) -> str:
    rx = re.compile(pattern, re.MULTILINE)
    assert len(rx.findall(text)) == 1, f"expected one match for {pattern!r}"
    return rx.sub(repl, text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--end-time", type=float, default=0.05)
    ap.add_argument("--run-dir", type=Path, default=Path("runs/_chk_cover"))
    args = ap.parse_args(argv)

    text = args.source.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    text = sub_once(r"^  endTime: \S+$", f"  endTime: {args.end_time}", text)
    text = sub_once(r"^  name: .*$", "  name: cover_census_smoke", text)
    text = sub_once(
        r"^  output_dir: \S+$", f"  output_dir: {args.run_dir.as_posix()}/sampling", text
    )
    text = sub_once(r"^    path: \S+/vtk$", f"    path: {args.run_dir.as_posix()}/vtk", text)
    text = sub_once(
        r"^    enabled: true\n    interval: \S+\n    path: \S+/ckpt$",
        f"    enabled: true\n    interval: {args.end_time}\n    path: {args.run_dir.as_posix()}/ckpt",
        text,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(text.encode("utf-8"))
    assert b"\r\n" not in args.out.read_bytes()
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
