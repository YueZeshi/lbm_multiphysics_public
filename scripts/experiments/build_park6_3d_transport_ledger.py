"""Role: derive the 3D species-TRANSPORT ledger leg (no reaction, uniform tar charge) from the
8-channel ledger arm.  R50 text surgery: every substitution is counted and asserted.

Callers: manual evidence run for the open "quality ledger" item (README 7.25); the produced config
is committed under configs/park6_3d_2026-11-01/variants/.

Why: the 150 s campaign arm loses ~1.95e-3 kg that no closed-box chemistry probe reproduces (the
closed box conserves at 5e-9 relative, and a CPU probe with occupancy alpha, porous solid,
porosityEvolution and a FIX->FIX reaction conserves to 3e-16).  The ingredients the closed fixtures
lack are FLOW and the six boundaries.  This leg keeps the species transport (D3Q7) and the real
boundaries, zeroes every reaction rate, and charges the domain uniformly with `tar`, so the only
question it answers is: does in-domain tar + sampled outlet tar stay constant?
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "configs/park6_3d_2026-11-01/variants/T879_park6_3d_end150_dar1e07_g2sfix_ledger8.yaml"
OUT = ROOT / "configs/park6_3d_2026-11-01/variants/T879_park6_3d_transport_ledger.yaml"


def sub_once(text: str, pattern: str, repl: str, label: str, count: int = 1) -> str:
    matches = list(re.finditer(pattern, text, flags=re.MULTILINE))
    if len(matches) != count:
        raise SystemExit(f"{label}: expected {count} match(es), found {len(matches)}")
    out = text
    for m in reversed(matches):
        out = out[: m.start()] + m.expand(repl) + out[m.end() :]
    return out


def main() -> int:
    text = SRC.read_text(encoding="utf-8")

    # identity + output roots (name/output_dir sit INSIDE the basic/ sampling blocks, so allow indent)
    text = sub_once(text, r"^  name: .*$", "  name: park3_T879_park6_3d_transport_ledger", "name")
    text = sub_once(
        text,
        r"^(\s*)output_dir: .*$",
        r"\1output_dir: runs/park6_3d_2026-11-01_transport_ledger/park6_T879_3d/T879",
        "output_dir",
    )
    # run shorter: 150 s -> 40 s
    text = sub_once(text, r"^(\s*)endTime: .*$", r"\1endTime: 40.0", "endTime")
    # zero every reaction rate (A: 1.08e10 etc.) - keeps species transport, kills chemistry
    text, n = re.subn(r"^(\s*)A: [0-9.eE+-]+$", r"\1A: 0.0", text, flags=re.MULTILINE)
    print(f"A: zeroed in {n} reaction entries")
    if n < 5:
        raise SystemExit(f"only {n} reaction rates zeroed - refusing")
    # uniform gas charge: tar 1.0 everywhere (add right after the wood entry)
    text = sub_once(
        text,
        r"^(\s*)wood:\n\s+zone: wood_particle\n\s+value: ([0-9.eE+-]+)$",
        r"\1wood:\n\1  zone: wood_particle\n\1  value: \2\n\1tar:\n\1  zone: ALL\n\1  value: 1.0",
        "tar charge",
    )
    # vtk / checkpoint roots: this leg must not touch (or `clear: true`-wipe) the campaign arms
    for suffix in ("vtk_879", "ckpt_879"):
        text = sub_once(
            text,
            rf"^(\s*)path: .*{suffix}$",
            rf"\1path: runs/park6_3d_2026-11-01_transport_ledger/park6_T879_3d/{suffix}",
            suffix,
        )

    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
