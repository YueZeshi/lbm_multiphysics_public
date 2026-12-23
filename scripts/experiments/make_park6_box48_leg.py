"""Build the 48 mm (flow-area-matched) 3D box leg for the 30 s depth ladder.

The ax reference is a 26.5 mm-radius tube: pi*26.5^2 = 2206 mm^2.  A 48 mm square
duct is 2304 mm^2 (+4.4 %), and at the sphere latitude 2304 - pi*12.7^2 = 1797 mm^2
against the ax annulus pi*(26.5^2 - 12.7^2) = 1698 mm^2 (+5.8 %).  That is far closer
than the 53 mm campaign box (+27 %).  Purpose: price the enclosure cross-section.

Every replacement is pinned to a line number, because a value-only rule once rewrote a
NASA7 cp coefficient (0.053116722711274) instead of the geometry.
"""

from __future__ import annotations

from pathlib import Path

SRC = Path("configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_dyn_euck.yaml")
DST = Path("_tmp/probe3d_box48_30s_clean.yaml")
TAG = "three_d_box48_30s"

lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)
assert lines[22].strip() == "geometry:", lines[22]
assert lines[23].strip() == "- 0.053" and lines[24].strip() == "- 0.053", (lines[23], lines[24])
lines[23] = "  - 0.048\n"
lines[24] = "  - 0.048\n"

assert lines[205].strip() == "center:", lines[205]
assert lines[206].strip() == "- 0.0265" and lines[207].strip() == "- 0.0265", lines[205:208]
lines[206] = "    - 0.024\n"
lines[207] = "    - 0.024\n"

paths = 0
for i, line in enumerate(lines):
    if line.lstrip().startswith("path:") or line.lstrip().startswith("output_dir:"):
        lines[i] = line.replace("three_d_dyn_euck", TAG)
        paths += 1
    if line.strip() == "name: park6_T879_3d_probe30s_dyn_euck":
        lines[i] = "  name: park6_T879_3d_probe30s_box48\n"
assert paths == 4, paths

# sampling locations: every remaining "- 0.0265" is a probe x/y pair
replaced = 0
for i, line in enumerate(lines):
    if line.strip() == "- 0.0265":
        lines[i] = line.replace("0.0265", "0.024")
        replaced += 1
assert replaced >= 28, replaced
assert not any("0.0265" in ln for ln in lines), [ln for ln in lines if "0.0265" in ln]

DST.write_text("".join(lines), encoding="utf-8", newline="\n")
# sanity: the NASA7 coefficient must survive
assert "0.053116722711274" in DST.read_text(encoding="utf-8")
print(f"wrote {DST} ({len(lines)} lines, 4 paths, {replaced} probe coords)")
