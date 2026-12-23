"""Build a matched ax/3D judging pair for one temperature at a short horizon.

Both source configs are the 150 s same-caliber twins (`T{T}_park6_dar1e7_e150_narrow.yaml`
for ax and `parity/T{T}_park6_3d_parity.yaml` for 3D), so the caliper is inherited rather
than re-typed.  Only four things change: the horizon, the name, the four output paths and
the sampling directory.

Usage:
    python scripts/experiments/make_park6_short_pair.py --tag T633 --end 30

Guards (R16 / the 2026-11-15 shared-path incident): exactly one `endTime:` line, exactly
one top-level `name:`, exactly three `path:` lines and one `output_dir:` rewritten, and the
sampling item count must survive unchanged; the generator prints what it produced.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

AX_SRC = "configs/park6_ax_dar1e7_2026-11-02/{tag}_park6_dar1e7_e150_narrow.yaml"
TD_SRC = "configs/park6_3d_2026-11-01/parity/{tag}_park6_3d_parity.yaml"
AX_DST = "configs/park6_ax_dar1e7_2026-11-02/{tag}_park6_dar1e7_probe{end}s_judge.yaml"
TD_DST = "configs/park6_3d_2026-11-01/parity/{tag}_park6_3d_probe{end}s_judge.yaml"


def count_items(text: str) -> int:
    return len(re.findall(r"^  - type: ", text, flags=re.MULTILINE))


def rewrite(src: Path, dst: Path, *, name: str, tree: str, end: float, samp: str) -> None:
    text = src.read_text(encoding="utf-8")
    items_before = count_items(text)

    end_hits = re.findall(r"^(\s*)endTime:\s*[0-9.]+\s*$", text, flags=re.MULTILINE)
    if len(end_hits) != 1:
        raise SystemExit(f"{src}: expected exactly one endTime line, found {len(end_hits)}")
    text = re.sub(r"^(\s*)endTime:\s*[0-9.]+\s*$",
                  lambda m: f"{m.group(1)}endTime: {end:.1f}",
                  text, count=1, flags=re.MULTILINE)

    name_hits = re.findall(r"^  name: .+$", text, flags=re.MULTILINE)
    if len(name_hits) != 1:
        raise SystemExit(f"{src}: expected exactly one top-level name, found {len(name_hits)}")
    text = re.sub(r"^  name: .+$", f"  name: {name}", text, count=1, flags=re.MULTILINE)

    # Three sinks (vtk / checkpoint / snapshot) carry `path:`.  They must be rewritten BY
    # POSITION: a loop that calls re.sub(count=1) three times rewrites the SAME first line
    # three times, leaving checkpoint and snapshot pointing at the archived campaign tree --
    # that is how the 2026-11-15 21:00 T633 leg banked checkpoints into
    # runs/park6_ax_2026-11-02_dar1e7_narrow/park6_T633/ckpt_T633 (devlog e-2026-11-15-27).
    suffixes = ["vtk", "ckpt", "snap"]
    seen = {"n": 0}

    def _path_repl(m: re.Match) -> str:
        idx = seen["n"]
        if idx >= len(suffixes):
            raise SystemExit(f"{src}: more than 3 path: lines")
        seen["n"] = idx + 1
        return f"{m.group(1)}path: {tree}/{suffixes[idx]}"

    text = re.sub(r"^(\s*)path:\s*\S+\s*$", _path_repl, text, flags=re.MULTILINE)
    if seen["n"] != 3:
        raise SystemExit(f"{src}: expected 3 path: lines, rewrote {seen['n']}")
    for suffix in suffixes:
        if f"path: {tree}/{suffix}" not in text:
            raise SystemExit(f"{src}: {tree}/{suffix} missing after the rewrite")

    if len(re.findall(r"^\s*output_dir:\s*\S+\s*$", text, flags=re.MULTILINE)) != 1:
        raise SystemExit(f"{src}: expected exactly one output_dir line")
    text = re.sub(r"^(\s*)output_dir:\s*\S+\s*$",
                  lambda m: f"{m.group(1)}output_dir: {tree}/{samp}",
                  text, count=1, flags=re.MULTILINE)

    # Caliber: 3D MUST weight the band book by solid (volume_weighting: cell NaNs on 3D,
    # see devlog 2026-11-15 e-03).  The ax twins inherit their parent, which does not carry
    # the key, so the ax side is armed here -- otherwise the pair compares two different
    # band books (worth +8.9 K on ax at 30 s, README §8.7).
    if "bandVolumeWeighting" not in text:
        tamb = re.findall(r"^(\s*)Tambient:\s*[0-9.eE+-]+\s*$", text, flags=re.MULTILINE)
        if len(tamb) != 1:
            raise SystemExit(f"{src}: expected exactly one Tambient line to anchor the band book, "
                             f"found {len(tamb)}")
        text = re.sub(r"^(\s*)Tambient:\s*[0-9.eE+-]+\s*$",
                      lambda m: m.group(0) + "\n" + m.group(1) +
                      "bandVolumeWeighting: solid  # armed to match 3D (arm lock, e-03)",
                      text, count=1, flags=re.MULTILINE)
    if len(re.findall(r"^\s*bandVolumeWeighting:\s*solid\s*(?:#.*)?$", text, flags=re.MULTILINE)) != 1:
        raise SystemExit(f"{src}: bandVolumeWeighting: solid is missing or duplicated after the rewrite")

    items_after = count_items(text)
    if items_after != items_before:
        raise SystemExit(f"{src}: sampling items changed {items_before} -> {items_after}")

    # Every output sink must live under the assigned tree.  Without this, a stale archived
    # path silently receives the new leg's checkpoints (shared-output incident, twice).
    sinks = re.findall(r"^\s*(?:path|output_dir):\s*(\S+)\s*$", text, flags=re.MULTILINE)
    if len(sinks) != 4:
        raise SystemExit(f"{src}: expected 4 output sinks, found {len(sinks)}")
    stray = [s for s in sinks if not s.startswith(tree + "/")]
    if stray:
        raise SystemExit(f"{src}: output sinks outside {tree}: {stray}")

    dst.write_text(text, encoding="utf-8", newline="\n")
    probes = re.findall(r"^    name: (\S+)$", text, flags=re.MULTILINE)
    print(f"{dst}: end={end:g} items={items_after} probes={len(probes)} tree={tree}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. T633")
    ap.add_argument("--end", type=float, required=True, help="physical horizon in seconds")
    args = ap.parse_args()
    tag, end = args.tag, args.end

    rewrite(Path(AX_SRC.format(tag=tag)),
            Path(AX_DST.format(tag=tag, end=f"{end:g}")),
            name=f"park3_{tag}_ax{end:g}_judge",
            tree=f"runs/park6_six/{tag}_ax{end:g}",
            end=end, samp=tag)
    rewrite(Path(TD_SRC.format(tag=tag)),
            Path(TD_DST.format(tag=tag, end=f"{end:g}")),
            name=f"park6_{tag}_3d{end:g}_judge",
            tree=f"runs/park6_six/{tag}_3d{end:g}",
            end=end, samp=tag)


if __name__ == "__main__":
    main()
