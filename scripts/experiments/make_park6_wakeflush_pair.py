"""Build the 4x-inlet wake-flush pair (879 K, 150 s) from the two judge calipers.

Purpose: the post-ignition 3D-vs-ax divergence (surface +151 K at 150 s) has been
attributed to the box wake (recirculation behind the sphere, heated by four hot
walls, not flushed at 0.01 m/s) rather than to a bookkeeping difference.  If both
formats converge when the inlet flushes the wake, the mechanism is proven; if the
gap survives a 4x flush, the attribution is wrong.

Writes:
  configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_u04.yaml
  configs/park6_3d_2026-11-01/parity/T879_park6_3d_lam184_150s_u04.yaml

Line surgery only (R50): utf-8, LF preserved, every replacement asserted; the three
`path:` sinks and `output_dir:` are each rewritten exactly once to their own tree
(the 2026-11-15 shared-path incidents came from rewriting `path:` three times with
`count=1`, which hits the same first line).
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

CASES = [
    {
        "src": "configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge.yaml",
        "dst": "configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_u04.yaml",
        "name_old": "  name: T879_ax150_bwsolid_judge",
        "name_new": "  name: T879_ax150_bwsolid_judge_u04",
        "vel_line": 293,  # 0-based: `      - 0.01` (z component of the `down` inlet)
        "tree": "runs/park6_wakeflush/axisym_u04",
    },
    {
        "src": "configs/park6_3d_2026-11-01/parity/T879_park6_3d_lam184_150s.yaml",
        "dst": "configs/park6_3d_2026-11-01/parity/T879_park6_3d_lam184_150s_u04.yaml",
        "name_old": "  name: park6_T879_3d_lam184_150s",
        "name_new": "  name: park6_T879_3d_lam184_150s_u04",
        "vel_line": 287,  # 0-based: `      - 0.01` (z component of the `forward` inlet)
        "tree": "runs/park6_wakeflush/three_d_u04",
    },
]

VEL_NEW = "- 0.04"


def build(case: dict) -> tuple[int, int]:
    src = ROOT / case["src"]
    dst = ROOT / case["dst"]
    text = src.read_text(encoding="utf-8")
    assert "\r\n" not in text, f"{src.name}: CRLF found, this repo keeps LF"
    lines = text.split("\n")

    # 1) inlet velocity, pinned by line number
    old = lines[case["vel_line"]]
    assert old.strip() == "- 0.01", f"{src.name}: line {case['vel_line'] + 1} is {old!r}"
    lines[case["vel_line"]] = old.replace("- 0.01", VEL_NEW)

    # 2) top-level name
    hits = [i for i, ln in enumerate(lines) if ln == case["name_old"]]
    assert len(hits) == 1, f"{src.name}: name line hit {len(hits)} times"
    lines[hits[0]] = case["name_new"]

    # 3) three `path:` sinks, in file order vtk / ckpt / snap
    tree = case["tree"]
    order = ["vtk", "ckpt", "snap"]
    seen = {"n": 0}

    def path_repl(match: re.Match) -> str:
        idx = seen["n"]
        seen["n"] += 1
        assert idx < 3, f"{src.name}: more than three `path:` lines"
        return f"{match.group(1)}{tree}/{order[idx]}"

    lines = [re.sub(r"^(\s*path: )\S.*$", path_repl, ln) for ln in lines]
    assert seen["n"] == 3, f"{src.name}: rewrote {seen['n']} `path:` lines, expected 3"

    # 4) sampling output_dir (one line, may sit anywhere after `sampling:`)
    out = [i for i, ln in enumerate(lines) if ln.lstrip().startswith("output_dir:")]
    assert len(out) == 1, f"{src.name}: output_dir hit {len(out)} times"
    indent = lines[out[0]].split("output_dir:")[0]
    lines[out[0]] = f"{indent}output_dir: {tree}"

    # 5) no sink may still point at an archived campaign tree
    body = "\n".join(lines)
    for bad in ("runs/park6_probe30s/", "runs/park6_judge150/", "runs/park6_3d_2026-11-01_parity/"):
        assert bad not in body, f"{src.name}: stale sink prefix {bad} survives"

    dst.write_text("\n".join(lines), encoding="utf-8")
    return seen["n"], 1


def main() -> int:
    for case in CASES:
        n_paths, n_out = build(case)
        print(f"OK {case['dst']}: {n_paths} path sinks + {n_out} output_dir -> {case['tree']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
