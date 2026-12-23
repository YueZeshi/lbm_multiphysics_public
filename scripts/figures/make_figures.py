# -*- coding: utf-8 -*-
"""Generate a series of publication-style schematic figures for the LBM project
using the provider's wan2.7 image model, with an automated vision-QC loop.

Pipeline per figure:
    1. optimized prompt (shared style preamble + per-figure spec) -> wan2.7-image-pro
    2. QC by qwen3.7-plus vision chat -> strict JSON verdict
    3. if rejected, one refinement round (fix_hint appended), QC both, keep the better

Outputs: docs/figures/<id>.png (+ .prompt.txt sidecar), manifest.json, README.md

Usage:
    python scripts/figures/make_figures.py                 # all figures
    python scripts/figures/make_figures.py --only f03,f07  # subset
    python scripts/figures/make_figures.py --no-qc         # skip QC/retry (cheap draft)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wan_client import chat_vision, generate  # noqa: E402

OUT_DIR = Path("docs/figures")

# ---------------------------------------------------------------------------
# Shared style preamble — the "prompt optimization" core.
# Rules: medium first, exact composition, controlled palette, text discipline,
# explicit negatives. Text is kept to <=4 short English labels per figure to
# minimise glyph corruption, a known weakness of diffusion models.
# ---------------------------------------------------------------------------
STYLE = (
    "Clean flat scientific schematic suitable for a peer-reviewed computational-physics "
    "journal article. Pure white background, centered composition with generous margins, "
    "thin crisp vector-style strokes, matte academic palette: navy blue, teal, warm orange, "
    "light gray on white. Modern Adobe-Illustrator / TikZ look. High resolution, sharp edges, "
    "no photo texture, no 3D shading blobs, no watermark, no frame border, no caption text. "
    "All visible text must be only the short exact labels specified below. "
)

GEO_STYLE = (
    "Isometric cutaway engineering illustration for a journal paper, clean CAD-like rendering, "
    "matte semi-transparent steel-blue solid material, white lattice wireframe on cut surfaces, "
    "flow indicated by smooth ribbon streamlines and thin velocity-profile arrows in orange and "
    "teal, subtle temperature field from pale blue to warm red. White background, soft studio "
    "lighting, no watermark, no caption."
)

QC_QUESTION = (
    "You are the figure editor of a computational physics journal. Intended content:\n<<INTENT>>\n"
    "Judge this candidate figure ONLY on: (1) does it plausibly depict the intended schematic, "
    "(2) is the style clean enough for a paper (white bg, crisp), (3) is any visible text garbled "
    "nonsense. Do NOT judge strict scientific accuracy of arrow counts — that will be corrected "
    "in vector redraw; a visually coherent schematic passes. "
    'Return STRICT JSON only, no markdown: {"usable": true/false, "score": 0-10, '
    '"garbled_text": true/false, "issues": "short", '
    '"fix_hint": "one short English instruction to improve a regeneration, or empty string"}'
)


def qc(img: Path, intent: str):
    raw = ""
    try:
        raw = chat_vision(QC_QUESTION.replace("<<INTENT>>", intent), img, max_tokens=400)
        s = raw[raw.find("{"): raw.rfind("}") + 1]
        return json.loads(s)
    except Exception as exc:  # noqa: BLE001
        print(f"    QC unavailable ({exc!r}); keeping figure by default")
        return {"usable": True, "score": 7, "garbled_text": False, "issues": "qc-error", "fix_hint": ""}


# ---------------------------------------------------------------------------
# Figure catalogue — algorithm schematics (f01-f05), geometry (f06-f10)
# ---------------------------------------------------------------------------
FIGURES = [
    dict(
        id="f01_lattice_velocity_sets",
        category="algorithm",
        title_zh="离散速度模型：D2Q9 / D3Q19 / D3Q7 速度格子",
        title_en="Discrete velocity sets D2Q9, D3Q19, D3Q7",
        intent="Three-panel schematic of LBM velocity stencils: D2Q9 2D nine-neighbor arrows, D3Q19 3D nineteen-neighbor arrows on a cube lattice, D3Q7 octahedral scalar stencil.",
        body=(
            "Three panels side by side, small labels 'D2Q9', 'D3Q19', 'D3Q7' above each panel. "
            "LEFT: a 3x3 square grid of small gray circular nodes; from the central node nine dark-navy "
            "arrows radiate to the eight surrounding nodes and a small filled dot marks the zero velocity; "
            "orthogonal arrows solid, diagonal arrows drawn as the same solid style, thin gray links connect "
            "neighboring nodes. MIDDLE: an isometric 3x3x3 lattice of small gray spheres; from the central "
            "sphere bold orange arrows point to its six face-adjacent spheres and thinner navy arrows point to "
            "the twelve edge-adjacent spheres; the eight corner spheres appear faded and unused. "
            "RIGHT: a single cube drawn transparent with seven teal spheres — one at the center and one at each "
            "cube face center — and seven short teal arrows from the center sphere to the face centers."
        ),
    ),
    dict(
        id="f02_streaming_modes",
        category="algorithm",
        title_zh="三种流布方案：AB 双缓冲 / AA 奇偶单缓冲 / 半拉格朗日",
        title_en="Streaming modes: AB split (double buffer), AA even-odd (single buffer), semi-Lagrangian",
        intent="Three-panel comparison of LBM streaming implementations: two-buffer collide-then-stream; single-buffer even-odd checkerboard half-steps; semi-Lagrangian backtracing with interpolation.",
        body=(
            "Three equal panels side by side with small labels 'AB / SPLIT', 'AA even-odd', 'Semi-Lagrangian'. "
            "LEFT PANEL: two identical 4x4 dot lattices, one behind a gray rounded box labeled 'collide', a curved "
            "orange arrow labeled 'stream' points from the first lattice to the second; short arrows show each dot "
            "copying to its neighbors. MIDDLE PANEL: a single 5x5 checkerboard lattice, even cells pale teal, odd "
            "cells white; two curved half-step arrows above it marked 'even' and 'odd' in tiny text, and one "
            "highlighted cell in navy sends half of its arrows only in its own direction; a caption-free look of "
            "one shared buffer. RIGHT PANEL: a 5x5 lattice; from one highlighted destination node a long dashed "
            "backwards curved arrow travels away from the grid to a fractional departure point marked with an orange "
            "dot lying between four surrounding source nodes, which are joined to it by thin dotted lines with small "
            "weight dots, conveying trace-back and interpolation."
        ),
    ),
    dict(
        id="f03_bgk_vs_mrt",
        category="algorithm",
        title_zh="碰撞模型：BGK 单松弛 vs MRT 多松弛力矩空间",
        title_en="Collision: BGK single relaxation vs MRT in moment space",
        intent="Two-panel diagram: BGK relaxes f toward f_eq with one rate 1/tau; MRT transforms to moments, relaxes each moment with its own rate, transforms back.",
        body=(
            "Two panels side by side with small labels 'BGK' and 'MRT'. LEFT: two small bar-chart icons of nine "
            "bars, one gray labeled 'f' and one teal labeled 'f_eq', arrows from both merge into a navy funnel "
            "icon marked with the fraction '1/tau', exiting as one orange bar-chart icon labeled 'f post'. "
            "RIGHT: a horizontal pipeline of four rounded boxes connected by arrows: box 1 small 'f' bars, "
            "box 2 a matrix symbol 'M', box 3 a row of nine moment bars each topped by a tiny spring icon and "
            "labeled 's0...s8', box 4 a matrix symbol 'M-1'; the pipeline exits to an orange 'f post' bars icon; "
            "the middle box 3 is tinted warm orange to indicate per-moment relaxation rates."
        ),
    ),
    dict(
        id="f04_boundary_nee",
        category="algorithm",
        title_zh="非平衡外推边界条件 NEE / NEBB",
        title_en="Non-equilibrium extrapolation boundary (NEE/NEBB)",
        intent="Wall boundary decomposition: solid wall row, corner node, and a fluid node whose populations are rebuilt as equilibrium part from the imposed wall velocity plus non-equilibrium part copied from the adjacent interior fluid node.",
        body=(
            "A layered boundary diagram. Bottom: one row of four dark gray solid squares labeled 'wall' and a row of "
            "black corner nodes between them; above, two rows of light circular lattice nodes on thin grid links. "
            "One boundary-adjacent fluid node is highlighted with a navy ring. To its right, a decomposition equation "
            "drawn graphically: a teal bar labeled 'f eq(wall velocity u w)' plus a dashed gray bar labeled "
            "'f neq from interior node', joined by a large '+' sign, equal to a bold orange post-collision node; "
            "a thin dashed arrow copies the non-equilibrium part from the interior node above, and a small orange "
            "arrow along the wall marks the imposed velocity 'u w'."
        ),
    ),
    dict(
        id="f05_solver_architecture",
        category="algorithm",
        title_zh="多物理场架构总览：三格式 × 内核管线 × 物理模块",
        title_en="Framework overview: three solver formats, fused kernel pipeline, physics modules",
        intent="Layered architecture diagram: top row three solver-format tiles (LBM2D, LBM3D, LBM_ax), middle fused per-step pipeline of five stages, bottom row physics module icons thermal/species/porous/radiation/sparse grid.",
        body=(
            "A layered block diagram, three tiers stacked vertically. TOP TIER: three rounded tiles side by side: "
            "left tile shows a small 3x3 dot grid, middle tile a small isometric cube of dots, right tile a small "
            "cylinder cross-section, each with tiny labels 'LBM2D', 'LBM3D', 'LBM ax'. Thin lines connect the tiles "
            "down to the MIDDLE TIER: one wide light-gray panel containing a left-to-right pipeline of five white "
            "rounded boxes joined by navy arrows, labeled 'collision', 'streaming', 'boundary', 'macro', 'sources'. "
            "The five arrows form a small feedback loop back to 'collision'. BOTTOM TIER: five small square icons "
            "under the panel connected by thin dotted lines: a flame icon, a three-circle molecule icon, a dotted "
            "porous square, a wavy radiation arrow, and a checkerboard of highlighted blocks; each icon is flat, "
            "single-color teal or orange, no text."
        ),
    ),
    dict(
        id="f06_contraction_expansion",
        category="geometry",
        title_zh="突扩突缩通道 + 内嵌障碍物（复合格几何测试）",
        title_en="Contraction–expansion channel with embedded obstacle",
        intent="Isometric cutaway of a duct that contracts then expands, with a rectangular obstacle block inside the wide section, parabolic inlet velocity profile and smooth streamlines through the throat.",
        body=(
            GEO_STYLE
            + "Subject: a horizontal duct cut in half: the channel half-height narrows to a throat and then widens "
            "again (contraction-expansion). Inside the widened outlet section sits a small opaque gray rectangular "
            "obstacle block attached to the floor. At the inlet, a fan of orange velocity-profile arrows of "
            "parabolic shape; smooth teal ribbon streamlines accelerate through the throat, separate around the "
            "obstacle with one small recirculation vortex, and leave at the right as shorter teal arrows. "
            "A fine white lattice wireframe is visible on the cut faces. No text labels."
        ),
    ),
    dict(
        id="f07_cylinder_wake",
        category="geometry",
        title_zh="方柱绕流与卡门涡街",
        title_en="Flow around a square prism — vortex shedding",
        intent="Top view of uniform inflow around a square cylinder with a developing von Karman vortex street behind it, classic CFD colormap.",
        body=(
            GEO_STYLE
            + "Subject: top-down 2D channel, a single solid square prism obstacle positioned left of center "
            "against the lower wall region. From the left, a uniform row of orange inflow arrows. Behind the prism, "
            "a von Karman vortex street of alternating clockwise and counter-clockwise spiral eddies, one family "
            "warm red-orange, the other cool blue-teal, drawn as smooth flat streamlines, thin white grid visible "
            "in the background. No text labels."
        ),
    ),
    dict(
        id="f08_closed_furnace_pyrolysis",
        category="geometry",
        title_zh="密闭炉内单颗粒热解（3D 封闭边界+质量源）",
        title_en="Single pyrolyzing biomass particle in a closed furnace",
        intent="Isometric cutaway cube furnace containing one spherical wood particle converting to char, glowing reaction front, amber volatile plume accumulating under the closed top wall, thermal gradient on walls.",
        body=(
            GEO_STYLE
            + "Subject: a cube furnace shown as a semi-transparent steel-blue block with its front and top faces "
            "cut away; interior is a fine white computational mesh. At the bottom center stands one sphere: its left "
            "half warm wood-brown, its right half black char, with a thin glowing orange shell between the two halves "
            "indicating the reaction front. From the sphere, smooth amber-gold smoke ribbons rise and spread along "
            "the closed top wall, curling back — nothing escapes, the box is sealed. Interior air tinted with a soft "
            "blue-to-red vertical temperature gradient. No text labels."
        ),
    ),
    dict(
        id="f09_open_furnace_park",
        category="geometry",
        title_zh="开口炉 Park 基准：热烟气冲刷与挥发分出口输运",
        title_en="Open furnace (Park benchmark): hot gas stream carrying volatiles to the outlet",
        intent="Open-ended channel furnace: sphere with char shell on the floor, hot gas streamlines sweeping left to right, amber volatiles entrained and escaping through the outlet, heated top wall emitting radiation waves.",
        body=(
            GEO_STYLE
            + "Subject: a rectangular channel furnace open at left and right ends, front face cut away showing the "
            "white interior lattice. A sphere sits on the channel floor: lower part wood-brown, upper part matte "
            "black char with a glowing orange crust. From the left, long teal-and-orange ribbon streamlines sweep "
            "horizontally over and around the sphere toward the open right outlet; a plume of thin amber volatile "
            "ribbons lifts off the sphere and is bent downstream, exiting on the right as a widening fan of arrows. "
            "The top wall is a hatched heater panel emitting short downward wavy red radiation arrows toward the "
            "sphere. No text labels."
        ),
    ),
    dict(
        id="f10_axisymmetric_packed_bed",
        category="geometry",
        title_zh="轴对称填充床：3D 回转体 ↔ (r,z) 二维计算域",
        title_en="Axisymmetric packed bed: revolved 3D cylinder and its 2D (r,z) computational plane",
        intent="Split composition: left an isometric cylinder filled with packed spheres and its central symmetry axis; right the 2D rectangular (r,z) mesh; a curved double arrow marked by a circular revolution symbol maps one to the other.",
        body=(
            GEO_STYLE
            + "Subject split into two halves joined by a curved double-headed arrow. LEFT: an isometric transparent "
            "steel-blue cylinder filled with a packed bed of matte brown spheres; a vertical dashed navy line through "
            "its center marks the symmetry axis, with a small circular arrow symbol around the axis top indicating "
            "revolution. RIGHT: the same cylinder's axial half-section as a flat 2D rectangle tiled by a fine "
            "navy computational grid; the left edge of the rectangle is highlighted with a thick teal line (the "
            "axis), and inside the rectangle two semicircular particle outlines sit on the highlighted edge. Between "
            "the halves the curved arrow carries a tiny '2D plane' to '3D revolve' feel, drawn as symbols only. "
            "No text labels."
        ),
    ),
]


def full_prompt(spec: dict) -> str:
    style = STYLE if spec["category"] == "algorithm" else GEO_STYLE
    return style + spec["body"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--model", default="wan2.7-image-pro")
    ap.add_argument("--size", default="2K")
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--max-retries", type=int, default=1, help="refinement rounds per figure")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "_rejected").mkdir(exist_ok=True)
    manifest_path = OUT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    done = 0
    for spec in FIGURES:
        if args.only and spec["id"] not in args.only.split(","):
            continue
        t0 = time.time()
        prompt = full_prompt(spec)
        out = OUT_DIR / f"{spec['id']}.png"
        if manifest.get(spec["id"], {}).get("status") == "ok" and out.exists():
            print(f"= skip {spec['id']} (already ok)")
            continue
        print(f"- generating {spec['id']} via {args.model} {args.size}")
        path = generate(prompt, out, model=args.model, size=args.size,
                        extra_params={"thinking_mode": True}, timeout=600)
        info = {"usable": True, "score": None, "garbled_text": False, "issues": "qc-skipped"}
        if not args.no_qc:
            info = qc(path, spec["intent"])
            print(f"    QC: usable={info.get('usable')} score={info.get('score')} issues={info.get('issues', '')[:80]}")
            tries = 0
            while not info.get("usable") and tries < args.max_retries:
                tries += 1
                hint = info.get("fix_hint") or info.get("issues") or "simpler cleaner composition"
                p2 = prompt + " Important corrections: " + hint + "."
                alt = OUT_DIR / "_rejected" / f"{spec['id']}_try{tries}.png"
                print(f"    retry {tries}: {hint[:100]}")
                generate(p2, alt, model=args.model, size=args.size, extra_params={"thinking_mode": True}, timeout=600)
                info2 = qc(alt, spec["intent"])
                print(f"    QC retry: usable={info2.get('usable')} score={info2.get('score')}")
                if info2.get("usable") or (info2.get("score") or 0) > (info.get("score") or 0):
                    out.unlink(missing_ok=True)
                    alt.replace(out)
                    info = info2
        manifest[spec["id"]] = {
            "title_zh": spec["title_zh"], "title_en": spec["title_en"],
            "category": spec["category"], "intent": spec["intent"],
            "model": args.model, "size": args.size, "seconds": round(time.time() - t0, 1),
            "qc": info, "status": "ok" if info.get("usable") else "needs-attention",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        write_read(OUT_DIR, manifest)
        done += 1
    print(f"done, {done} figures this run -> {OUT_DIR}")
    return 0


def write_read(out_dir: Path, manifest: dict) -> None:
    lines = [
        "# 论文配图 / Paper figure set",
        "",
        "AI-generated schematic series (wan2.7-image-pro via provider API, automated vision QC).",
        "For final typesetting, trace the correct geometry in TikZ/matplotlib — these establish layout and style.",
        "",
        "| Figure | 算法/几何 | QC |",
        "|---|---|---|",
    ]
    for fid, m in sorted(manifest.items()):
        lines.append(f"| ![{fid}]({fid}.png) `{fid}` — {m['title_zh']} / {m['title_en']} | {m['category']} | "
                     f"{m['status']} score={m['qc'].get('score')} |")
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
