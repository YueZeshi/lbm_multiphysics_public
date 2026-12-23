"""Build the ``TS.S`` / ``TF.S`` global-integral diagnostic pair (3D poly twin + ax narrow).

Role:
    Reproduce the total-solid-energy judgement of ``tests/docs/experiments/park6_3d_2026-11-01/README.md``
    §7.4 (defect ⑦ independent check): the 3D twin and the drag-matched ax reference both sample
    ``Σ TS.S·dV`` and ``Σ TF.S·dV`` as ``global_integral`` items, over a 12 s window, so the two books can be
    compared by their RELATIVE rise (the ax ring volume and the 3D cell volume then cancel).

Callers:
    Manual: ``python scripts/experiments/make_park6_energy_diag.py`` then run both legs with
    ``src/cli.py -c configs/park6_3d_2026-11-01/_probe_energy_3d.yaml`` and
    ``src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/_probe_energy_ax.yaml``; compare with
    ``scripts/experiments/compare_park6_energy_diag.py``.

Config surgery follows R50 (read-modify-write text, every substitution asserts its hit count); the generated
probe configs are scratch (regenerable) and land next to their parents, while the sampling goes to the
gitignored ``runs/_probe_energydiag/`` tree.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SRC_3D = ROOT / "configs/park6_3d_2026-11-01/variants/T879_park6_3d_end50_dar1e07_w50poly.yaml"
SRC_AX = ROOT / "configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_narrow.yaml"
OUT_3D = ROOT / "configs/park6_3d_2026-11-01/_probe_energy_3d.yaml"
OUT_AX = ROOT / "configs/park6_ax_dar1e7_2026-11-02/_probe_energy_ax.yaml"

END = "12.0"


def sub1(text: str, pattern: str, repl: str) -> str:
    """Apply one substitution and fail loudly unless it matched exactly once."""
    out, n = re.subn(pattern, repl, text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"pattern {pattern!r} matched {n} times (expected 1)")
    return out


def patch(src: Path, out: Path, out_dir: str, name: str) -> None:
    """Rewrite ``endTime``/``output_dir``/``name`` and prepend the two temperature integrals."""
    text = src.read_text(encoding="utf-8")
    text = sub1(text, r"^(\s*endTime:\s*)\S+\s*$", rf"\g<1>{END}")
    text = sub1(text, r"^(\s*output_dir:\s*)\S+\s*$", rf"\g<1>{out_dir}")
    text = sub1(text, r"^(\s*name:\s*)\S+\s*$", rf"\g<1>{name}")
    # Prepend the two integrals, copying the list indentation of the existing ``items:`` block.
    anchor = re.search(r"^(?P<ind>[ \t]*)items:\n", text, flags=re.M)
    if anchor is None:
        raise SystemExit("no sampling items block")
    tail = text[anchor.end():]
    first_item = re.search(r"^(?P<dash>[ \t]*)- type:", tail, flags=re.M)
    if first_item is None:
        raise SystemExit("no item entries after items:")
    dash = first_item.group("dash")
    items = (
        f"{dash}- type: global_integral\n"
        f"{dash}  field: TS.S\n"
        f"{dash}- type: global_integral\n"
        f"{dash}  field: TF.S\n"
    )
    text = text[: anchor.end()] + items + text[anchor.end():]
    out.write_text(text, encoding="utf-8")


def main() -> int:
    """Write both probe configs and report their paths."""
    patch(SRC_3D, OUT_3D, "runs/_probe_energydiag/park6_T879_3d/T879", "park3_T879_energy_diag_3d")
    patch(SRC_AX, OUT_AX, "runs/_probe_energydiag/park6_T879_ax/T879", "park3_T879_energy_diag_ax")
    print(f"wrote {OUT_3D.relative_to(ROOT)}")
    print(f"wrote {OUT_AX.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
