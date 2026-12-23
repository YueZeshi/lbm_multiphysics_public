"""Build six-reaction (Park 2010 Table 10, published values) variants of the
OF-input-aligned Park3 legs, changing **only** ``chemicalProperties.reactions``.

Role:
    Read ``configs/park3_ofaligned_2026-10-28/T<T>.yaml`` (OF-aligned model-3
    three-reaction leg) and emit two configs that keep every physical property
    byte-identical:

    * ``T<T>_m3latest.yaml`` -- verbatim copy except the output paths, used as the
      like-for-like baseline re-run on the current solver tree;
    * ``T<T>_park6.yaml`` -- the same thing with the reaction block swapped for the
      Park 2010 *proposed* six-reaction scheme (Table 10, published A/Ea/dH, i.e.
      ``R6_tar_to_syngas`` A = 4.28e6, **not** the old 2.14e5 calibration).

    Species (wood / intermediate / char / tar / syngas / N2 / H2O / moisture),
    their mole masses, Sutherland viscosity, diffusivity, solid k/cp, radiation,
    geometry, BCs and the drying reaction are all left untouched.

Callers:
    ``scripts/experiments/run_park6_ofaligned.py`` (serial runner);
    manual re-check: ``python scripts/experiments/build_park6_ofaligned.py --check``.

Usage:
    python scripts/experiments/build_park6_ofaligned.py            # six temps
    python scripts/experiments/build_park6_ofaligned.py --temps 879
    python scripts/experiments/build_park6_ofaligned.py --check    # verify only

Exit codes: 0 ok, 1 mismatch (assertion) / 2 unreadable base config.
"""
import argparse
import difflib
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = ROOT / "configs" / "park3_ofaligned_2026-10-28"
OUT_DIR = ROOT / "configs" / "park6_ofaligned_2026-10-29"
RUN_ROOT = "runs/park6_ofaligned_2026-10-29"
ALL_TEMPS = ("633", "688", "736", "783", "831", "879")

# Park 2010 Table 10 -- proposed six-reaction scheme, published values.
# Order matters only for readability; the solver reads each entry independently.
PARK6_REACTIONS = """  reactions:
  - name: R1_wood_to_tar
    equation: wood => tar
    rate-constant:
      A: 10800000000.0
      b: 0.0
      Ea: 148000.0
    deltaH: 80000
    unit: mass-based
    kinetics: mass-based
  - name: R2_wood_to_syngas
    equation: wood => syngas
    rate-constant:
      A: 4380000000.0
      b: 0.0
      Ea: 152700.0
    deltaH: 80000
    unit: mass-based
    kinetics: mass-based
  - name: R3_wood_to_intermediate
    equation: wood => intermediate
    rate-constant:
      A: 3750000.0
      b: 0.0
      Ea: 111700.0
    deltaH: 80000
    unit: mass-based
    kinetics: mass-based
  - name: R4_intermediate_to_char
    equation: intermediate => char
    rate-constant:
      A: 13800000000.0
      b: 0.0
      Ea: 161000.0
    deltaH: -300000
    unit: mass-based
    kinetics: mass-based
  - name: R5_tar_to_char
    equation: tar => char
    rate-constant:
      A: 100000.0
      b: 0.0
      Ea: 108000.0
    deltaH: -42000
    unit: mass-based
    kinetics: mass-based
  - name: R6_tar_to_syngas
    equation: tar => syngas
    rate-constant:
      A: 4280000.0
      b: 0.0
      Ea: 108000.0
    deltaH: -42000
    unit: mass-based
    kinetics: mass-based
"""

MODEL3_NAMES = (
    "M1_wood_to_tar",
    "M2_wood_to_intermediate",
    "M3_intermediate_to_char_gas",
    "D0_drying",
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _render(text: str, temp: str, tag: str) -> str:
    """Copy ``text`` with only the run identity / output paths retargeted."""
    new = text
    reps = [
        (f"  name: park3_T{temp}_ofaligned", f"  name: park3_T{temp}_{tag}", 1),
        (
            "runs/park3_ofaligned_2026-10-28/",
            f"{RUN_ROOT}/{tag}_T{temp}/",
            -1,
        ),
    ]
    for old, replacement, expected in reps:
        count = new.count(old)
        if expected >= 0 and count != expected:
            raise SystemExit(
                f"[park6] T{temp} {tag}: '{old}' occurs {count}x, expected {expected}"
            )
        if count == 0:
            raise SystemExit(f"[park6] T{temp} {tag}: '{old}' not found")
        new = new.replace(old, replacement)
    return new


def _swap_reactions(text: str, temp: str) -> str:
    start = text.find("\n  reactions:\n")
    if start < 0:
        raise SystemExit(f"[park6] T{temp}: no reactions block")
    start += 1
    end = text.find("\ngeometry:\n", start)
    if end < 0:
        raise SystemExit(f"[park6] T{temp}: no geometry after reactions")
    block = text[start:end]
    # Keep the drying reaction verbatim (moisture is zero for these macro-TGA
    # initial conditions, but keeping it is part of "one variable only").
    drying_at = block.find("  - name: D0_drying")
    if drying_at < 0:
        raise SystemExit(f"[park6] T{temp}: drying reaction missing")
    drying = block[drying_at:]
    return text[:start] + PARK6_REACTIONS + drying + text[end:]


def _decommented(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        out.append(line.rstrip())
    return out


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build(temp: str, check_only: bool) -> dict:
    base_path = BASE_DIR / f"T{temp}.yaml"
    try:
        base = _read(base_path)
    except OSError as exc:  # pragma: no cover - operator error
        raise SystemExit(f"[park6] cannot read {base_path}: {exc}")

    m3 = _render(base, temp, "m3latest")
    park6 = _render(_swap_reactions(base, temp), temp, "park6")
    if "D0_drying" not in park6 or park6.count("D0_drying") != 1:
        raise SystemExit(f"[park6] T{temp}: drying reaction not preserved exactly once")
    if park6.count("A: 4280000.0") != 1:
        raise SystemExit(f"[park6] T{temp}: R6 A=4.28e6 not written exactly once")

    m3_path = OUT_DIR / f"T{temp}_m3latest.yaml"
    p6_path = OUT_DIR / f"T{temp}_park6.yaml"
    report = {
        "temp": temp,
        "base_sha256": _sha(base),
        "m3_sha256": _sha(m3),
        "park6_sha256": _sha(park6),
        "m3_only_paths_changed": _decommented(m3) == [
            line.replace("runs/park3_ofaligned_2026-10-28/", f"{RUN_ROOT}/m3latest_T{temp}/")
            .replace(f"name: park3_T{temp}_ofaligned", f"name: park3_T{temp}_m3latest")
            for line in _decommented(base)
        ],
        "park6_vs_m3_diff_lines": [
            line
            for line in difflib.unified_diff(
                _decommented(m3), _decommented(park6), "m3latest", "park6", lineterm="", n=0
            )
            if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
        ],
    }
    if not check_only:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        m3_path.write_text(m3, encoding="utf-8", newline="\n")
        p6_path.write_text(park6, encoding="utf-8", newline="\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--temps", nargs="+", default=list(ALL_TEMPS))
    ap.add_argument("--check", action="store_true", help="verify without writing")
    args = ap.parse_args(argv)

    ok = True
    for temp in args.temps:
        if temp not in ALL_TEMPS:
            print(f"[park6] unknown temp {temp!r}; expected one of {ALL_TEMPS}")
            return 2
        rep = build(temp, args.check)
        changed = rep["m3_only_paths_changed"]
        swap = rep["park6_vs_m3_diff_lines"]
        n_plus = sum(1 for line in swap if line.startswith("+"))
        n_minus = sum(1 for line in swap if line.startswith("-"))
        print(f"[park6] T{temp}: base={rep['base_sha256'][:12]} "
              f"m3={rep['m3_sha256'][:12]} park6={rep['park6_sha256'][:12]}")
        print(f"[park6] T{temp}: m3 changed only name/output paths: {changed}")
        print(f"[park6] T{temp}: park6 vs m3 de-commented diff "
              f"+{n_plus}/-{n_minus} lines (expect the reaction block only)")
        ok = ok and changed and (n_plus + n_minus) > 0
    if not ok:
        print("[park6] REFUSED: base config not in the expected shape")
        return 1
    print(f"[park6] OK — {'checked' if args.check else 'written'} "
          f"{len(args.temps)} temps into {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
