"""Park model-1 (five reactions) vs model-3 (three reactions): pre-registration.

Reads the two reaction blocks straight out of the config YAMLs (no copied tables),
evaluates each Arrhenius rate at every furnace temperature and prints the derived
quantities that decide the DIRECTION of the centre overshoot before any park5 data
lands: wood consumption rate, tar consumption rate, intermediate lifetime, and the
net reaction enthalpy per kg of wood under both tar-fate bounds.

Also scans the whole six-temperature family per scheme and reports whether the
reaction parameters are identical across the family (a single-variable check: if the
six legs differ anywhere other than endTime/name/paths, the family is not a scheme
swap but a confounded batch).

Zero JIT, pure stdlib, read-only; prints ASCII only (the native console is GBK).

Usage:
    .venv/Scripts/python.exe scripts/experiments/park5_scheme_compare.py
    .venv/Scripts/python.exe scripts/experiments/park5_scheme_compare.py --m1 <cfg> --m3 <cfg>
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

R_GAS = 8.314462618  # J/mol/K
LEVELS = (633.0, 688.0, 736.0, 783.0, 831.0, 879.0)
ROOT = Path(__file__).resolve().parents[2]
BASE_M3 = "configs/ax_ofcp_T879_paperprop.yaml"
BASE_M1 = "configs/ax_ofcp_T879_park5.yaml"


def parse_reactions(path: Path) -> list[dict]:
    """Return the reactions of a config as dicts with name/equation/A/Ea/dH."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.strip() == "reactions:":
            start = i
            break
    if start is None:
        raise SystemExit(f"FAIL: no 'reactions:' block in {path}")
    recs: list[dict] = []
    cur: dict | None = None
    for ln in lines[start + 1:]:
        if ln and not ln[0].isspace():
            break
        s = ln.strip()
        if s.startswith("- name:"):
            if cur is not None:
                recs.append(cur)
            cur = {"name": s.split(":", 1)[1].strip()}
        elif cur is None:
            continue
        elif s.startswith("equation:"):
            cur["equation"] = s.split(":", 1)[1].strip()
        elif s.startswith("deltaH:"):
            cur["dH"] = float(s.split(":", 1)[1].strip())
        elif s.startswith("rate-constant:"):
            body = s.split(":", 1)[1].strip().strip("{}")
            if body:
                for part in body.split(","):
                    key, _, val = part.partition(":")
                    key, val = key.strip(), val.strip()
                    if key in ("A", "Ea"):
                        cur[key] = float(val)
        elif s.startswith("A:"):
            cur["A"] = float(s.split(":", 1)[1].split(",")[0])
        elif s.startswith("Ea:"):
            cur["Ea"] = float(s.split(":", 1)[1].split(",")[0].rstrip("}"))
    if cur is not None:
        recs.append(cur)
    return recs


def signature(recs: list[dict]) -> tuple:
    """Parameter fingerprint that ignores names (the family check compares these)."""
    return tuple((r["equation"], r.get("A"), r.get("Ea"), r.get("dH")) for r in recs)


def k_rate(rec: dict, temp: float) -> float:
    """Arrhenius rate constant [1/s] at an isothermal temperature [K]."""
    return rec["A"] * math.exp(-rec["Ea"] / (R_GAS * temp))


def describe(recs: list[dict]) -> dict:
    """Per-scheme role table: which reactions consume wood / tar / intermediate."""
    wood = [r for r in recs if r["equation"].startswith("wood")]
    tar = [r for r in recs if r["equation"].startswith("tar")]
    inter = [r for r in recs if r["equation"].startswith("intermediate")]
    return {"wood": wood, "tar": tar, "inter": inter, "all": recs}


def net_enthalpy(desc: dict, temp: float) -> dict:
    """Net reaction enthalpy per kg of wood, under two tar-fate bounds [J/kg wood].

    Unit mass yields are assumed for every reaction (the Model-1 column of Park
    Table 2 is unit stoichiometry), so each branch contributes its deltaH with the
    branch fraction of the rate it leaves the same pool with.
    """
    kw = {r["name"]: k_rate(r, temp) for r in desc["wood"]}
    total_w = sum(kw.values())
    if total_w <= 0.0:
        return {"inert": float("nan"), "burnt": float("nan"), "f_tar": float("nan")}
    f = {name: k / total_w for name, k in kw.items()}
    # wood-borne heat: every wood route contributes its own deltaH
    wood_part = sum(k_rate(r, temp) / total_w * r["dH"] for r in desc["wood"])
    # tar-borne heat: tar leaves wood at f_tar and (bound B) is fully consumed; the
    # per-kg-tar enthalpy of the consumed tar is the rate-weighted mean over tar sinks
    kt = sum(k_rate(r, temp) for r in desc["tar"])
    dH_tar = sum(k_rate(r, temp) / kt * r["dH"] for r in desc["tar"]) if kt > 0 else 0.0
    f_tar = 0.0
    for r in desc["wood"]:
        if "tar" in r["equation"].split("=>")[1]:
            f_tar += f[r["name"]]  # kg of tar per kg of wood (unit mass yield)
    # intermediate-borne heat: intermediate leaves wood at f_inter, fully converted
    ki = sum(k_rate(r, temp) for r in desc["inter"])
    dH_inter = sum(k_rate(r, temp) / ki * r["dH"] for r in desc["inter"]) if ki > 0 else 0.0
    f_inter = 0.0
    for r in desc["wood"]:
        if "intermediate" in r["equation"].split("=>")[1]:
            f_inter += f[r["name"]]
    burnt = wood_part + f_tar * dH_tar + f_inter * dH_inter
    return {"inert": wood_part, "burnt": burnt, "f_tar": f_tar}


def family_check(pattern: str, label: str) -> bool:
    """True when every six-temperature config carries the same reaction params."""
    sigs = {}
    for temp in LEVELS:
        path = ROOT / pattern.format(T=int(temp))
        if not path.exists():
            print(f"FAMILY {label}: MISSING {path.name}")
            return False
        sigs[int(temp)] = signature(parse_reactions(path))
    first = next(iter(sigs.values()))
    bad = [t for t, s in sigs.items() if s != first]
    if bad:
        print(f"FAMILY {label}: DIFFERS across temperatures at {bad} -> NOT a scheme swap")
        return False
    print(f"FAMILY {label}: 6/6 configs carry identical reaction parameters (OK)")
    return True


def report(label: str, path: Path, temps: tuple[float, ...]) -> None:
    recs = parse_reactions(path)
    desc = describe(recs)
    print(f"\n### {label} -- {path.name} ({len(recs)} reactions incl. drying)")
    for r in recs:
        print(f"    {r['name']:34s} {r['equation']:32s} A={r['A']:.4g} Ea={r['Ea']:.6g} dH={r['dH']:.6g}")
    print(f"    {'T [K]':>7} {'k_wood [1/s]':>13} {'t90_wood [s]':>13} "
          f"{'k_tar [1/s]':>12} {'tau_tar [s]':>12} {'k_inter [1/s]':>14} "
          f"{'dH_inert':>10} {'dH_burnt':>10}")
    for temp in temps:
        kw = sum(k_rate(r, temp) for r in desc["wood"])
        kt = sum(k_rate(r, temp) for r in desc["tar"])
        ki = sum(k_rate(r, temp) for r in desc["inter"])
        t90 = math.log(10.0) / kw if kw > 0 else float("inf")
        tau_t = 1.0 / kt if kt > 0 else float("inf")
        dH = net_enthalpy(desc, temp)
        print(f"    {temp:7.1f} {kw:13.4g} {t90:13.4g} {kt:12.4g} {tau_t:12.4g} "
              f"{ki:14.4g} {dH['inert']:10.4g} {dH['burnt']:10.4g}")
    print("    (dH in J per kg of wood; dH_inert = tar never reacts, "
          "dH_burnt = tar fully consumed; positive = endothermic)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--m3", default=BASE_M3, help="model-3 (three reactions) config to read")
    ap.add_argument("--m1", default=BASE_M1, help="model-1 (five reactions) config to read")
    ap.add_argument("--temps", default=",".join(str(t) for t in LEVELS),
                    help="comma-separated furnace temperatures [K]")
    args = ap.parse_args()
    temps = tuple(float(x) for x in args.temps.split(","))

    ok_m3 = family_check("configs/ax_ofcp_T{T}_paperprop.yaml", "model-3")
    ok_m1 = family_check("configs/ax_ofcp_T{T}_park5.yaml", "model-1")
    report("model-3 (current T-scan family)", ROOT / args.m3, temps)
    report("model-1 (park5)", ROOT / args.m1, temps)
    print(f"\nfamily check: model-3 {'OK' if ok_m3 else 'FAILED'}, "
          f"model-1 {'OK' if ok_m1 else 'FAILED'}")
    return 0 if (ok_m3 and ok_m1) else 1


if __name__ == "__main__":
    raise SystemExit(main())
