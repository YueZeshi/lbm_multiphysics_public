"""Rewrite the ``down`` (z=0) inlet-velocity comment so each config tells the truth.

Why this exists ( measured, not preventive tidying)
-------------------------------------------------------------
The brief named **17** tracked configs whose inlet comment reads, verbatim,
``这里是物理速度 0.005 m/s ... 故不改值、只登记``.  Reading their own parsed
``boundaryCondition.down.flow.velocity`` says otherwise in both directions:

* 9 of them actually hold ``[0.0, 0.01]`` -- the faithful Zuk 2022 Table 10
  speed, installed by P5 .  Their comment describes a different leg.
* 8 of them hold ``[0.0, 0.005]`` -- P5 never covered the ``*_kt`` campaign
  legs, so "faithful" was never installed there.  Honest about the number, but
  worded so that it reads like a faithful-leg description.

The ``u_lu`` half of the sentence is stale on its own too: it was computed for
DX=1e-3 / DT=5e-3, so legs whose own DX/DT differ print a conversion several
times off (``dx2000`` -> 0.1, the three ``*_dt1p5e3`` -> 0.0075, the nine 0.01
legs -> 0.05, all against text saying 0.025).

**The drift is bigger than the brief stated.**  Enforcing the general rule (no
shipped config's inlet comment may be contradicted by its own value) also
catches a second family of **32** configs -- ``park_macro_ax_m3_{638,688,736,
783,831,879}_*`` plus ``_ax688_asphere_dry_viz`` -- whose comment asserts the
number is a *lattice* velocity ("格子速度（LU），非 m/s ... 0.01 LU =
5e-3 m/s ... 忠实值的一半").  Every one of them declares ``basic.units: si``
today (the SI-first migration), so the loader DOES convert, the leg
physically runs 0.01 m/s, and the caliber sentence is flatly false.  Repaired
surface = **49 configs, not 17**.  Same recurring shape: a correction that did
not propagate, then a copied comment speaking for the dead caliber (AGENTS 25.5,
A8/A41, 「注释装死了的口径」).

What the tool does
------------------
Reads the ACTUAL inlet value from the parsed YAML plus the file's own
``basic.units`` / ``spaceControl.DX`` / ``timeControl.DT``, and rewrites the
comment block to state the truth for *that* file:

* value == 0.01 -> "this leg already runs the measured 0.01 m/s (P5 landed)";
* value == 0.005 -> "this leg still runs half of it; P5 did not cover these
  legs; faithful-ization is a re-run obligation (P7)" -- a registered OPEN
  physical caliber, not something this batch fixes;
* any other value -> says so and claims neither;
* a leg whose old text used the pre-migration lattice caliber gets that caliber
  corrected, and the new text never re-emits the retired token (an instrument
  that embeds the defect it reports reads its own output red).

House rules (learned the hard way in ``migrate_yaml_units_si.py`` /
``pin_ax_campaign_closure.py`` / ``fix_vtk_interval_cadence.py``):

* **Text surgery only** -- no ruamel round-trip: replaying the document deletes
  comments hanging off neighbouring keys and reflows ``name      :`` alignment
  into pure format churn.
* **Idempotent**, plus two machine-checked invariants per file: the re-parsed
  tree must be identical leaf for leaf, and every line the diff touches must be a
  comment line.  The replacement also keeps the block's line count, so
  ``git diff --numstat`` reads N insertions / N deletions per file.
* Console output is ASCII-only -- this machine's console is GBK, and a
  UnicodeEncodeError raised after all the computation is done is a documented
  accident here (``scripts/experiments/_gbk_print_scan.py`` is the tripwire).

Usage
-----
    python scripts/experiments/repair_inlet_velocity_comments.py            # dry
    python scripts/experiments/repair_inlet_velocity_comments.py --apply
    python scripts/experiments/repair_inlet_velocity_comments.py --check    # gate

Gate: ``tests/misc/test_inlet_velocity_comment_honesty.py``.
"""
from __future__ import annotations

import argparse
import difflib
import io
import re
import subprocess
import sys
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]

# Zuk 2022 Table 10 carrier-gas inlet speed [m/s]: the faithful value P5
# installed on part of the family on, and the one both comment
# families name without (always) running it.
FAITHFUL_SI = 0.01
HALF_SI = 0.005

# ─────────────────────────── claim vocabulary ───────────────────────────
# Two families of claims live above the z=0 inlet velocity, both written before
# the corpus moved to ``basic.units: si`` :
#   * SI-caliber -- names the physical speed and the LU conversion as literals;
#   * lattice-caliber -- asserts the number IS a lattice velocity, which is
#     false for every file that declares units: si.
# render() must never re-emit a retired token outside its own honest branch.
_NUM = r"[0-9][0-9.eE+\-]*"
RE_SPEED = re.compile(r"物理\s*速度\s*(" + _NUM + r")\s*m/s")
RE_FAITHFUL = re.compile(r"本腿已是[^0-9\n]*(" + _NUM + r")\s*m/s")
RE_HALVED = re.compile(r"一半\s*(" + _NUM + r")\s*m/s")
RE_SI_CLAIM = re.compile(r"units\s*:\s*si")
RE_LATTICE_CLAIM = re.compile(r"units 未声明 si|格子|非\s*m/s|无单位换算")
RE_STALE_UNCHANGED = re.compile(r"故不改值")
RE_ANY_NUMBER = re.compile(_NUM)

_REL_TOL = 1e-6


# ───────────────────────────── corpus ─────────────────────────────

def tracked_configs(subdir: str = "configs") -> list[Path]:
    """Git-tracked yaml under ``subdir``, recursively.  Loud on any failure.

    ``tests/config_corpus.py`` owns this definition for the gates; this script
    cannot import ``tests/`` so it keeps an independent implementation, and the
    gate requires the two sets to be identical.
    """
    proc = subprocess.run(["git", "ls-files", "-z", "--", subdir],
                          cwd=str(ROOT), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"git ls-files failed in {ROOT} (rc={proc.returncode}): "
            f"{proc.stderr.decode('utf-8', 'replace')[:200]}")
    names = [n.decode("utf-8", "replace") for n in proc.stdout.split(b"\0") if n]
    out = []
    for rel in names:
        if not rel.endswith((".yaml", ".yml")):
            continue
        path = ROOT / rel
        if path.is_file():
            out.append(path)
    if not out:
        raise RuntimeError(
            f"git ls-files under {subdir!r} returned no yaml -- an empty census "
            "is not a census; fix the reader before quoting any verdict.")
    return sorted(out)


# ────────────────────────── text plumbing ──────────────────────────

def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _block_end(lines: list[str], start: int, parent_indent: int) -> int:
    """First line at/above ``parent_indent`` after ``start`` that ends the block."""
    for j in range(start + 1, len(lines)):
        s = lines[j]
        if s.strip() and _indent(s) <= parent_indent and not s.lstrip().startswith("#"):
            return j
    return len(lines)


def _find_key(lines: list[str], start: int, end: int, key: str) -> int | None:
    """Index of the first non-comment line inside [start, end) whose key is ``key``."""
    for j in range(start + 1, end):
        s = lines[j]
        if not s.strip() or s.lstrip().startswith("#"):
            continue
        if s.strip().startswith(f"{key}:"):
            return j
    return None


def locate_inlet(lines: list[str]) -> tuple[int, int, int] | None:
    """Return (boundaryCondition idx, velocity key idx, flow block end) or None.

    ``velocity`` is located as text, then cross-checked against the parsed tree
    (:func:`contradictions`), so a scanner landing on the wrong node cannot
    silently produce a clean reading.
    """
    bc = next((i for i, ln in enumerate(lines) if ln.rstrip() == "boundaryCondition:"),
              None)
    if bc is None:
        return None
    bc_end = _block_end(lines, bc, _indent(lines[bc]))
    down = _find_key(lines, bc, bc_end, "down")
    if down is None:
        return None
    down_end = _block_end(lines, down, _indent(lines[down]))
    flow = _find_key(lines, down, down_end, "flow")
    if flow is None:
        return None
    flow_end = _block_end(lines, flow, _indent(lines[flow]))
    vel = _find_key(lines, flow, flow_end, "velocity")
    if vel is None:
        return None
    return bc, vel, flow_end


def comment_block(lines: list[str], vel_idx: int) -> list[int]:
    """Indices of the contiguous full-line comments directly above the key."""
    idx: list[int] = []
    j = vel_idx - 1
    while j >= 0 and lines[j].strip().startswith("#"):
        idx.append(j)
        j -= 1
    return list(reversed(idx))


def value_lines(lines: list[str], vel_idx: int, flow_end: int) -> list[str]:
    """Velocity key line, its block-sequence items, and comments interleaved in them.

    Three shapes exist in the corpus: ``velocity: [0, 0.01]`` on one line; the
    column form ``velocity:`` / ``- 0.0`` / ``- 0.01  # note``; and the column
    form with a comment run hanging off the key line (``ax_bed_sweep/*`` writes
    ``velocity:  # SI [m/s] ...`` then two more ``#`` lines before the first
    ``-``).  Skipping that comment run would make the scanner see no number while
    the parser sees two, which :func:`contradictions` (rightly) refuses to
    adjudicate -- so the run is collected, and :func:`scanned_components` ignores
    comment-only lines when it extracts numbers.
    """
    out = [lines[vel_idx]]
    j = vel_idx + 1
    while j < flow_end:
        stripped = lines[j].strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            out.append(lines[j])
            j += 1
            continue
        break
    return out


def _code_part(line: str) -> str:
    return line.split("#", 1)[0]


def inline_comments(lines: list[str], vel_idx: int, flow_end: int) -> list[str]:
    """Trailing ``# ...`` text on the velocity value lines."""
    return [s[s.index("#"):].lstrip("# ")
            for s in value_lines(lines, vel_idx, flow_end) if "#" in s]


def scanned_components(lines: list[str], vel_idx: int, flow_end: int) -> list[float]:
    """Numbers the text scanner believes the velocity holds (self-check input)."""
    out: list[float] = []
    for s in value_lines(lines, vel_idx, flow_end):
        code = _code_part(s)
        if ":" in code:
            code = code.split(":", 1)[1]
        out.extend(float(n) for n in RE_ANY_NUMBER.findall(code))
    return out


def makes_claims(block_lines: list[str]) -> bool:
    """Whether a comment block belongs to one of the two claim families.

    Deliberately narrower than :func:`claims`: an English note like biomass_
    gasifier_ax's "0.05 LU, not OF's 0.1 m/s" mentions the units but is not one
    of the migrated blocks, and this tool must not overwrite somebody's honest
    prose with boilerplate.  A block belongs here only if it either states a
    physical speed (SI family) or states the lattice caliber (lattice family).
    """
    joined = "\n".join(block_lines)
    return bool(RE_SPEED.search(joined) or RE_LATTICE_CLAIM.search(joined))


# ──────────────────────────── state ────────────────────────────

def inlet_view(cfg) -> dict | None:
    """Parsed inlet state: components, units, dx, dt, physical speed, LU speed.

    ``speed_si`` is the speed the loader will hand the solver after its own
    unit conversion, i.e. what the leg *physically* runs; for a lattice file
    that is the number divided back out by dx/dt (when both are present).
    """
    if not isinstance(cfg, dict):
        return None
    flow = ((cfg.get("boundaryCondition") or {}).get("down") or {}).get("flow")
    if not isinstance(flow, dict):
        return None
    raw = flow.get("velocity")
    if raw is None:
        return None
    try:
        comps = [float(c) for c in (raw if isinstance(raw, (list, tuple)) else [raw])]
    except (TypeError, ValueError):
        return None
    basic = cfg.get("basic") or {}
    units = basic.get("units") if isinstance(basic, dict) else None
    is_si = units == "si"
    sp = cfg.get("spaceControl") or {}
    tc = cfg.get("timeControl") or {}
    dx = float(sp["DX"]) if isinstance(sp, dict) and sp.get("DX") is not None else None
    dt = (float(tc["DT"]) if isinstance(tc, dict) and tc.get("DT") is not None
          else None)
    speed_lu = max((abs(c) for c in comps), default=0.0)
    if is_si:
        speed_si, ulu = speed_lu, (speed_lu * dt / dx if dx and dt else None)
    else:
        ulu = speed_lu
        speed_si = (speed_lu * dx / dt if dx and dt else None)
    return {"comps": comps,
            "units": str(units) if units is not None else "lattice(absent)",
            "is_si": is_si, "dx": dx, "dt": dt, "speed_si": speed_si,
            "ulu": ulu, "speed_lu": speed_lu}


def _eq(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a == 0.0 or b == 0.0:
        return a == b
    return abs(a - b) <= _REL_TOL * abs(b)


def _fmt(x: float | None) -> str:
    return "?" if x is None else f"{x:.6g}"


def _ulu_claim(line: str) -> float | None:
    """The literal number a line asserts u_lu to be, or None if it asserts none.

    ``u_lu = u·dt/dx = 0.025`` asserts 0.025.  ``u_lu = u_phys·dt/dx = u_phys/0.5``
    asserts a formula, not a number -- the trailing 0.5 there is dx/dt, and
    reading it as a u_lu claim would be a false positive against a leg whose
    conversion sentence is fine.  So the number must sit directly after the LAST
    '=' of the line.
    """
    if "u_lu" not in line or "=" not in line:
        return None
    tail = line[line.index("u_lu"):].rsplit("=", 1)[1]
    m = re.fullmatch(r"\s*(" + _NUM + r")\s*[.。()）（]*", tail)
    return float(m.group(1)) if m else None


def claims(text_lines: list[str]) -> dict:
    """The machine-checkable claims a comment block makes about its own value."""
    joined = "\n".join(text_lines)
    out = {"speed": None, "ulu": None, "faithful": None, "halved": None,
           "says_si": False, "says_lattice": False, "says_unchanged": False}
    m = RE_SPEED.search(joined)
    if m:
        out["speed"] = float(m.group(1))
    m = RE_FAITHFUL.search(joined)
    if m:
        out["faithful"] = float(m.group(1))
    m = RE_HALVED.search(joined)
    if m:
        out["halved"] = float(m.group(1))
    for line in text_lines:
        if out["ulu"] is None:
            out["ulu"] = _ulu_claim(line)
        if RE_SI_CLAIM.search(line):
            out["says_si"] = True
        if RE_LATTICE_CLAIM.search(line):
            out["says_lattice"] = True
        if RE_STALE_UNCHANGED.search(line):
            out["says_unchanged"] = True
    return out


def inlet_claim_lines(path: Path) -> tuple[dict | None, list[str], list[int]]:
    """(view, claim lines, block indices) for this file's z=0 inlet."""
    text = path.read_text(encoding="utf-8")
    view = inlet_view(YAML(typ="safe").load(text))
    if view is None:
        return None, [], []
    lines = text.splitlines()
    loc = locate_inlet(lines)
    if loc is None:
        return view, [], []
    block = comment_block(lines, loc[1])
    return view, [lines[i] for i in block] + inline_comments(lines, loc[1], loc[2]), block


def contradictions(path: Path) -> list[str]:
    """Reasons why this file's inlet comment contradicts the file's own value.

    Empty = nothing contradicted.  A file with no inlet velocity, or a velocity
    with no claim text, contributes nothing -- that is NOT the same as being
    checked, which is why the report also prints coverage counts.
    """
    view, claim_lines, block = inlet_claim_lines(path)
    if view is None or not claim_lines:
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    loc = locate_inlet(lines)
    scanned = scanned_components(lines, loc[1], loc[2])
    if sorted(abs(c) for c in scanned) != sorted(abs(c) for c in view["comps"]):
        return [f"{path.name}: scanner mismatch -- text reads {scanned}, the parser "
                f"reads {view['comps']}; the tool will not vouch for a node it "
                "cannot locate two ways"]
    name = (path.relative_to(ROOT).as_posix()
            if str(path).startswith(str(ROOT)) else path.name)
    cl = claims(claim_lines)
    speed = view["speed_si"]
    reasons: list[str] = []

    if cl["speed"] is not None and not _eq(cl["speed"], speed):
        reasons.append(f"{name}: comment claims physical speed {_fmt(cl['speed'])} "
                       f"m/s while velocity: {view['comps']} is {_fmt(speed)} m/s")
    if cl["ulu"] is not None:
        if view["ulu"] is None:
            reasons.append(f"{name}: comment claims u_lu = {_fmt(cl['ulu'])} but "
                           "the file gives no DX/DT to convert with")
        elif not _eq(cl["ulu"], view["ulu"]):
            reasons.append(
                f"{name}: comment claims u_lu = {_fmt(cl['ulu'])} while its own "
                f"DX={_fmt(view['dx'])} DT={_fmt(view['dt'])} units={view['units']} "
                f"give {_fmt(view['ulu'])}")
    if cl["says_si"] and not view["is_si"]:
        reasons.append(f"{name}: comment declares the si unit caliber while "
                       f"basic.units = {view['units']} -- the loader does not "
                       "convert, so the number is lattice")
    if cl["says_lattice"] and view["is_si"]:
        reasons.append(f"{name}: comment states the number is a lattice velocity "
                       "while basic.units: si -- the loader converts it, so this "
                       f"leg physically runs {_fmt(speed)} m/s")
    if cl["faithful"] is not None:
        if not _eq(cl["faithful"], speed):
            reasons.append(f"{name}: comment says this leg already runs "
                           f"{_fmt(cl['faithful'])} m/s while the value is "
                           f"{_fmt(speed)} m/s")
        elif not _eq(speed, FAITHFUL_SI):
            reasons.append(f"{name}: comment calls {_fmt(speed)} m/s the faithful "
                           f"value, but faithful = {_fmt(FAITHFUL_SI)} m/s")
    if cl["halved"] is not None:
        if not _eq(cl["halved"], speed):
            reasons.append(f"{name}: comment says this leg still runs the halved "
                           f"{_fmt(cl['halved'])} m/s while the value is "
                           f"{_fmt(speed)} m/s")
        elif _eq(speed, FAITHFUL_SI):
            reasons.append(f"{name}: comment calls {_fmt(speed)} m/s half of the "
                           "faithful value, which is the faithful value itself")
    if cl["says_unchanged"] and _eq(speed, FAITHFUL_SI):
        reasons.append(f"{name}: comment states the value was deliberately left "
                       "alone (retired no-change clause) while this file already "
                       f"runs the faithful {_fmt(FAITHFUL_SI)} m/s")
    return reasons


# ──────────────────────────── rewrite ────────────────────────────

def _atoms(view: dict) -> list[str]:
    """The five sentences an honest block says, in order.

    Five is the canonical granularity; :func:`_fit` merges them when the block it
    replaces is shorter and splits them at clause boundaries when it is longer, so
    the replacement never changes the file's line count and never breaks a
    sentence in the middle of a number.

    The text is a pure function of the file's own value / units / DX / DT -- it
    deliberately does NOT branch on what the old block said.  A first version did
    (lattice-caliber wording got its own provenance sentence), and that alone
    broke idempotence: after one pass the trigger phrase was gone, so the second
    pass rendered the *other* sentence and the file looked "pending" forever.
    """
    speed = view["speed_si"]
    if view["is_si"]:
        c1 = (f"# units: si ⇒ 本腿入口物理速度 {_fmt(speed)} m/s"
              f"（DX={_fmt(view['dx'])}, DT={_fmt(view['dt'])} ⇒ "
              f"loader 换算 u_lu = u·dt/dx = {_fmt(view['ulu'])}）.")
    else:
        c1 = (f"# basic.units = {view['units']} ⇒ 这里是格子速度 "
              f"u_lu = {_fmt(view['ulu'])}，loader 不换算")
        c1 += (f"（按 DX={_fmt(view['dx'])}, DT={_fmt(view['dt'])} 折合物理速度 "
               f"{_fmt(speed)} m/s）." if speed is not None else ".")
    if _eq(speed, FAITHFUL_SI):
        c2 = (f"# 本腿已是实测入口风速 {_fmt(FAITHFUL_SI)} m/s"
              "（Zuk 2022 Table 10；P5 2026-10-01 落地）；")
        c3 = "# 忠实值 = 本文件的值 ⇒ 这一项没有欠账。"
    elif _eq(speed, HALF_SI):
        c2 = (f"# 忠实值 = 实测入口风速 {_fmt(FAITHFUL_SI)} m/s"
              "（Zuk 2022 Table 10）；")
        c3 = (f"# 本腿仍是实测值的一半 {_fmt(HALF_SI)} m/s：P5（2026-10-01 "
              "战役族迁移）未覆盖这批腿，忠实化属重跑义务（P7），"
              "此处只是不再谎称已改。")
    else:
        c2 = (f"# 忠实值 = 实测入口风速 {_fmt(FAITHFUL_SI)} m/s"
              "（Zuk 2022 Table 10）；")
        c3 = (f"# 本腿按自身算例目的取 {_fmt(speed)} m/s，既不是那个实测值"
              "也不是它的一半（刻意变流量的诊断/网格腿）。")
    c4 = ("# 旧块讲的是本文件之外的口径或别的腿的读数——SI 单位制迁移"
          "（2026-09-27）与 P5（2026-10-01）之后没人回头改注释；")
    c5 = "# 现按本文件自己的 units/DX/DT 重写注释，velocity 数值一个没动。"
    return [c1, c2, c3, c4, c5]


def _fit(atoms: list[str], n: int) -> list[str]:
    """Pack the sentences into exactly ``n`` lines, order preserved.

    Keeping the line count is what makes ``git diff --numstat`` read N/N per file
    and keeps the change provably a comment-for-comment swap.  Too many sentences
    -> the tail merges into the last line; too few -> the longest sentence splits
    at a clause boundary ("；"), never inside a number.
    """
    if n <= 0:
        return []
    parts = list(atoms)
    if len(parts) > n:
        head, tail = parts[:n - 1], parts[n - 1:]
        return head + ["".join(tail)]
    for _ in range(8):
        if len(parts) >= n:
            break
        i = max(range(len(parts)), key=lambda k: len(parts[k]))
        seg = parts[i]
        cut = -1
        for sep in ("；", "，"):
            pos = seg.find(sep, max(6, len(seg) // 3))
            if 0 < pos < len(seg) - 1 and len(seg) - (pos + 1) >= 8:
                cut = pos + 1
                break
        if cut <= 0:
            break
        parts[i:i + 1] = [seg[:cut], seg[cut:]]
    while len(parts) < n:
        parts.append("# 入口速度的单位口径与数值：以上即全部，无补充。")
    return parts[:n]


def render(view: dict, n_lines: int = 4) -> list[str]:
    """The honest lines for this file's own value / units / DX / DT.

    The '#' is added here, after packing, so a sentence split across two lines
    cannot produce a continuation that YAML reads as a mapping key (measured on
    the first version of this tool: splitting inside an atom yielded a bare text
    line and ruamel died on it -- exactly the failure the convergence guard
    exists to make loud instead of written).
    """
    body = [a[2:] if a.startswith("# ") else a.lstrip("# ")
            for a in _atoms(view)]
    return [("# " + ln) if ln.strip() else "#" for ln in _fit(body, n_lines)]


def rewrite(path: Path) -> tuple[str | None, str]:
    """Return (new_text, status).  ``None`` text = nothing to do, or refused."""
    text = path.read_text(encoding="utf-8")
    cfg = YAML(typ="safe").load(text)
    view = inlet_view(cfg)
    if view is None:
        return None, "no-inlet-velocity"
    lines = text.splitlines()
    loc = locate_inlet(lines)
    if loc is None:
        return None, "velocity-not-text-addressable"
    block = comment_block(lines, loc[1])
    old_block = [lines[i] for i in block]
    if not block or not makes_claims(old_block):
        return None, "no-claim-block"
    indent = " " * _indent(lines[block[0]])
    new_block = [indent + ln for ln in render(view, len(block))]
    if new_block == old_block:
        return None, "already-honest"
    out = list(lines)
    out[block[0]:block[-1] + 1] = new_block
    new_text = "\n".join(out) + ("\n" if text.endswith("\n") else "")
    _converge(cfg, new_text, path)
    _comment_only_diff(text, new_text, path)
    return new_text, "rewrote-" + _classify(view)


def _classify(view: dict) -> str:
    speed = view["speed_si"]
    if _eq(speed, FAITHFUL_SI):
        return "faithful"
    if _eq(speed, HALF_SI):
        return "halved"
    return "other"


def _converge(before, after_text: str, path: Path) -> None:
    """The parsed tree must be untouched: comment text is all this batch changes."""
    after = YAML(typ="safe").load(io.StringIO(after_text))
    lb, la = _leaves(before), _leaves(after)
    if lb != la:
        moved = [k for k in set(lb) | set(la)
                 if lb.get(k, "\0absent") != la.get(k, "\0absent")]
        raise AssertionError(
            f"{path.name}: re-parse moved {len(moved)} leaf/leaves, e.g. "
            f"{sorted(moved)[:4]} -- the edit was not surgical, refusing to write")


def _comment_only_diff(old_text: str, new_text: str, path: Path) -> None:
    """Every line the diff touches must be a comment line, and the shape kept.

    ``_converge`` proves the parse did not change; this proves the *text* change
    could not have reached a key -- a comment inside a block scalar would parse
    the same and is still not something this tool may rewrite.
    """
    a, b = old_text.splitlines(), new_text.splitlines()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag == "equal":
            continue
        for line in a[i1:i2] + b[j1:j2]:
            if not line.lstrip().startswith("#"):
                raise AssertionError(
                    f"{path.name}: non-comment line touched by the edit: "
                    f"{line[:70]!r}")
        if (i2 - i1) != (j2 - j1):
            raise AssertionError(
                f"{path.name}: block resized {i2 - i1} -> {j2 - j1} lines -- the "
                "replacement must keep the shape of the block it replaces")


def _leaves(node, prefix=""):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            out.update(_leaves(v, f"{prefix}/{k}"))
        return out
    if isinstance(node, list):
        out = {}
        for i, v in enumerate(node):
            out.update(_leaves(v, f"{prefix}[{i}]"))
        return out
    return {prefix: node}


# ──────────────────────────── reporting ────────────────────────────

def audit(paths: list[Path]) -> list[dict]:
    """One row per shipped config whose z=0 inlet comment makes an inlet claim."""
    rows = []
    for p in paths:
        view, claim_lines, block = inlet_claim_lines(p)
        if view is None or not block:
            continue
        if not makes_claims(claim_lines[:len(block)]):
            continue
        rows.append({"path": p, "view": view,
                     "lattice": bool(RE_LATTICE_CLAIM.search(
                         "\n".join(claim_lines[:len(block)]))),
                     "reasons": contradictions(p)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Repair inlet-velocity comments to match their own value.")
    ap.add_argument("--apply", action="store_true", help="write the corrected blocks")
    ap.add_argument("--check", action="store_true",
                    help="gate mode: exit 1 if any claim contradicts its own value")
    ap.add_argument("--verbose", action="store_true", help="list every claim file")
    args = ap.parse_args(argv)

    files = tracked_configs()
    rows = audit(files)
    bad = [r for r in rows if r["reasons"]]
    counts = {"faithful": 0, "halved": 0, "other": 0}
    for r in rows:
        counts[_classify(r["view"])] += 1
    latt = sum(1 for r in rows if r["lattice"])

    print(f"tracked configs scanned        : {len(files)}")
    print(f"configs with an inlet claim    : {len(rows)}")
    print(f"  still lattice-caliber text   : {latt}")
    print(f"  si-caliber wording           : {len(rows) - latt}")
    print(f"  value = faithful 0.01 m/s    : {counts['faithful']}")
    print(f"  value = halved  0.005 m/s    : {counts['halved']}")
    print(f"  value = other                : {counts['other']}")
    print(f"  contradicting own value      : {len(bad)}")

    if args.verbose or args.check:
        for r in rows:
            v = r["view"]
            print(f"   [{'RED ' if r['reasons'] else 'ok  '}] "
                  f"{r['path'].relative_to(ROOT).as_posix():<58} "
                  f"v={_fmt(v['speed_si'])} ulu={_fmt(v['ulu'])} "
                  f"units={v['units']} "
                  f"{'lattice' if r['lattice'] else 'si'} {_classify(v)}")
    for r in bad:
        for reason in r["reasons"]:
            print(f"   REASON: {reason}")

    wrote = honest = 0
    for r in rows:
        new_text, status = rewrite(r["path"])
        if new_text is None:
            if status == "already-honest":
                honest += 1
            elif args.verbose:
                print(f"   skip {r['path'].name}: {status}")
            continue
        wrote += 1
        if args.apply:
            r["path"].write_text(new_text, encoding="utf-8")

    print(f"blocks {'REWRITTEN' if args.apply else 'pending'}    : {wrote}")
    print(f"blocks already honest          : {honest}")

    if args.check:
        if not rows:
            print("CHECK FAILED (NO TEETH): the corpus exposes no inlet claim block")
            return 1
        if bad:
            print(f"CHECK FAILED: {len(bad)} configs describe a value that is not theirs")
            return 1
        print("CHECK OK: every inlet claim matches the value in its own file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
