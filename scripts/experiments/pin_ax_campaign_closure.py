"""Pin the two ax closure knobs that the h300 campaign family inherits by default.

Why this exists 
----------------------------
`src/LBM/LBM_ax/_core.py` used to justify restoring ``dragSeedCompensation``'s
constructor default to ``False`` on the claim that "every tracked config states
``dragSeedCompensation: true`` explicitly".  That premise was false: 19 configs
pin the key, while the whole h300 furnace-campaign family -- 15 tracked files,
including the flagship whose anchors the health check re-read
(`char/m0 0.2041`, `te_Ys_090 107.5 s`) -- pins nothing and therefore rides
whatever the constructor says.  The loader has **no config inheritance**, so
pinning the namesake `park_macro_ax_m3.yaml` reaches no child file.  That
default has already flipped twice underneath this family (ON, back to OFF) without one line of the corpus changing.

This script makes those legs state the value they actually ran, which is inert
by construction, and turns "a published anchor must not depend on a default"
into something a gate can enforce.

Two keys, both `false`, both exactly the value in effect today:

* ``basic.dragSeedCompensation: false`` -- all 15 h300 legs (bare / seed-
  polarized drag; the derived convention is a re-adjudication + re-archive,
  not a key edit).
* ``basic.pyroVolumeProjection: false`` -- the 6 legs at T >= 783 K.  The
  loader's own unset-branch INFO says "hot legs >= 783 K are known to overload
  the pressure carrier without it", so running them without the projection is
  a chosen limitation, and it should read as one.

House rules followed (both were learned the hard way, see AGENTS
「批量改配置的规矩」):
* **Text surgery only** -- no ruamel round-trip, because replaying the document
  deletes comments hanging off neighbouring keys and reflows `name      :`
  column alignment into pure format churn.
* **Idempotent**, and a **re-parse convergence check**: the ruamel-parsed tree
  after the edit must equal the tree before plus only the added keys, with
  every other leaf identical.  If that fails, nothing is written.

Usage
-----
    python scripts/experiments/pin_ax_campaign_closure.py            # dry run
    python scripts/experiments/pin_ax_campaign_closure.py --apply
    python scripts/experiments/pin_ax_campaign_closure.py --check     # gate mode
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

# The campaign family: legs whose anchors are published and re-read.
FAMILY_GLOB = "*h300*.yaml"

# Hot legs of the campaign that run without the volume-projection escape hatch.
HOT_TEMPERATURES = ("T783", "T831", "T879")

NL = chr(10)
_ARGS_DRY = False
DRAG_KEY = "dragSeedCompensation"
PROJ_KEY = "pyroVolumeProjection"

DRAG_COMMENT = [
    "  # 2026-10-06 explicit pin (was: inherited from the constructor default).",
    "  # bare drag-velocity convention = the seed-polarized one, i.e. the leg's",
    "  # published anchors were measured WITH the -1/(6 r_lu) moment in the drag.",
    "  # Derived (true) is a re-adjudication + re-archive, not a key edit here.",
    "  dragSeedCompensation: false",
]
PROJ_COMMENT = [
    "  # 2026-10-06 explicit pin. The loader's own unset-branch note says hot",
    "  # legs >= 783 K overload the weakly-compressible pressure carrier without",
    "  # the volume projection -- running this leg OFF is a chosen limitation.",
    "  pyroVolumeProjection: false",
]


def _arms_darcy_high(cfg) -> bool:
    """Does this leg arm the high-Darcy drag lane (which sets the flag True itself)?

    Two spellings reach the same lane, and BOTH arm after `load_axis_closures` has applied
    `basic.dragSeedCompensation` -- so on such a leg the pin's value is not what runs:
      * `initialCondition.solid.particle.porousModel: darcy-high`  (app.py `_load_poro_solid`,
        reached from `_load_initial`, i.e. after the basic block)
      * `porousMedia.model: darcy-high`                            (`_config_loader.py:992`)
    `arm_darcy_high_lane()` (_io.py:2355) then calls `set_drag_seed_compensation(True)`
    unconditionally.  Measured through the production load path on: a leg
    pinning `false` with `porousModel: darcy-high` reports EFFECTIVE True at run start.
    """
    if not isinstance(cfg, dict):
        return False
    ic = cfg.get("initialCondition")
    sol = ic.get("solid") if isinstance(ic, dict) else None
    particle = sol.get("particle") if isinstance(sol, dict) else None
    pm = cfg.get("porousMedia")
    model = (particle.get("porousModel") if isinstance(particle, dict) else None)         or (pm.get("model") if isinstance(pm, dict) else None)
    return str(model).lower().replace("_", "-") == "darcy-high"


def lane_drag_value(cfg, pinned):
    """The value this leg's lane forces, or `pinned` if no lane overrides it."""
    return True if _arms_darcy_high(cfg) else pinned


DRAG_COMMENT_TRUE = [
    "  # 2026-10-09 explicit pin, corrected to state what the lane RUNS.",
    "  # porousModel: darcy-high arms arm_darcy_high_lane(), which sets",
    "  # dragSeedCompensation True AFTER load_axis_closures applies this key -- so a",
    "  # `false` pin here would be a key that lies about the run (the A8/A9 shape).",
    "  # Changing false -> true is behaviourally INERT: the effective value was",
    "  # already true.  See tests/docs/experiments/",
    "  # ax_pyro_projection_source_demand_2026-10-09.md",
    "  dragSeedCompensation: true",
]


def _block_bounds(lines: list[str], section: str) -> tuple[int, int]:
    """Return (header index, end index exclusive) of a top-level mapping block."""
    try:
        start = next(i for i, ln in enumerate(lines) if ln.rstrip() == f"{section}:")
    except StopIteration:
        raise ValueError(f"no top-level '{section}:' block")
    end = len(lines)
    for j in range(start + 1, len(lines)):
        s = lines[j]
        if s.strip() and not s.startswith((" ", "\t", "#")):
            end = j
            break
    return start, end


def _key_in_block(lines: list[str], start: int, end: int, key: str) -> bool:
    """Whether `key:` is declared directly under the block (not in a comment)."""
    needle = f"{key}:"
    for j in range(start + 1, end):
        s = lines[j].strip()
        if s.startswith("#") or not s:
            continue
        if s.startswith(needle):
            return True
    return False


def _keys_to_add(path: Path) -> list[tuple[str, list[str]]]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    out: list[tuple[str, list[str]]] = []
    start, end = _block_bounds(lines, "basic")
    if not _key_in_block(lines, start, end, DRAG_KEY):
        out.append((DRAG_KEY, DRAG_COMMENT))
    if (not _key_in_block(lines, start, end, PROJ_KEY)
            and any(h in path.name for h in HOT_TEMPERATURES)):
        out.append((PROJ_KEY, PROJ_COMMENT))
    return out


def _parse(path: Path):
    yaml = YAML(typ="safe")
    with path.open(encoding="utf-8") as fh:
        return yaml.load(fh)


def _leaves(node, prefix=""):
    """Flat {path: value} map, so the diff can name anything that moved."""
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


def _edit(path: Path, added: list[tuple[str, list[str]]]) -> str:
    """Return the new text with each block inserted at the head of `basic:`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start, _ = _block_bounds(lines, "basic")
    at = start + 1          # running insertion point, so a second block does
    for _key, block in added:   # not land inside the first one's comment lines
        lines[at:at] = block
        at += len(block)
    return "\n".join(lines) + "\n"


def _converge(path: Path, before, after_text: str, added_keys: list[str]) -> None:
    """Fail loudly unless after == before plus exactly the added basic keys."""
    import io

    yaml = YAML(typ="safe")
    after = yaml.load(io.StringIO(after_text))
    if before is None or after is None:
        raise AssertionError(f"{path.name}: parsed to None")
    probe = copy.deepcopy(after)
    for key in added_keys:
        if "basic" not in probe or key not in probe["basic"]:
            raise AssertionError(f"{path.name}: {key} absent after the edit")
        probe["basic"].pop(key)
    lb, la = _leaves(before), _leaves(probe)
    if lb != la:
        moved = [k for k in set(lb) | set(la) if lb.get(k, "\0absent") != la.get(k, "\0absent")]
        raise AssertionError(
            f"{path.name}: re-parse moved {len(moved)} leaf/leaves, e.g. "
            f"{sorted(moved)[:4]} -- the edit was not surgical, refusing to write"
        )



def _check_lane() -> int:
    """Every tracked ax leg: does its pin say what the run does?

    Scans the whole tracked ax corpus rather than only `*h300*`, because the contradiction
    is a property of the LANE, not of one family -- and the family glob is exactly how the
    10 campaign legs got pinned to a value that stopped being true when darcy-high arrived
    (the pin batch of predated `a5554daa`, and nothing re-checked it).
    """
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from config_corpus import shipped_configs
    except ImportError:
        print("NO TEETH: tests/config_corpus.py is not importable; refusing to guess "
              "the corpus with a glob (a non-recursive glob hid 30 tracked legs once)")
        return 1
    yaml = YAML(typ="safe")
    contradictions, armed, checked = [], 0, 0
    for path in shipped_configs(root=ROOT):
        try:
            cfg = yaml.load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  UNREADABLE {path.name}: {exc}")
            continue
        if not isinstance(cfg, dict):
            continue
        b = cfg.get("basic")
        if not isinstance(b, dict) or not b.get("axisym"):
            continue
        checked += 1
        if not _arms_darcy_high(cfg):
            continue
        armed += 1
        pin = b.get("dragSeedCompensation", "<unset>")
        if pin is not True:
            contradictions.append((path.name, pin))
    print(f"tracked ax legs scanned : {checked}")
    print(f"  arming darcy-high     : {armed}")
    print(f"  pin contradicts lane  : {len(contradictions)}")
    for name, pin in contradictions:
        print(f"    {name:66s} pin={pin}")
    if not checked or not armed:
        print("NO TEETH: the scan read nothing to judge")
        return 1
    return 1 if contradictions else 0


def _fix_lane(files) -> int:
    """Rewrite the pin to the value the leg's lane forces, and say why in the comment.

    The batch pinned every campaign leg `false` with the comment "bare drag
    convention = what the leg ran".  That was true of the legs then in the family and is
    false of the legs added later, which arm `porousModel: darcy-high` -- and the lane sets
    the flag True after the basic block is applied (measured).  So on those the
    key states the opposite of the run: the A8/A9 "a key that does not take effect" shape,
    in its nastier variant where the key IS read and then silently overridden.

    Inertness argument, and the check that enforces it: only the parsed leaf
    `/basic/dragSeedCompensation` may change, and only false -> true on a leg whose lane
    arms darcy-high.  Anything else aborts the whole batch.
    """
    changed, unchanged, rejected = [], [], []
    for path in files:
        cfg = _parse(path)
        if not _arms_darcy_high(cfg):
            continue
        basic = (cfg or {}).get("basic") or {}
        if "dragSeedCompensation" not in basic:
            rejected.append((path.name, "darcy-high leg with no pin at all"))
            continue
        if basic["dragSeedCompensation"] is True:
            unchanged.append(path.name)
            continue
        before = cfg
        lines = path.read_text(encoding="utf-8").splitlines()
        start, end = _block_bounds(lines, "basic")
        # locate the pin line, and the stale comment block sitting directly above it
        at = next(i for i in range(start + 1, end)
                  if lines[i].strip().startswith("dragSeedCompensation:"))
        top = at
        while top - 1 > start and lines[top - 1].strip().startswith("#"):
            top -= 1
        old_pin = lines[at].strip()
        if not old_pin.startswith("dragSeedCompensation: false"):
            rejected.append((path.name, f"unexpected pin line {old_pin!r}"))
            continue
        lines[top:at + 1] = DRAG_COMMENT_TRUE
        after_text = NL.join(lines) + NL
        try:
            _check_only_the_pin_moved(path, before, after_text)
        except AssertionError as exc:
            print(f"  REJECT {exc}")
            rejected.append((path.name, "convergence check"))
            continue
        changed.append(path.name)
        print("--write", path.name)
        if not _dry():
            path.write_text(after_text, encoding="utf-8")
    print(NL + f"fix-lane: {len(changed)} rewritten, {len(unchanged)} already honest, "
          f"{len(rejected)} rejected")
    for name, why in rejected:
        print(f"  REJECTED {name}: {why}")
    if not changed and not unchanged:
        print("NO TEETH: no darcy-high campaign leg was found at all")
        return 1
    return 1 if rejected else 0


def _dry() -> bool:
    return _ARGS_DRY


def _check_only_the_pin_moved(path, before, after_text) -> None:
    import io

    yaml = YAML(typ="safe")
    after = yaml.load(io.StringIO(after_text))
    lb, la = _leaves(before), _leaves(after)
    key = "/basic/dragSeedCompensation"
    if lb.get(key) is not False or la.get(key) is not True:
        raise AssertionError(f"{path.name}: pin did not go false -> true")
    diff = [k for k in set(lb) | set(la) if lb.get(k, chr(0)) != la.get(k, chr(0))]
    if diff != [key]:
        raise AssertionError(f"{path.name}: {len(diff)} leaves moved, e.g. "
                             f"{sorted(diff)[:4]} -- not surgical, refusing to write")
    if len(after_text.splitlines()) < len(path.read_text(encoding='utf-8').splitlines()):
        raise AssertionError(f"{path.name}: the rewrite lost lines")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true", help="write the pins")
    ap.add_argument("--fix-lane", action="store_true",
                    help="rewrite dragSeedCompensation to the value the leg's lane forces "
                         "(behaviourally inert; see lane_drag_value)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be rewritten without writing it")
    ap.add_argument("--check", action="store_true",
                    help="gate mode: exit non-zero if any campaign leg still rides a default")
    ap.add_argument("--check-lane", action="store_true",
                    help="gate mode over the WHOLE tracked ax corpus: flag every leg whose "
                         "dragSeedCompensation pin contradicts the lane it arms")
    args = ap.parse_args(argv)

    global _ARGS_DRY
    _ARGS_DRY = bool(args.dry_run)
    files = sorted(CONFIGS.glob(FAMILY_GLOB))
    if not files:
        print(f"NO TEETH: {FAMILY_GLOB} matched 0 files under {CONFIGS}")
        return 1

    manifest, open_items = [], []
    if args.fix_lane:
        return _fix_lane(files)
    if args.check_lane:
        return _check_lane()
    for path in files:
        added = _keys_to_add(path)
        names = [k for k, _ in added]
        if not added:
            continue
        before = _parse(path)
        text = _edit(path, added)
        _converge(path, before, text, names)
        open_items.append((path.name, names))
        if args.apply:
            path.write_text(text, encoding="utf-8")
        manifest.append({"file": path.relative_to(ROOT).as_posix(), "adds": names})

    print(f"campaign family legs : {len(files)}")
    print(f"legs missing a pin   : {len(open_items)}")
    print(f"pins {'WRITTEN' if args.apply else 'pending'}    : {len(manifest)}")
    for item in open_items[:20]:
        print(f"   {item[0]:<64} {','.join(item[1])}")
    if args.apply:
        out = CONFIGS / "_ax_campaign_closure_pins.json"
        out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"manifest -> {out.relative_to(ROOT)}")

    if args.check and open_items:
        print("CHECK FAILED: published campaign legs still inherit the default")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
