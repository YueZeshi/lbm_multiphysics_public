"""``basic:`` keys must be registered in both directions -- read and whitelisted.

The loader warns about any ``basic`` key that is not in ``_BASIC_KEYS``, and that
warning is the repo's guard against the worst silent downgrade there is ("the
solver is NOT running what you think").  A name can drift out of agreement with
the code in two ways, and both were observed:

* **consumed but not whitelisted** -> a false "It has NO effect" alarm on a key
  the loader *is* honouring.  ``units`` was found this way on (153
  configs).  ``pyroMassSourceEnthalpy`` is the same defect: it is read at
  ``_config_loader.py`` and pins the archived legs whose birth-enthalpy term the
  default flip would otherwise silently re-enable -- 8 configs were being told
  their own pin does nothing.  ``darcyExactIntegrator`` sat in the same state.
* **whitelisted but not consumed** -> accept-and-ignore, i.e. the silent no-op the
  warning exists to catch.  ``offlineCache`` was removed for exactly that on, then the ``basic.ibm`` merge union quietly put it back.

Neither direction is visible to compileall, ruff or a per-case leg: the sets are
data, and the reader lives in another module.  So the check is mechanical and
AST-only -- no Taichi, no config run, default lane.
"""

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"
LOADER = SRC / "config" / "_config_loader.py"

# Keys that carry no code path on purpose: provenance metadata written into every
# case file.  They must stay whitelisted (warning-free) and must stay here.
COSMETIC_KEYS = frozenset({"author", "date", "type"})


def whitelist_from_source(path: pathlib.Path = LOADER) -> set[str]:
    """The ``_BASIC_KEYS`` set literal, read as data rather than trusted as prose."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_BASIC_KEYS":
                    if not isinstance(node.value, ast.Set):
                        raise AssertionError(
                            f"_BASIC_KEYS at {path}:{node.lineno} is a "
                            f"{type(node.value).__name__}, not a set literal -- "
                            "this gate reads the literal, so it went blind")
                    out = set()
                    for elt in node.value.elts:
                        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
                            raise AssertionError(
                                f"_BASIC_KEYS element {ast.dump(elt)} is not a string "
                                "constant -- computed entries defeat registration checks")
                        out.add(elt.value)
                    return out
    raise AssertionError(f"no `_BASIC_KEYS = {{...}}` assignment in {path}")


def keys_read_from_basic(root: pathlib.Path = SRC) -> dict[str, list[str]]:
    """Every string key read off a dict named ``basic`` -> [where, ...].

    Covers ``basic.get("k")`` / ``basic.get("k", default)`` / ``basic["k"]``.
    A non-literal key (``basic.get(name)``) cannot be checked statically; the
    caller-visible consequence would be a new unregistered key, so the gate keys
    on the literal form only and records that limit here rather than pretending.
    """
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            key = None
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "basic" and node.args):
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    key = first.value
            elif (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                    and node.value.id == "basic"
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)):
                key = node.slice.value
            if key:
                found.setdefault(key, []).append(f"{path.relative_to(root)}:{node.lineno}")
    return found


def unregistered_reads(reads: dict[str, list[str]], whitelist: set[str]) -> set[str]:
    return set(reads) - whitelist


def unconsumed_whitelist_entries(reads: dict[str, list[str]], whitelist: set[str],
                                 cosmetic: frozenset[str] = COSMETIC_KEYS) -> set[str]:
    return set(whitelist) - set(reads) - cosmetic


def test_both_scans_read_something():
    """A gate that found zero names is not green, it is blind (repo precedent)."""
    whitelist = whitelist_from_source()
    reads = keys_read_from_basic()
    assert len(whitelist) >= 15, f"_BASIC_KEYS parsed to {sorted(whitelist)}"
    assert len(reads) >= 15, f"basic-key reads parsed to {sorted(reads)}"
    # The set literal may not repeat a name: a duplicate is a merge artifact that
    # silently hides which of the two branches won.
    text = LOADER.read_text(encoding="utf-8")
    tree = ast.parse(text)
    seen: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_BASIC_KEYS" for t in node.targets):
            seen = [e.value for e in node.value.elts]
    assert len(seen) == len(set(seen)), (
        f"duplicate names in _BASIC_KEYS: "
        f"{[n for n in set(seen) if seen.count(n) > 1]}")


def test_every_consumed_basic_key_is_registered():
    """No key the loader reads may be reported as having "NO effect"."""
    missing = unregistered_reads(keys_read_from_basic(), whitelist_from_source())
    assert not missing, (
        f"basic keys read by the code but missing from _BASIC_KEYS: {sorted(missing)}\n"
        "Each one makes a config that IS being honoured print 'It has NO effect'.")


def test_every_registered_basic_key_is_consumed():
    """No whitelisted name may be accept-and-ignore (the silent no-op)."""
    dead = unconsumed_whitelist_entries(keys_read_from_basic(), whitelist_from_source())
    assert not dead, (
        f"_BASIC_KEYS entries with no reader: {sorted(dead)}\n"
        "Accepting a key nobody consumes is the silent-degradation path this "
        "warning exists to close; drop it from the set or wire it up.")


def test_the_archived_pins_are_registered():
    """Name the two legs this gate exists for, so a future edit cannot re-drift.

    ``pyroMassSourceEnthalpy``: the archived strict legs pin it false to keep
    their digits (report §28.1); ``darcyExactIntegrator``: the documented opt-in
    for the 3 beta>2 legs whose Padé drag mapping flips sign.
    """
    whitelist = whitelist_from_source()
    reads = keys_read_from_basic()
    for key in ("pyroMassSourceEnthalpy", "darcyExactIntegrator", "units",
                "dragSeedCompensation"):
        assert key in whitelist, f"{key} missing from _BASIC_KEYS"
        assert key in reads, f"{key} is whitelisted but nothing reads it any more"


def test_the_gate_has_teeth():
    """Both directions must fire on their own kind of drift, and be separable."""
    reads = keys_read_from_basic()
    whitelist = whitelist_from_source()
    assert reads, "scan is blind -- the probes below would pass vacuously"

    # drift 1: a consumed name removed from the set -> only the registration leg dies
    tampered = whitelist - {"units"}
    assert unregistered_reads(reads, tampered) == {"units"}
    assert not unconsumed_whitelist_entries(reads, tampered)

    # drift 2: an invented name added -> only the accept-and-ignore leg dies
    tampered = whitelist | {"offlineCache"}
    assert not unregistered_reads(reads, tampered)
    assert unconsumed_whitelist_entries(reads, tampered) == {"offlineCache"}


# ── the removed keys: second, LOUDER registration table ─────────────────────
#
# A deleted key must not simply drop out of ``_BASIC_KEYS``: then a config that
# still carries it would only earn the unknown-key WARNING and keep running.
# The loader therefore keeps a ``_REMOVED_BASIC_KEYS`` table and RAISES from it,
# before the warning loop.  These legs pin that table as data, so a key cannot
# silently migrate from "removed" to "unknown warning".
REMOVED_KEYS_EXPECTED = frozenset({"flowFormat", "scalarStreamMode", "pyroMassSource"})


def removed_keys_from_source(path: pathlib.Path = LOADER) -> dict[str, str]:
    """The ``_REMOVED_BASIC_KEYS`` dict literal -> {key: reason}."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_REMOVED_BASIC_KEYS"
                for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise AssertionError(
                    f"_REMOVED_BASIC_KEYS at {path}:{node.lineno} is not a dict "
                    "literal -- this gate reads the literal, so it went blind")
            out: dict[str, str] = {}
            for key, value in zip(node.value.keys, node.value.values):
                if not (isinstance(key, ast.Constant)
                        and isinstance(key.value, str)):
                    raise AssertionError(
                        f"_REMOVED_BASIC_KEYS key {ast.dump(key)} is not a string "
                        "literal")
                if not (isinstance(value, ast.Constant)
                        and isinstance(value.value, str) and value.value.strip()):
                    raise AssertionError(
                        f"_REMOVED_BASIC_KEYS[{key.value!r}] is not a non-empty "
                        "string: a removal without a reason is a shrug")
                out[key.value] = value.value
            return out
    raise AssertionError(f"no `_REMOVED_BASIC_KEYS = {{...}}` assignment in {path}")


def test_the_removed_keys_are_registered_as_removed_not_unknown():
    removed = removed_keys_from_source()
    whitelist = whitelist_from_source()
    assert set(removed) == REMOVED_KEYS_EXPECTED, sorted(removed)
    for key, reason in removed.items():
        assert key not in whitelist, (
            f"{key} is both live-whitelisted and listed as removed")
        assert "removed" in reason, (key, reason)
        # and the boilerplate that tells the user WHAT TO DELETE is emitted
        assert "Delete the basic.{key} key from the config." in LOADER.read_text(
            encoding="utf-8"), (
            "the removal block no longer appends the delete instruction; a "
            "user is told the key died but not what to do about it")


def test_removal_raises_before_the_unknown_key_warning():
    """Order is the contract: the raise must win over the warning.

    A config carrying a removed key used to fall through to the generic
    unknown-key warning, which lets the run continue -- the one outcome a
    removal must never produce.
    """
    tree = ast.parse(LOADER.read_text(encoding="utf-8"))
    func = next((n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == "load_basic_config"),
                None)
    assert func is not None, "load_basic_config vanished -- scan read nothing"

    def _loop_over(name: str) -> ast.For | None:
        for node in ast.walk(func):
            if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
                    and isinstance(node.iter.func, ast.Attribute)
                    and node.iter.func.attr == "items"
                    and isinstance(node.iter.func.value, ast.Name)
                    and node.iter.func.value.id == name):
                return node
        return None

    removal_loop = _loop_over("_REMOVED_BASIC_KEYS")
    warning_loop = _loop_over("basic")
    assert removal_loop is not None, "no loop over _REMOVED_BASIC_KEYS"
    assert warning_loop is not None, "no loop over basic.items()"
    assert removal_loop.lineno < warning_loop.lineno, (
        f"removal loop at {removal_loop.lineno} must run before the warning loop "
        f"at {warning_loop.lineno}")
    # the removal loop must actually raise (a no-op loop would pass the order check)
    raises = [n for n in ast.walk(removal_loop) if isinstance(n, ast.Raise)]
    assert raises, "the removal loop does not raise -- it is a warning in disguise"
    assert "was removed" in ast.get_source_segment(
        LOADER.read_text(encoding="utf-8"), raises[0]), (
        "the raise does not name the removal")


def test_the_removal_scan_has_teeth(tmp_path):
    """Deleting an entry from the table must make the leg above fail."""
    text = LOADER.read_text(encoding="utf-8")
    tampered = text.replace('"scalarStreamMode": (',
                            '"scalarStreamModeRetired": (')
    assert tampered != text, "the table text moved -- update this probe"
    probe = tmp_path / "_config_loader_probe.py"
    probe.write_text(tampered, encoding="utf-8")
    got = removed_keys_from_source(probe)
    assert "scalarStreamMode" not in got, (
        "the scan still reported the removed entry -- it is not reading the file")
    assert "scalarStreamModeRetired" in got
