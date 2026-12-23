"""Config codec: one canonical reader/writer for case configs, YAML <-> JSON.

JSON is the machine-readable face (no indentation semantics -- balanced brackets is
correct), YAML the human face (comments carry the physics provenance).  A
mis-indented YAML block is still valid and silently re-parents keys, so automation
output goes through JSON and is converted here; an already mis-structured
hand-written YAML is caught by the `config_section_placement_scan` gate.

YAML always goes through ruamel (YAML 1.1 pyyaml reads ``1e-05`` as a str, which
PATCH write-back then poisons the config with).  Output additionally guarantees a
mantissa decimal point (``1e-05`` -> ``1.0e-05``) so both parsers agree.

YAML -> JSON is a LOSSY projection: lost comment lines are counted and reported,
and JSON -> YAML stamps the source name + sha256 at the top, so re-converting
overwrites hand edits (stated in the file, not just in docs).
"""

import argparse
import datetime
import hashlib
import io
import json
import math
import os
import sys

from ruamel.yaml import YAML
from ruamel.yaml.representer import RoundTripRepresenter

FORMAT_JSON = "json"
FORMAT_YAML = "yaml"

YAML_SUFFIXES = (".yaml", ".yml")
JSON_SUFFIXES = (".json",)

_HEADER_RULE = "# " + "-" * 74


class ConfigCodecError(ValueError):
    """Config could not be read / written.  Message always names the origin."""


def _represent_float(representer, data):
    """Emit floats so that BOTH ruamel and pyyaml read the same type.

    `repr(1e-05)` is ``'1e-05'``, which pyyaml (YAML 1.1) reads as a **string**;
    the mantissa decimal point costs nothing and removes the trap.
    """
    if data != data:
        return representer.represent_scalar("tag:yaml.org,2002:float", ".nan")
    if data == math.inf:
        return representer.represent_scalar("tag:yaml.org,2002:float", ".inf")
    if data == -math.inf:
        return representer.represent_scalar("tag:yaml.org,2002:float", "-.inf")
    text = repr(data)
    if "e" in text or "E" in text:
        mantissa, _, exponent = text.replace("E", "e").partition("e")
        if "." not in mantissa:
            mantissa += ".0"
        text = f"{mantissa}e{exponent}"
    return representer.represent_scalar("tag:yaml.org,2002:float", text)


class _LBMRepresenter(RoundTripRepresenter):
    """Subclass rather than mutating RoundTripRepresenter, which would install
    this float rule process-wide for every other ruamel user."""


_LBMRepresenter.add_representer(float, _represent_float)


class _LBMYAML(YAML):
    """ruamel round-trip engine with the repo's house style.

    `Representer` is swapped at class level because `YAML.representer` is a lazy
    read-only property; `indent(mapping=2, sequence=4, offset=2)` reproduces the
    repo's indented-sequence layout (ruamel's default puts dashes flush left).
    """

    Representer = _LBMRepresenter

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # ruamel rebinds `self.Representer` as an INSTANCE attribute, shadowing
        # the class-level swap unless it is repeated here.
        self.Representer = _LBMRepresenter
        self.default_flow_style = False
        self.width = 4096  # never wrap a number onto a continuation line
        self.indent(mapping=2, sequence=4, offset=2)


def _engine():
    return _LBMYAML()


# 非有限值 / 日期：JSON 与 YAML 的表达能力不同，差异必须显式
def _json_default(obj):
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if hasattr(obj, "item") and hasattr(obj, "dtype"):  # numpy scalar
        return obj.item()
    raise ConfigCodecError(f"value of type {type(obj).__name__!r} has no JSON representation")


def _reject_constant(name):
    raise ConfigCodecError(
        f"{name} is not valid JSON (and a case config has no business "
        f"containing it) — encode it as a string and say so explicitly"
    )


def count_comment_lines(text):
    """Count YAML comment lines, for the loss report on YAML -> JSON."""
    n = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            n += 1
        else:
            n += line.count(" #")
    return n


def sniff_format(path):
    """Dispatch on suffix; raise on anything we do not own."""
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix in JSON_SUFFIXES:
        return FORMAT_JSON
    if suffix in YAML_SUFFIXES:
        return FORMAT_YAML
    raise ConfigCodecError(
        f"cannot infer a config format from {path!r}: expected one of "
        f"{', '.join(JSON_SUFFIXES + YAML_SUFFIXES)}"
    )


def _no_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ConfigCodecError(
                f"duplicate JSON key {key!r} (an machine-authored file with a "
                f"repeated key silently keeps the LAST one — refusing)"
            )
        seen[key] = value
    return seen


def loads_json(text, origin="<json>"):
    try:
        data = json.loads(
            text, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant
        )
    except ConfigCodecError as exc:
        raise ConfigCodecError(f"{origin}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ConfigCodecError(
            f"{origin}: invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}"
        ) from None
    if not isinstance(data, dict):
        raise ConfigCodecError(
            f"{origin}: top level must be a JSON object (section map), got {type(data).__name__}"
        )
    return normalize_scalars(data)


def loads_yaml(text, origin="<yaml>"):
    try:
        data = _engine().load(io.StringIO(text))
    except Exception as exc:  # ruamel raises a wide family of errors
        raise ConfigCodecError(f"{origin}: invalid YAML: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigCodecError(
            f"{origin}: top level must be a mapping (section map), got {type(data).__name__}"
        )
    return normalize_scalars(data)


def normalize_scalars(node):
    """Make parsed scalars JSON-compatible.  Applied to EVERY parsed config.

    YAML 1.1 resolves an unquoted date to `datetime.date`, which JSON cannot carry
    (and any `json.dumps` on a parsed config would raise).  No loader reads a date
    field, so this is representation-only.
    """
    if isinstance(node, dict):
        return {k: normalize_scalars(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [normalize_scalars(v) for v in node]
    if isinstance(node, (datetime.datetime, datetime.date)):
        return node.isoformat()
    if hasattr(node, "item") and hasattr(node, "dtype"):  # numpy scalar
        return node.item()
    return node


def load_config_text(text, fmt, origin="<text>"):
    if fmt == FORMAT_JSON:
        return loads_json(text, origin)
    if fmt == FORMAT_YAML:
        return loads_yaml(text, origin)
    raise ConfigCodecError(f"{origin}: unknown format {fmt!r}")


def load_config(path, fmt=None, plain=False):
    """Load a case config from a .yaml/.yml/.json path.

    The single entry point for every caller (CLI, console backend, scripts): one
    parser, one strictness policy, one format dispatch.  `fmt` overrides the
    suffix sniff; `plain=True` strips ruamel node types back to dict/list.
    """
    fmt = fmt or sniff_format(path)
    with open(path, "r", encoding="utf-8-sig") as fh:
        text = fh.read()
    data = load_config_text(text, fmt, origin=str(path))
    return _to_plain(data) if plain else data


def dumps_json(obj, indent=2):
    """Machine form.  Non-finite floats are rejected: `Infinity` is not JSON."""
    try:
        return json.dumps(
            obj, indent=indent, ensure_ascii=False, allow_nan=False, default=_json_default
        )
    except ValueError as exc:
        raise ConfigCodecError(f"cannot write JSON: {exc}") from None


def dumps_yaml(obj, header=None):
    """Human form.  `header` is a list of comment lines placed on top."""
    buf = io.StringIO()
    try:
        _engine().dump(_to_plain(obj), buf)
    except Exception as exc:
        raise ConfigCodecError(f"cannot write YAML: {exc}") from None
    body = buf.getvalue()
    if not header:
        return body
    lead = "\n".join(f"# {line}" if line else "#" for line in header)
    return f"{_HEADER_RULE}\n{lead}\n{_HEADER_RULE}\n{body}"


def _to_plain(obj):
    """Strip ruamel-specific node types so the output carries no private tags."""
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _provenance_header(src_path, payload, extra=()):
    digest = hashlib.sha256(payload).hexdigest()[:16]
    lines = [
        "GENERATED FILE -- produced from JSON by json2yaml.",
        f"  source file : {src_path}",
        f"  source sha256: {digest}",
        "",
        "Hand edits made here are LOST the next time the JSON is re-converted.",
        "To make an edit stick, change the JSON (or stop re-converting).",
    ]
    lines.extend(extra)
    return lines


def convert(source, target, *, header=True, overwrite=False):
    """Convert `source` (json<->yaml) into `target`; returns (path, stats).

    Refuses to clobber `target` unless `overwrite` -- a re-run must not silently
    eat a human's hand-edited YAML.
    """
    src_fmt = sniff_format(source)
    dst_fmt = sniff_format(target)
    if src_fmt == dst_fmt:
        raise ConfigCodecError(
            f"refusing a {src_fmt} -> {dst_fmt} conversion (source and target "
            f"are the same format; that would be a copy, not a conversion)"
        )
    if os.path.exists(target) and not overwrite:
        raise ConfigCodecError(
            f"{target} already exists -- pass overwrite=True (or --force) to "
            f"replace it; hand edits would be lost otherwise"
        )
    with open(source, "r", encoding="utf-8-sig") as fh:
        payload = fh.read()
    data = load_config_text(payload, src_fmt, origin=str(source))
    if dst_fmt == FORMAT_YAML:
        head = (
            _provenance_header(os.path.basename(source), payload.encode("utf-8"))
            if header
            else None
        )
        text = dumps_yaml(data, header=head)
    else:
        text = dumps_json(data) + "\n"
        lost = count_comment_lines(payload)
        if lost:
            print(
                f"warning: {lost} comment line(s) in {source} cannot be "
                f"represented in JSON and were dropped",
                file=sys.stderr,
            )
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return target, {"format": dst_fmt, "bytes": len(text.encode("utf-8"))}


# console entries: json2yaml / yaml2json
def _cli_convert(argv, want, help_text):
    parser = argparse.ArgumentParser(
        prog=f"{want}2{'yaml' if want == 'json' else 'json'}",
        description=help_text,
    )
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--force", action="store_true", help="overwrite an existing target file")
    parser.add_argument("--stdout", action="store_true", help="write to stdout instead of a file")
    args = parser.parse_args(argv)
    try:
        if args.stdout:
            fmt = sniff_format(args.source)
            with open(args.source, "r", encoding="utf-8-sig") as fh:
                payload = fh.read()
            data = load_config_text(payload, fmt, origin=args.source)
            sys.stdout.write(dumps_yaml(data) if fmt == FORMAT_JSON else dumps_json(data))
            return 0
        target, stats = convert(args.source, args.target, overwrite=args.force)
    except ConfigCodecError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {target} ({stats['format']}, {stats['bytes']} bytes)")
    return 0


def cli_json2yaml(argv=None):
    """Convert a JSON case config into the human-facing YAML form."""
    return _cli_convert(
        argv,
        FORMAT_JSON,
        "Convert a JSON case config to YAML (human-editable form). "
        "The emitted YAML carries a provenance header; re-running "
        "overwrites any hand edits, so pass --force knowingly.",
    )


def cli_yaml2json(argv=None):
    """Project a YAML case config into JSON.  LOSSY: comments are counted and
    reported on stderr."""
    return _cli_convert(
        argv,
        FORMAT_YAML,
        "Convert a YAML case config to JSON (machine-readable form). "
        "Comments are dropped -- the YAML file stays the human "
        "source of truth.",
    )
