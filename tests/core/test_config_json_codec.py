"""Config codec (YAML <-> JSON) — the automation-facing half of the config story.

Read `src/LBM/config/_config_codec.py`'s module docstring for the incident that
motivated the module.  The tests below are deliberately written so that each one
FAILS if the property it names is broken — a test that cannot fail is worse than
no test, because it converts an open risk into a closed one.
"""

import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest
import yaml as pyyaml

from LBM.config._case_factory import build_case
from LBM.config._config_codec import (
    ConfigCodecError,
    convert,
    count_comment_lines,
    dumps_json,
    dumps_yaml,
    load_config,
    loads_json,
    loads_yaml,
    sniff_format,
)
from LBM.config._config_validator import validate_config

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.harness import add_path

add_path("scripts", "experiments")
from config_codec_census import audit, skeleton  # noqa: E402

CONFIG_DIR = os.path.join(REPO, "configs")
# A shipped ax case with comments, species, reactions and float science in it.
SAMPLE = "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
_COUNTER = itertools.count()


def sample_path():
    return os.path.join(CONFIG_DIR, SAMPLE)


@pytest.fixture
def workdir():
    """Writable scratch dir.  Deliberately NOT pytest's `tmp_path`.

    Root cause of the `tmp_path` failure here is `tempfile.mkdtemp`: on this
    machine a directory it creates comes back unwritable (mode 0700 maps onto a
    restrictive ACL), so every leg dies in fixture setup with PermissionError
    before the test body runs.  `pathlib.mkdir` is unaffected, so this fixture
    builds its own unique directory under the repo's gitignored `_tmp/`.
    """
    base = pathlib.Path(REPO) / "_tmp" / "pytest-config-codec"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"run-{os.getpid()}-{next(_COUNTER)}"
    path.mkdir(exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# the interchangeability property: same case, either format, same solver input
# ---------------------------------------------------------------------------
class TestFormatInterchange:
    def test_json_and_yaml_of_the_same_case_are_identical(self):
        original = load_config(sample_path(), plain=True)
        text = dumps_json(original)
        assert loads_json(text) == original

    def test_yaml_survives_the_full_round_trip_including_key_order(self):
        """`==` ignores dict order; the loader does not care but reviewers do.

        More importantly `==` DOES catch the type drift this whole module
        exists to prevent, so it is asserted on both YAML and JSON legs.
        """
        original = load_config(sample_path(), plain=True)
        via_json = loads_json(dumps_json(original))
        via_yaml = loads_yaml(dumps_yaml(via_json))
        assert skeleton(via_json) == skeleton(original)
        assert skeleton(via_yaml) == skeleton(original)

    def test_order_is_preserved_not_merely_equality(self):
        original = load_config(sample_path(), plain=True)
        via_json = loads_json(dumps_json(original))
        assert list(via_json) == list(original)
        for section in original:
            if isinstance(original[section], dict) and isinstance(via_json[section], dict):
                assert list(via_json[section]) == list(original[section])

    def test_a_json_case_loads_and_validates_identically_to_its_yaml(self, workdir):
        yaml_cfg = load_config(sample_path(), plain=True)
        json_file = workdir / "case.json"
        json_file.write_text(dumps_json(yaml_cfg), encoding="utf-8")

        from_json = load_config(str(json_file), plain=True)
        assert from_json == yaml_cfg
        assert validate_config(dict(from_json), dim=2) == 0


def test_json_cli_input_normalizes_through_yaml_before_solver(monkeypatch, workdir):
    """The CLI's JSON path must use the canonical JSON -> YAML adapter."""
    from click.testing import CliRunner

    import cli as cli_module

    cfg = build_case(dim=2, nx=8, ny=8)
    json_path = workdir / "case.json"
    json_path.write_text(dumps_json(cfg), encoding="utf-8")
    observed = {}

    monkeypatch.setattr(cli_module, "validate_config", lambda data, dim, source_path=None: 0)
    monkeypatch.setattr(cli_module, "clean_outputs", lambda: (0, 0))
    monkeypatch.setattr(cli_module, "launch_visualizer", lambda path: None)

    # --check-config exits before preflight/solver; observe canonical YAML at
    # the validation seam, which is shared with the solver input path.
    def validate(data, dim, source_path=None):
        observed["config"] = data
        return 0

    monkeypatch.setattr(cli_module, "validate_config", validate)
    result = CliRunner().invoke(cli_module.run, ["-c", str(json_path), "--check-config"])
    assert result.exit_code == 0, result.output
    assert observed["config"] == cfg


# ---------------------------------------------------------------------------
class TestFloatRepresentation:
    def test_pyyaml_reads_emitted_floats_as_floats_not_strings(self):
        """Without the mantissa decimal point this is a silent type change.

        `case_store.py` records the same trap from the other direction: pyyaml
        reads `1e-05` as str, a PATCH writes it back, the config is poisoned.
        The codec removes the dependence on "everyone happens to use ruamel".
        """
        obj = {"basic": {"DT": 1e-05, "big": 1e16, "plain": 2.0}}
        emitted = loads_yaml(dumps_yaml(obj))
        assert isinstance(emitted["basic"]["DT"], float)
        as_pyyaml = pyyaml.safe_load(dumps_yaml(obj))
        assert isinstance(as_pyyaml["basic"]["DT"], float)
        assert isinstance(as_pyyaml["basic"]["big"], float)
        assert as_pyyaml["basic"]["plain"] == 2.0

    def test_real_config_survives_pyyaml_with_float_types_intact(self):
        text = dumps_yaml(load_config(sample_path(), plain=True))
        via_pyyaml = pyyaml.safe_load(text)
        original = load_config(sample_path(), plain=True)
        # 1.6534391534391534e-07 and friends must not have become strings
        diff = original["thermalPropertiesSolid"]["thermalDiff"]["value"]
        assert isinstance(via_pyyaml["thermalPropertiesSolid"]["thermalDiff"]["value"], float)
        assert via_pyyaml["thermalPropertiesSolid"]["thermalDiff"]["value"] == diff

    def test_skeleton_can_tell_a_numeric_string_from_a_number(self):
        """Instrument resolution: the census cannot see this drift if the
        comparison collapses both to 'a string'."""
        assert skeleton({"a": 1e-05}) != skeleton({"a": "1e-05"})
        assert skeleton({"a": 1.0}) == skeleton({"a": 1.0})


# ---------------------------------------------------------------------------
# the WRITE side: every writer must obey the codec's float rule
# ---------------------------------------------------------------------------
# Background : the trap above was only ever pinned on the *reader*
# side (`dumps_yaml` in this module). Three writers each carried their own bare
# ruamel engine and emitted `DT: 1e-05`:
#   * `_case_factory.write_case`  <- console create/PATCH write-back
#   * `bridge.dump_yaml`          <- /cases/{id}/yaml, preview, import response
#   * (`bridge.load_yaml` reads, so it does not emit, but it used a different
#     engine on the way in: `typ="safe", pure=True`)
# Under ruamel that is invisible, which is exactly why it survived: the two
# formats agreed for the wrong reason. Re-read by a YAML 1.1 parser, those
# files turn `1e-05` into a *string*.
#
# The gate below is deliberately written against the OBSERVABLE contract
# (read the emitted text with a YAML 1.1 parser, demand a float) rather than
# against the implementation (assert some module was imported). That way it
# keeps having teeth if the writer is rewritten.
class TestWritePathFloatRule:
    """Every config writer must produce floats pyyaml can read back as floats."""

    @staticmethod
    def _assert_pyyaml_reads_floats(text, origin):
        as_pyyaml = pyyaml.safe_load(text)
        assert isinstance(as_pyyaml["timeControl"]["DT"], float), (
            f"{origin} emitted a float that pyyaml reads as "
            f"{type(as_pyyaml['timeControl']['DT']).__name__!r} — the mantissa "
            f"decimal point was dropped, so the file is poisoned for every "
            f"YAML 1.1 reader"
        )
        assert as_pyyaml["timeControl"]["DT"] == 1e-05
        assert isinstance(as_pyyaml["flowProperties"]["viscosity"]["value"], float)

    def test_write_case_obeys_the_codec(self, workdir):
        """The console's create/PATCH write path (`case_store` -> `bridge` ->
        `write_case`).  This leg failed before."""
        from LBM.config._case_factory import build_case, write_case

        cfg = build_case(dim=2, nx=8, ny=8, viscosity=1.5e-05, dt=1e-05)
        path = write_case(cfg, str(workdir / "case.yaml"))
        text = pathlib.Path(path).read_text(encoding="utf-8")
        self._assert_pyyaml_reads_floats(text, "write_case")

    def test_write_case_uses_unix_line_endings(self, workdir):
        """Windows default text mode translates \\n to \\r\\n on write.

        Not cosmetic: a CRLF config makes every cross-platform diff red and
        some hand-written regexes in the scripts/ instruments miss.
        """
        from LBM.config._case_factory import build_case, write_case

        cfg = build_case(dim=2, nx=8, ny=8)
        raw = pathlib.Path(write_case(cfg, str(workdir / "crlf.yaml"))).read_bytes()
        assert b"\r\n" not in raw

    def test_console_bridge_dump_yaml_obeys_the_codec(self, workdir):
        """`GET /cases/{id}/yaml`, `/cases/preview`, `/cases/import` responses."""
        bridge = self._bridge()
        cfg = build_case(dim=2, nx=8, ny=8, viscosity=1.5e-05, dt=1e-05)
        self._assert_pyyaml_reads_floats(bridge.dump_yaml(cfg), "bridge.dump_yaml")

    def test_console_bridge_reads_back_its_own_write(self, workdir):
        """Round-trip through the console seam, not just through the codec.

        A writer that obeys the rule but a reader that re-strings the value
        would still poison the case on the next PATCH.
        """
        bridge = self._bridge()
        cfg = build_case(dim=2, nx=8, ny=8, viscosity=1.5e-05, dt=1e-05)
        text = bridge.dump_yaml(cfg)
        loaded = bridge.load_yaml(text)
        assert float(loaded["timeControl"]["DT"]) == 1e-05
        assert skeleton(loaded) == skeleton(cfg)

    @staticmethod
    def _bridge():
        """Import the console bridge.

        Deliberately NOT a `pytest.skip`.  First version of this gate skipped
        when the import failed, and the seed-back experiment caught exactly
        why that is wrong: I broke `bridge.py`, both console legs went SKIP,
        and the suite printed green (3 passed, 2 skipped) while the thing under
        test was dead on the floor.  That is this repo's standing "SKIP is not
        green" trap (AGENTS: the `%TEMP%` family was 20 modules of setup-stage
        red dressed up as environment noise, and the fix is never to soften a
        gate into a skip).

        The bridge needs only ruamel + this repo's own `settings`; the console's
        optional HTTP deps (fastapi/httpx) are not in that path.  If the import
        genuinely cannot work here, the test must fail and name the reason —
        an unimportable bridge is a real defect in a repo that ships one.
        """
        sys.path.insert(0, os.path.join(REPO, "frontend"))
        try:
            from server.services import bridge  # type: ignore
        except Exception as exc:  # pragma: no cover - a real breakage
            raise AssertionError(
                f"console bridge must be importable for the codec contract to "
                f"hold on the Console write path, but importing it raised "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return bridge

    def test_a_bare_engine_still_produces_the_poison(self, workdir):
        """The negative control: prove the gate can go red.

        This is the exact pre- code path, kept as a leg on purpose.
        If someone 'simplifies' `write_case` back to a bare `ruamel.yaml.YAML()`
        and this test goes red while the three above stay green, the gate is
        measuring the wrong thing and needs re-aiming.
        """
        import ruamel.yaml

        cfg = build_case(dim=2, nx=8, ny=8, viscosity=1.5e-05, dt=1e-05)
        engine = ruamel.yaml.YAML()
        engine.default_flow_style = False
        path = workdir / "bare.yaml"
        with open(path, "w", encoding="utf-8") as fh:
            engine.dump(cfg, fh)
        as_pyyaml = pyyaml.safe_load(path.read_text(encoding="utf-8"))
        assert not isinstance(as_pyyaml["timeControl"]["DT"], float), (
            "pyyaml now reads `1e-05` as a float — the trap this whole module "
            "guards against is gone; the codec's mantissa rule may be retired "
            "(but check ruamel too before believing it)"
        )


# ---------------------------------------------------------------------------
# strictness: what an machine-authored file gets instead of silent acceptance
# ---------------------------------------------------------------------------
class TestStrictness:
    def test_duplicate_json_key_is_refused_and_named(self):
        with pytest.raises(ConfigCodecError) as exc:
            loads_json('{"basic": {"arch": "cpu"}, "basic": {"arch": "gpu"}}')
        assert "basic" in str(exc.value)

    @pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_json_constants_are_refused(self, literal):
        with pytest.raises(ConfigCodecError):
            loads_json('{"basic": {"x": %s}}' % literal)

    def test_non_finite_float_cannot_be_written_as_json(self):
        with pytest.raises(ConfigCodecError):
            dumps_json({"basic": {"x": float("inf")}})

    def test_json_top_level_must_be_an_object(self):
        with pytest.raises(ConfigCodecError):
            loads_json("[1, 2, 3]")

    def test_yaml_top_level_must_be_a_mapping(self):
        with pytest.raises(ConfigCodecError):
            loads_yaml("- a\n- b\n")

    def test_unknown_suffix_is_refused_rather_than_guessed(self):
        with pytest.raises(ConfigCodecError) as exc:
            sniff_format("case.txt")
        assert ".yaml" in str(exc.value)

    @pytest.mark.parametrize(
        "name,fmt", [("a.yaml", "yaml"), ("a.yml", "yaml"), ("a.json", "json")]
    )
    def test_suffix_dispatch(self, name, fmt):
        assert sniff_format(name) == fmt

    def test_date_scalars_are_normalised_so_both_formats_agree(self):
        yaml_date = loads_yaml("basic:\n  date: 2026-09-21\n")
        json_date = loads_json('{"basic": {"date": "2026-09-21"}}')
        assert yaml_date == json_date
        assert isinstance(yaml_date["basic"]["date"], str)

    def test_broken_json_names_line_and_column(self):
        with pytest.raises(ConfigCodecError) as exc:
            loads_json('{\n  "basic": {\n    "arch": \n  }\n}', origin="case.json")
        assert "case.json" in str(exc.value)


# ---------------------------------------------------------------------------
# file-level conversion: the machine -> human -> solver workflow
# ---------------------------------------------------------------------------
class TestConversion:
    def test_json2yaml_command_writes_editable_yaml(self, workdir, capsys):
        from LBM.config._config_codec import cli_json2yaml

        src = workdir / "case.json"
        src.write_text(dumps_json(load_config(sample_path(), plain=True)), encoding="utf-8")
        dst = workdir / "case.yaml"

        assert cli_json2yaml([str(src), str(dst)]) == 0
        assert "wrote" in capsys.readouterr().out
        assert "GENERATED FILE" in dst.read_text(encoding="utf-8")
        assert load_config(str(dst), plain=True) == load_config(str(src), plain=True)

        # Manual edits are protected unless the user explicitly opts in.
        assert cli_json2yaml([str(src), str(dst)]) == 1
        assert cli_json2yaml([str(src), str(dst), "--force"]) == 0

    def test_json_to_yaml_writes_a_provenance_header_and_refuses_to_clobber(self, workdir):
        src = workdir / "case.json"
        src.write_text(dumps_json(load_config(sample_path(), plain=True)), encoding="utf-8")
        dst = workdir / "case.yaml"

        convert(str(src), str(dst))
        header = dst.read_text(encoding="utf-8")
        assert "GENERATED FILE" in header
        assert src.name in header
        assert load_config(str(dst), plain=True) == load_config(str(src), plain=True)

        with pytest.raises(ConfigCodecError) as exc:
            convert(str(src), str(dst))
        assert "hand edit" in str(exc.value).lower()
        convert(str(src), str(dst), overwrite=True)  # explicit is fine

    def test_yaml_to_json_reports_the_comment_loss(self, workdir, capsys):
        src = workdir / "case.yaml"
        src.write_text("# one\nbasic:  # two\n  arch: cpu  # three\n", encoding="utf-8")
        dst = workdir / "case.json"
        convert(str(src), str(dst))
        assert count_comment_lines(src.read_text(encoding="utf-8")) == 3
        assert "3 comment line(s)" in capsys.readouterr().err
        assert json.loads(dst.read_text(encoding="utf-8")) == {"basic": {"arch": "cpu"}}

    def test_same_format_conversion_is_refused(self, workdir):
        a = workdir / "a.yaml"
        a.write_text("basic:\n  arch: cpu\n", encoding="utf-8")
        with pytest.raises(ConfigCodecError):
            convert(str(a), str(workdir / "b.yaml"))

    def test_console_entry_points_are_declared(self):
        with open(os.path.join(REPO, "pyproject.toml"), encoding="utf-8") as fh:
            text = fh.read()
        assert 'json2yaml = "LBM.config._config_codec:cli_json2yaml"' in text
        assert 'yaml2json = "LBM.config._config_codec:cli_yaml2json"' in text


# ---------------------------------------------------------------------------
# the census gate — including proof that it can go red
# ---------------------------------------------------------------------------
class TestCensusGate:
    def test_gate_is_green_on_the_shipped_configs(self):
        assert audit(sample_path()) == []

    def test_gate_reports_its_denominator(self, capsys):
        from config_codec_census import main

        assert main([]) == 0
        out = capsys.readouterr().out
        assert "configs audited:" in out
        assert "0" in out

    def test_gate_fails_when_a_section_header_is_lost(self, workdir):
        """The exact defect class from merge 8d23297d.

        The `flowProperties:` header goes missing, its keys fall into
        `timeControl`, and five of six campaign temperatures stopped loading.
        Every Python-side merge gate missed it; this one must not.
        """
        broken = workdir / "broken.yaml"
        broken.write_text(
            "basic:\n"
            "  dimension: 2\n"
            "  arch: cpu\n"
            "timeControl:\n"
            "  startTime: 0\n"
            "  endTime: 1.0\n"
            "  DT: 1.0e-3\n"
            "  openZScalarBC: true\n"
            "  viscosity:\n"
            "    type: constant\n"
            "    value: 1.5e-5\n",
            encoding="utf-8",
        )
        problems = audit(str(broken))
        assert problems, "the gate must not be green on a headerless config"
        assert any("validate_config" in p for p in problems)

    def test_gate_fails_when_a_config_carries_a_scalar_json_cannot_express(self, workdir):
        weird = workdir / "inf.yaml"
        weird.write_text("basic:\n  dimension: 2\n  arch: cpu\n  T: .inf\n", encoding="utf-8")
        problems = audit(str(weird))
        assert any("codec failed" in p for p in problems)

    def test_gate_fails_when_the_config_cannot_even_be_read(self, workdir):
        junk = workdir / "junk.yaml"
        junk.write_text("basic:\n  arch: [unclosed\n", encoding="utf-8")
        problems = audit(str(junk))
        assert any("load failed" in p for p in problems)


# ---------------------------------------------------------------------------
# CLI wiring (subprocess, because the click wiring is the thing under test)
# ---------------------------------------------------------------------------
def _cli(*args, cwd):
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
    return subprocess.run(
        [sys.executable, "-m", "cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.mark.slow
class TestCliJsonWorkflow:
    def test_json_config_is_accepted_by_check_config(self, workdir):
        yaml_cfg = load_config(sample_path(), plain=True)
        case_json = workdir / "case.json"
        case_json.write_text(dumps_json(yaml_cfg), encoding="utf-8")

        proc = _cli("-c", str(case_json), "--check-config", cwd=str(workdir))
        assert "PASSED" in proc.stdout, proc.stdout + proc.stderr

    def test_emit_yaml_refuses_to_overwrite_without_force(self, workdir):
        src = workdir / "case.json"
        src.write_text(dumps_json(load_config(sample_path(), plain=True)), encoding="utf-8")
        out = workdir / "case.yaml"

        first = _cli("-c", str(src), "--emit-yaml", str(out), cwd=str(workdir))
        assert first.returncode == 0, first.stdout + first.stderr
        assert load_config(str(out), plain=True) == load_config(str(src), plain=True)

        out.write_text("# a human edited this\n", encoding="utf-8")
        second = _cli("-c", str(src), "--emit-yaml", str(out), cwd=str(workdir))
        assert second.returncode == 1
        assert "hand edits" in (second.stdout + second.stderr)

        third = _cli("-c", str(src), "--emit-yaml", str(out), "--emit-force", cwd=str(workdir))
        assert third.returncode == 0, third.stdout + third.stderr

    def test_malformed_json_fails_loudly_with_the_file_named(self, workdir):
        bad = workdir / "bad.json"
        bad.write_text('{"basic": {"arch": }}', encoding="utf-8")
        proc = _cli("-c", str(bad), "--check-config", cwd=str(workdir))
        assert proc.returncode == 1
        assert "bad.json" in (proc.stdout + proc.stderr)
