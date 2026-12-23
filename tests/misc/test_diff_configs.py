"""Gate: diff_configs.py must separate intended from unintended config differences.

Why the tool matters: every derived twin in this campaign is text surgery (R50). It has
already produced one silent over-reach (rewriting only `output_dir` while `vtk.path` /
`checkpoint.path` / `snapshot.path` stayed inside the donor's evidence tree, devlog e-35)
and one under-reach (`t=0` tab in a heading). A set difference with an explicit allow-list
is the cheap check that the derived case is "the donor except where I said".
"""

from __future__ import annotations

import textwrap

import pytest

from scripts.experiments import diff_configs


def _write(tmp_path, name: str, body: str):
    p = tmp_path / name
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return str(p)


DONOR = """\
    module:
      temperature: true
      chemistry: true
    timeControl:
      endTime: 150.0
    outputControl:
      vtk:
        path: runs/donor/vtk
    thermalPropertiesFluid:
      capacity:
        type: NASA7
        data:
        - - 1.0
          - 2.0
    sampling:
      output_dir: runs/donor/case
"""

DERIVED_CLEAN = """\
    module:
      temperature: true
      chemistry: false
    timeControl:
      endTime: 60.0
    outputControl:
      vtk:
        path: runs/derived/vtk
    thermalPropertiesFluid:
      capacity:
        type: constant
        value: 1100.0
    sampling:
      output_dir: runs/derived/case
"""


def test_intended_differences_are_accepted(tmp_path, capsys) -> None:
    donor = _write(tmp_path, "donor.yaml", DONOR)
    derived = _write(tmp_path, "derived.yaml", DERIVED_CLEAN)
    rc = diff_configs.main(
        [
            "--donor", donor, "--derived", derived,
            "--expect", "module.chemistry",
            "--expect", "timeControl.endTime",
            "--expect", "outputControl",
            "--expect", "thermalPropertiesFluid",
            "--expect", "sampling.output_dir",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "unexpected: 0" in out


def test_a_stray_path_change_is_reported(tmp_path, capsys) -> None:
    """The e-35 shape: a sink the rewrite forgot shows up as UNEXPECTED."""
    donor = _write(tmp_path, "donor.yaml", DONOR)
    derived = _write(tmp_path, "derived.yaml", DERIVED_CLEAN)
    rc = diff_configs.main(
        [
            "--donor", donor, "--derived", derived,
            "--expect", "module.chemistry",
            "--expect", "timeControl.endTime",
            "--expect", "thermalPropertiesFluid",
            "--expect", "sampling.output_dir",
            # deliberately NOT allowing outputControl: the vtk path moved
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "UNEXPECTED outputControl.vtk.path" in captured.err


def test_identical_documents_have_no_teeth(tmp_path, capsys) -> None:
    donor = _write(tmp_path, "donor.yaml", DONOR)
    rc = diff_configs.main(["--donor", donor, "--derived", donor])
    assert rc == 2
    assert "identical" in capsys.readouterr().err


def test_missing_file_has_no_teeth(tmp_path, capsys) -> None:
    donor = _write(tmp_path, "donor.yaml", DONOR)
    rc = diff_configs.main(["--donor", donor, "--derived", str(tmp_path / "nope.yaml")])
    assert rc == 2
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["module: [unclosed", "\t- tab: 1"])
def test_unparsable_yaml_has_no_teeth(tmp_path, capsys, bad: str) -> None:
    donor = _write(tmp_path, "donor.yaml", DONOR)
    broken = tmp_path / "broken.yaml"
    broken.write_text(bad, encoding="utf-8")
    rc = diff_configs.main(["--donor", donor, "--derived", str(broken)])
    assert rc == 2
