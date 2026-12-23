"""te must use the ARCHIVED convention, or every te here is uncomparable.

The archived 688 K anchors (data/benchmark/ax688_ofalign_run_/) were
extracted by ax_thermochem_leg_matrix.py::anchors_from, which finds the first
sample at/below p*m0 and then LINEARLY INTERPOLATES between the bracketing
samples.  A first version of the precision instrument took the sample itself.

On this leg the two differ visibly, because wood loses roughly half its remaining
mass every 5 s near te10:

    te10  sample convention 340.0 s   interpolated 337.2 s   (archived 402.25 s)
    te90  sample convention 145.0 s   interpolated 140.6 s   (archived 140.80 s)

te90 is the diagnostic: 145.0 sits one whole sampling interval from the archive
while 140.59 lands within 0.15 %.  A reader using the other convention would
produce a tidy comparison table against the archive that is wrong by a whole
interval, with no error raised.

This gate pins the convention by RUNNING the instrument reader against the
archive on the sampling data the ladder produced, and it has a teeth leg: a
deliberately non-interpolating reader must FAIL the archive comparison.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
_INSTR = REPO / "scripts" / "experiments" / "ax_precision_sensitivity.py"
_SAMPLING = REPO / "_tmp" / "prec_prec400" / "f32" / "sampling"

# archive te90_s / te50_s / te10_s from the production run
_ARCHIVE_TE90 = 140.80


def _load_instrument():
    spec = importlib.util.spec_from_file_location("_prec_instr", _INSTR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_only_te90():
    """The non-interpolating reading, computed the way the first version did."""
    f = sorted(_SAMPLING.glob("wood_S_global_integral*.csv"))[0]
    body = chr(10).join(ln for ln in f.read_text(encoding="utf-8-sig").splitlines()
                       if not ln.startswith("#"))
    rows = list(csv.DictReader(io.StringIO(body)))
    keys = list(rows[0].keys())
    ts = [float(r[keys[0]]) for r in rows]
    vs = [float(r[keys[1]]) for r in rows]
    m0 = vs[0]
    for t, v in zip(ts, vs):
        if v <= 0.90 * m0:
            return t
    return None


@pytest.mark.skipif(not _SAMPLING.is_dir(),
                    reason="needs the 400 s f32 leg output (re-run the ladder)")
def test_te_convention_matches_the_archive_on_the_instrument_reader():
    """The instrument te must land on the archived te90 (within one interval)."""
    mod = _load_instrument()
    a = mod._read_anchors(_SAMPLING)
    got = a.get("te90")
    assert got is not None, "te90 not read at all"
    assert abs(got - _ARCHIVE_TE90) <= 5.0, (
        "te90 = %.2f s vs archived %.2f s: more than one sampling interval off,"
        " so the reader is not using the archive convention"
        % (got, _ARCHIVE_TE90))
    assert abs(got - _ARCHIVE_TE90) < 1.0, (
        "te90 = %.2f s, not close enough to the archive to be the same"
        " convention" % got)


@pytest.mark.skipif(not _SAMPLING.is_dir(),
                    reason="needs the 400 s f32 leg output (re-run the ladder)")
def test_te_reader_has_teeth_a_sample_only_reader_is_rejected():
    """A reader that takes the first SAMPLE at/below threshold must miss.

    Without this leg the gate above could pass for the wrong reason.  Here the
    non-interpolating reading is computed and shown to miss the archive by more
    than the gate tolerance.
    """
    mod = _load_instrument()
    a = mod._read_anchors(_SAMPLING)
    interpolated = a.get("te90")
    sample_only = _sample_only_te90()

    assert sample_only is not None
    assert abs(sample_only - _ARCHIVE_TE90) > 1.0, (
        "the two conventions now agree -- this teeth leg lost its teeth")
    assert abs(interpolated - sample_only) > 1.0, (
        "instrument te equals the sample convention: the interpolation is gone")
