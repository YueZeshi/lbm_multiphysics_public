"""Gate: every parity instrument states the same difference convention.

Role:
    Asserts that each acceptance instrument that prints a "d" column carries the
    literal "d = ours - reference" and never the opposite direction, so a reader can
    never mix two sign conventions in one table.
Callers:
    pytest (fast lane, tests/core).

Why: audit 5.175.6 recorded a deck where _tmp/thist.py printed d = ours - ref and
surface_phase.py printed d = ref - ours on adjacent pages; two readers took opposite
corrections from the same numbers. Audit 5.181 fixed surface_phase and made the
convention explicit everywhere, then found two further lies in the same tool (the
hot/cold columns indexed a masked subset with an unmasked index, and the last column
of the second table printed d150 under the header "ours@150"). A convention that only
lives in prose rots; this gate pins it to the source.
"""

from pathlib import Path

INSTRUMENTS = (
    "scripts/experiments/cb_judge.py",
    "scripts/experiments/cb_arm_table.py",
    "scripts/experiments/surface_phase.py",
    "scripts/experiments/surface_history.py",
)

OURS_MINUS_REF = "d = ours - reference"
REF_MINUS_OURS = "d = reference - ours"


def _read(rel):
    p = Path(__file__).resolve().parents[2] / rel
    assert p.is_file(), "instrument disappeared: %s" % rel
    return p.read_text(encoding="utf-8")


def test_every_instrument_carries_the_house_convention():
    assert len(INSTRUMENTS) >= 4, "NO TEETH: instrument list shrank to %d" % len(INSTRUMENTS)
    for rel in INSTRUMENTS:
        text = _read(rel)
        assert OURS_MINUS_REF in text, "%s does not state %r" % (rel, OURS_MINUS_REF)
        assert REF_MINUS_OURS not in text, "%s still carries the opposite convention" % rel


EMITTERS = ("print(", "out.append(", "SIGN_LINE =")


def test_convention_is_printed_not_just_documented():
    for rel in INSTRUMENTS:
        text = _read(rel)
        emitted = [ln for ln in text.splitlines()
                   if OURS_MINUS_REF in ln and any(tok in ln for tok in EMITTERS)]
        assert emitted, "%s states the convention but never emits it to output" % rel
