"""Build the T879 pyrolysis benchmark case on the ax pressure carrier.

Role:
    Generate a ``basic.flowProperties.eqSplit: pressure`` variant of the T879
    leak benchmark config by TEXT SURGERY (R50 -- never a YAML round-trip:
    comments, key order and quoting must survive).  The variant is the fixture
    of the full-time acceptance leg in report 8.38.3; the source config stays
    the density-arm reference.
Callers:
    Reproduces the acceptance fixture quoted in
     8.38.3.

Example:
    # smoke (20 steps): the round-10 first-light fixture
    python scripts/experiments/ax_t879_pressure_arm_variant.py --end-time 0.05

    # full-time acceptance (200 000 steps / 500 s), outputs parked out of range
    python scripts/experiments/ax_t879_pressure_arm_variant.py \\
        --end-time 500.0 --no-outputs \\
        --out _tmp/t879_leak_pressure_500.yaml
"""
from __future__ import annotations

import argparse
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = (ROOT / "benchmarks/park3_ax/leak_low_2026-10-25"
                  / "ax_T879_leak_dc1e5.yaml")
DEFAULT_OUT = (ROOT / "benchmarks/park3_ax/leak_low_2026-10-25"
               / "ax_T879_leak_dc1e5_pressure_arm.yaml")

_NAME = "  name: park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_ax_T879_leak_dc1e5"
_EOS = ("  eos: compressible               # 2026-09-29 改声明：本族物理=弱可压理想气体\n")
_ARMS = ("  eqSplit: pressure         # zeroth moment = Theta = p/cs^2 "
         "(report 8.38)\n"
         "  eqRefDensity: 1.0         # constant mass carrier n "
         "(physical Darcy book)\n")


def build_variant(source: pathlib.Path, out: pathlib.Path, *, arch: str,
                  end_time: float, outputs: bool, dt: float | None) -> str:
    """Return the patched config text; raises if a marker is missing."""
    text = source.read_text(encoding="utf-8")
    if "eqSplit:" in text:
        raise ValueError("%s already declares eqSplit: -- point at the "
                         "density-arm source config" % source)
    markers = (_NAME + "\n", "  arch: cuda\n", "  pressureEvolution: true\n",
               "  endTime: 500\n", _EOS)
    for marker in markers:
        if marker not in text:
            raise ValueError("source config lacks the expected marker %r"
                             % marker)
    text = text.replace(_NAME + "\n", _NAME + "_pressure_arm\n", 1)
    text = text.replace("  arch: cuda\n", "  arch: %s\n" % arch, 1)
    text = text.replace(
        "  pressureEvolution: true\n",
        "  pressureEvolution: false  # pressure arm: the affine p_abs ledger "
        "is refused (R16)\n", 1)
    text = text.replace(_EOS, _EOS + _ARMS, 1)
    if not end_time > 0.0:
        raise ValueError("--end-time must be positive, got %r" % (end_time,))
    n_steps = int(round(end_time / 0.0025))
    text = text.replace(
        "  endTime: 500\n",
        "  endTime: %r  # %d steps @ DT 2.5e-3\n" % (float(end_time), n_steps), 1)
    if dt is not None:
        text = text.replace("  DT: 2.5e-3\n", "  DT: %r\n" % float(dt), 1)
    if not outputs:
        for sec, interval in (("vtk", "800.0"), ("checkpoint", "50.0"),
                              ("snapshot", "100000")):
            old = "    interval: %s\n" % interval
            if old not in text:
                raise ValueError("%s output block lacks %r" % (sec, old))
            text = text.replace(old, "    interval: 1.0e9\n", 1)
    if "\r" in text:
        raise ValueError("patched text contains CR -- keep the file LF")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=pathlib.Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--arch", default="cpu",
                    help="cpu|cuda (cpu is the reproducible acceptance arch)")
    ap.add_argument("--end-time", type=float, default=0.05,
                    help="physical seconds; 500.0 = full TGA window")
    ap.add_argument("--no-outputs", action="store_true",
                    help="park vtk/checkpoint/snapshot intervals out of range")
    ap.add_argument("--dt", type=float, default=None,
                    help="override timeControl.DT (default: keep the source)")
    args = ap.parse_args(argv)
    text = build_variant(args.source, args.out, arch=args.arch,
                         end_time=args.end_time, outputs=not args.no_outputs,
                         dt=args.dt)
    print("wrote %s (%d lines)" % (args.out, text.count("\n")))
    print("run with: PYTHONPATH=src python src/cli.py -c %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
