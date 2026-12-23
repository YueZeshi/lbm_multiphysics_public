"""Role: Run a case through the CLI with periodic ``faulthandler`` stack dumps, so a leg that
stalls between log lines names the kernel it is stuck in instead of just burning CPU.

Callers: manual, when a long leg stops advancing (``t(LU)`` frozen, samples stretched to step 0).
    The dump prints one Python stack per interval; a stack that repeats while ``nvidia-smi``
    reads 0 % utilisation means the process is inside Taichi compile/launch, not inside the GPU.
    Devlog e-2026-11-22-47 used it to show a fresh 3D leg stuck in ``step`` -> ``launch_kernel``
    while ``export_checkpoint`` had already returned.

Usage::

    python scripts/experiments/run_with_stack.py <config.yaml> [--every 90] [--log file]
"""

import argparse
import faulthandler
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="config yaml/json passed to the CLI")
    parser.add_argument("--every", type=int, default=90, metavar="S",
                        help="seconds between stack dumps (default: 90)")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="extra CLI arguments, e.g. --extra --restart auto")
    args = parser.parse_args(argv)
    faulthandler.dump_traceback_later(args.every, repeat=True)
    sys.path.insert(0, os.path.join(REPO, "src"))
    import cli  # noqa: E402  (import after sys.path so the checkout, not site-packages, wins)
    cli.run.main(args=["-c", args.config] + list(args.extra), standalone_mode=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
