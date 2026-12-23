"""Role: CLI that reports whether ``.venv``'s console scripts launch this checkout.

Callers: humans and agents following CONTRIBUTING.md §2 (`lbm -c configs/<case>.yaml`)

Exit codes: 0 = every launcher points at this venv, 1 = a launcher points at a
foreign checkout (the command would execute another repository's code),
2 = nothing to check (no launcher found) — never report "OK" without seeing a file.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "console_script_launcher", Path(__file__).resolve().with_name("console_script_launcher.py")
)
if _spec is None or _spec.loader is None:  # pragma: no cover - unreadable sibling
    raise SystemExit(f"cannot load console_script_launcher.py next to {__file__}")
_launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_launcher)
diagnose = _launcher.diagnose


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    venv = Path(argv[0]) if argv else Path(sys.executable).parent.parent
    errors = 0
    seen = 0
    for name in ("lbm", "pytest"):
        for ext in (".exe", ""):
            exe = venv / "Scripts" / f"{name}{ext}"
            if not exe.exists():
                exe = venv / "bin" / f"{name}{ext}"
            if not exe.exists():
                continue
            seen += 1
            ok, msg = diagnose(exe, venv)
            print(f"{'PASS' if ok else 'FAIL'} {msg}")
            errors += 0 if ok else 1
    if seen == 0:
        print(f"NO TEETH: no console script under {venv} — nothing was checked")
        return 2
    return 1 if errors else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
