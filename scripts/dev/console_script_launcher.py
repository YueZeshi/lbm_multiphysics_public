"""Role: detect a console script that launches another checkout's interpreter.

Callers: scripts/dev/check_console_script.py::main (CLI), tests/misc/test_console_script_launcher.py

Why: a ``.venv/Scripts/lbm.exe`` produced by ``uv`` is a trampoline that carries
its target interpreter in an embedded ``#!`` line.  If the venv was created by
copying another checkout's venv (or by installing from it), the launcher keeps
running the OTHER checkout's ``python.exe``, so ``lbm -c cfg -k`` validates that
repository's code while this repository's tests import ``src/``.  That happened
here on 2026-11-16: the launcher pointed at ``D:\\yzs\\lbm\\.venv\\Scripts\\python.exe``
and reported a config error that no longer exists in this tree.
"""

from __future__ import annotations

from pathlib import Path

MARKERS = ("#!", "python.exe", "python3")


def shebang_of(raw: bytes) -> str | None:
    """Return the interpreter path embedded in a console-script launcher.

    ``uv``/distlib trampolines store ``__main__.py#!<python path>`` inside the
    executable image, so the ``#!`` is usually NOT at the start of a NUL-separated
    token; scan for the marker anywhere and take the first hit naming python.
    """

    text = raw.decode("ascii", "ignore")
    start = 0
    while True:
        idx = text.find("#!", start)
        if idx < 0:
            return None
        start = idx + 2
        chunk = text[start:]
        for stop in ("\x00", "\r", "\n"):
            cut = chunk.find(stop)
            if cut >= 0:
                chunk = chunk[:cut]
        payload = chunk.strip().strip('"')
        if "python" in payload.lower():
            return payload


def venv_root_of(interpreter: str) -> Path:
    """``<venv>/Scripts/python.exe`` → ``<venv>`` (posix: ``<venv>/bin/python``)."""

    path = Path(interpreter)
    if path.parent.name.lower() in {"scripts", "bin"}:
        return path.parent.parent
    return path.parent


def diagnose(exe: Path, venv_root: Path) -> tuple[bool, str]:
    """True when the launcher targets ``venv_root``'s own interpreter."""

    if not exe.exists():
        return False, f"no teeth: {exe} does not exist"
    raw = exe.read_bytes()
    shebang = shebang_of(raw)
    if shebang is None:
        return False, f"{exe.name}: no embedded interpreter found (not a uv/distlib trampoline?)"
    target = venv_root_of(shebang)
    try:
        want = venv_root.resolve()
        got = target.resolve()
    except OSError:  # pragma: no cover - unreadable path
        want, got = venv_root, target
    if want == got:
        return True, f"{exe.name} -> {shebang} (this checkout)"
    return False, f"{exe.name} -> {shebang} (FOREIGN checkout: {target}, expected {want})"
