"""List running solver legs (and their launcher/worker pairs) on a Windows host.

Role:
    One command that answers "how many legs are running right now, and who is their parent?", so the
    single-solver rule (R07/R92) can be checked instead of assumed. `python -m cli` legs appear as a
    venv launcher plus a uv-managed worker child with the same command line; killing the parent kills
    the leg (2026-11-16, e-05), so both rows are printed with the pair marked.

Callers:
    operator before starting a leg, and whenever a long chain looks stalled. Read-only.
"""

from __future__ import annotations

import json
import subprocess
import sys

PS = (
    "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
    "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
)


def _rows() -> list[dict]:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", PS],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    text = out.stdout.strip()
    if not text:
        return []
    data = json.loads(text)
    return data if isinstance(data, list) else [data]


def main() -> int:
    rows = _rows()
    legs = [r for r in rows if "-m cli" in (r.get("CommandLine") or "")]
    if not legs:
        print("no solver leg is running")
        return 0

    by_pid = {int(r["ProcessId"]): r for r in rows}
    launchers = {int(r["ParentProcessId"]) for r in legs}
    print(f"## {len(legs)} python process(es) with '-m cli'")
    print("| pid | parent | role | config |")
    print("|---|---|---|---|")
    for r in sorted(legs, key=lambda r: int(r["ProcessId"])):
        pid = int(r["ProcessId"])
        parent = int(r["ParentProcessId"])
        cmd = r.get("CommandLine") or ""
        cfg = cmd.split("-c ", 1)[1].split()[0] if "-c " in cmd else "?"
        role = "launcher" if pid in launchers else ("worker" if by_pid.get(parent) else "standalone")
        print(f"| {pid} | {parent} | {role} | {cfg} |")

    distinct = {r["CommandLine"].split("-c ", 1)[-1].split()[0] for r in legs if "-c " in (r.get("CommandLine") or "")}
    if len(distinct) > 1:
        print(f"\nWARNING: {len(distinct)} distinct configs share the GPU/CPU: {sorted(distinct)}")
        return 1
    print(f"\nOK: one leg only ({next(iter(distinct))}), launcher/worker pair included")
    return 0


if __name__ == "__main__":
    sys.exit(main())
