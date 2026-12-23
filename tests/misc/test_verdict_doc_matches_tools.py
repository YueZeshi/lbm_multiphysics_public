"""Role: keep the prose verdict tables identical to what the tools print.

Callers: pytest fast lane. Motivation: twice today a table was retyped from memory into a
document (the 30 s percentages and the centre column) and was wrong; each time the error was
caught only because someone re-ran the tool. This gate does that comparison automatically for
the two tables that decide the verdict:

* `docs/audit/lbm3d_vs_lbm_ax_verdict_zh_2026-11-16.md` §2  (six150_table.py --time 150)
* the same document's §3.1                                   (parity_verdict_table.py)

A number that the published tool does not reproduce is a red gate, not a typo to fix silently.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/audit/lbm3d_vs_lbm_ax_verdict_zh_2026-11-16.md"
SIX = ROOT / "scripts/experiments/six150_table.py"
VERDICT = ROOT / "scripts/experiments/parity_verdict_table.py"


def _run(tool: Path, *args: str) -> str:
    res = subprocess.run(
        [sys.executable, str(tool), *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if res.returncode not in (0, 1):  # 1 = an out-of-band row, which is data, not an error
        pytest.skip(f"{tool.name} could not run here: {res.stderr.strip()[:200]}")
    return res.stdout


def _doc() -> str:
    if not DOC.exists():
        pytest.skip("verdict document is absent in this checkout")
    return DOC.read_text(encoding="utf-8")


def _table_lines(text: str, starts_with: str = "|") -> list[list[str]]:
    rows = []
    for ln in text.split("\n"):
        if ln.startswith(starts_with):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return rows


def _temperature_rows(text: str) -> dict[str, list[str]]:
    return {r[0]: r for r in _table_lines(text) if r and re.fullmatch(r"\d{3}", r[0])}


def compare_six(doc_text: str, tool_text: str) -> list[str]:
    """Return the list of mismatches between the document's §2 table and the tool."""
    if "## 2 六温度 150 s 同口径表" not in doc_text:
        return ["document has no §2 table"]
    section = doc_text.split("## 2 六温度 150 s 同口径表")[1].split("（生成命令")[0]
    doc_rows = _temperature_rows(section)
    tool_rows = _temperature_rows(tool_text)
    if not doc_rows:
        return ["document §2 has no temperature rows"]
    if not tool_rows:
        return ["tool printed no temperature rows"]
    problems: list[str] = []
    for tag, row in doc_rows.items():
        if tag not in tool_rows:
            problems.append(f"{tag} K missing from the tool output")
            continue
        try:
            doc_ax, doc_3d = (float(x) for x in row[1].split("/"))
            tool_ax, tool_3d = float(tool_rows[tag][1]), float(tool_rows[tag][2])
        except (ValueError, IndexError):
            problems.append(f"{tag} K row is not parseable (doc {row[1]!r})")
            continue
        if abs(doc_ax - tool_ax) >= 0.01:
            problems.append(f"{tag} K surface ax: doc {doc_ax} vs tool {tool_ax}")
        if abs(doc_3d - tool_3d) >= 0.01:
            problems.append(f"{tag} K surface 3D: doc {doc_3d} vs tool {tool_3d}")
    return problems


def compare_verdict(doc_text: str, tool_text: str) -> list[str]:
    """Return the list of mismatches between the document's §3.1 table and the tool."""
    if "### 3.1" not in doc_text:
        return ["document has no §3.1 table"]
    section = doc_text.split("### 3.1")[1].split("复现：")[0]
    doc_rows = _temperature_rows(section)
    tool_rows = _temperature_rows(tool_text)
    if not doc_rows:
        return ["document §3.1 has no temperature rows"]
    if not tool_rows:
        return ["tool printed no temperature rows"]
    problems: list[str] = []
    for tag, row in doc_rows.items():
        if tag not in tool_rows:
            problems.append(f"{tag} K missing from the tool output")
            continue
        for idx, label in ((1, "dT_surf"), (2, "dT_core"), (5, "dX_cf")):
            doc_v, tool_v = row[idx], tool_rows[tag][idx]
            if doc_v == "--" and tool_v == "--":
                continue
            try:
                if abs(float(doc_v) - float(tool_v)) >= 0.01:
                    problems.append(f"{tag} K {label}: doc {doc_v} vs tool {tool_v}")
            except ValueError:
                problems.append(f"{tag} K {label}: not parseable (doc {doc_v!r}, tool {tool_v!r})")
    return problems


def test_six150_table_matches_the_document() -> None:
    problems = compare_six(_doc(), _run(SIX, "--time", "150"))
    assert not problems, "\n".join(problems)


def test_verdict_table_matches_the_document() -> None:
    if "### 3.1" not in _doc():
        pytest.skip("§3.1 is absent (older revision of the document)")
    problems = compare_verdict(_doc(), _run(VERDICT))
    assert not problems, "\n".join(problems)


def test_the_comparison_has_teeth() -> None:
    """A doctored number must be reported — otherwise the two legs above prove nothing."""
    doc = _doc()
    doctored = doc.replace("| 633 | 474.33 / 487.22 |", "| 633 | 474.33 / 999.99 |")
    assert doctored != doc, "the §2 row used as the mutation anchor was not found"
    problems = compare_six(doctored, _run(SIX, "--time", "150"))
    assert any("999.99" in p for p in problems), problems
