#!/usr/bin/env python3
"""Split legacy audit logs into the dated devlog tree (one file per day).

Role: one-shot migration + index regenerator for ``docs/devlog/``.
      Reads the pre- log (``docs/archive/AGENTS_HISTORY.md``) and the
      dated sections of the old 626 KB rule file (``git show c0be4389:CONTRIBUTING.md``),
      then writes ``docs/devlog/<YYYY-MM>/<YYYY-MM-DD>.md`` (one file per day,
      one entry per original section) and rebuilds ``docs/devlog/INDEX.md``.
Callers: run by hand after the rulebook rebuild;
         ``--index-only`` is the append workflow (new entry -> rebuild index).

Why: the rulebook must stay short (CONTRIBUTING.md R76) and a single 626 KB file is
unreviewable. Splitting per day keeps every file small and gives the index a
stable anchor per entry. The split is mechanical so history stays verbatim and
the provenance (old line range) stays traceable.

Usage::

    python scripts/maintenance/split_legacy_devlog.py             # migrate (refuses if devlog non-empty)
    python scripts/maintenance/split_legacy_devlog.py --force     # rewrite day files from sources
    python scripts/maintenance/split_legacy_devlog.py --index-only  # rebuild INDEX.md only

Exit codes: 0 ok, 1 source missing / nothing parsed (NO TEETH), 2 usage error.
"""

import argparse
import re
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEVLOG = ROOT / "docs" / "devlog"
HISTORY = ROOT / "docs" / "archive" / "AGENTS_HISTORY.md"
LEGACY_REF = "c0be4389:CONTRIBUTING.md"
DATE_RE = re.compile(r"(20\d\d)-(\d\d)(?:-(\d\d))?")
ENTRY_RE = re.compile(r'^<a id="([^"]+)"></a>\s*\n\s*\n## (.*)$', re.M)
DAY_FILE_RE = re.compile(r"^(20\d\d-\d\d(?:-\d\d)?)\.md$")
SKIP_TITLES = ("Development History",)


def git_show(ref):
    out = subprocess.run(
        ["git", "show", ref], cwd=str(ROOT), capture_output=True, encoding="utf-8"
    )
    if out.returncode != 0:
        raise SystemExit("cannot read %s: %s" % (ref, out.stderr.strip()))
    return out.stdout


def parse_sections(text):
    """Return [{title, start, end, body}] for every ``## `` section."""
    lines = text.split("\n")
    sections = []
    cur = None
    for lineno, line in enumerate(lines, 1):
        if line.startswith("## "):
            if cur is not None:
                cur["end"] = lineno - 1
                sections.append(cur)
            cur = {"title": line[3:].strip(), "start": lineno, "end": len(lines), "body": []}
        if cur is not None:
            cur["body"].append(line)
    if cur is not None:
        cur["end"] = len(lines)
        sections.append(cur)
    return sections


def clean_title(title):
    title = re.sub(r"^[（(]\s*20\d\d-\d\d[^）)]*[）)]\s*", "", title)
    title = re.sub(r"^20\d\d-\d\d(?:-\d\d)?[：:，,\s]+", "", title)
    return title.strip() or "（无标题）"


def first_date(title, body):
    for text in (title, body):
        match = DATE_RE.search(text)
        if match:
            return match.group(0)
    return None


def collect(source_name, text):
    entries = []
    skipped = []
    for section in parse_sections(text):
        body = "\n".join(section["body"]).strip("\n")
        if section["title"] in SKIP_TITLES:
            skipped.append((section["title"], "pointer banner"))
            continue
        date = first_date(section["title"], body)
        if date is None:
            skipped.append((section["title"], "undated (rule/API section)"))
            continue
        entries.append(
            {
                "date": date,
                "title": clean_title(section["title"]),
                "body": body,
                "source": source_name,
                "range": "L%d–L%d" % (section["start"], section["end"]),
            }
        )
    return entries, skipped


def dedupe(entries):
    seen = OrderedDict()
    duplicates = []
    for entry in entries:
        key = (entry["date"], re.sub(r"\s+", "", entry["title"]))
        if key in seen:
            duplicates.append(entry["title"])
            continue
        seen[key] = entry
    return list(seen.values()), duplicates


def day_header(date):
    month = date[:7]
    return (
        "# 开发日志 · %s\n\n"
        "> 只记录 %s 的条目，**只追加、不改写**（勘误写新条目，不回头改旧条目）。\n"
        "> 格式与约定见 [../README.md](../README.md)；全量目录见 [../INDEX.md](../INDEX.md)。\n"
        "> 条目原样迁自旧版 `CONTRIBUTING.md`（626 KB）与 `docs/archive/AGENTS_HISTORY.md`，\n"
        "> 迁移时只拆 `##` 标题，正文逐字保留。\n" % (month, date)
    )


def render_day(date, entries):
    parts = [day_header(date)]
    for index, entry in enumerate(entries, 1):
        anchor = "e-%s-%d" % (entry["date"], index)
        parts.append(
            '<a id="%s"></a>\n\n## %s — %s\n\n'
            "> 源：`%s` %s · 迁移于 2026-10-18\n\n%s\n"
            % (anchor, entry["date"], entry["title"], entry["source"], entry["range"], entry["body"])
        )
    return "\n".join(parts).rstrip("\n") + "\n"


def write_days(entries):
    by_date = OrderedDict()
    for entry in sorted(entries, key=lambda item: (item["date"], item["title"])):
        by_date.setdefault(entry["date"], []).append(entry)
    written = []
    for date, day_entries in by_date.items():
        directory = DEVLOG / date[:7]
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ("%s.md" % date)
        path.write_text(render_day(date, day_entries), encoding="utf-8", newline="\n")
        written.append((path.relative_to(ROOT).as_posix(), len(day_entries)))
    return written


def parse_devlog_files():
    """Return [{date, month, anchor, title}] parsed from the day files."""
    entries = []
    for path in sorted(DEVLOG.glob("20*/*.md")):
        if path.name == "INDEX.md":
            continue
        match = DAY_FILE_RE.match(path.name)
        if not match:
            continue
        date = match.group(1)
        month = date[:7]
        text = path.read_text(encoding="utf-8")
        for anchor, heading in ENTRY_RE.findall(text):
            if " — " in heading:
                heading_date, title = heading.split(" — ", 1)
            else:
                heading_date, title = heading, heading
            entries.append(
                {
                    "date": heading_date.strip() or date,
                    "title": title.strip(),
                    "month": month,
                    "anchor": anchor,
                    "file": path.relative_to(DEVLOG).as_posix(),
                }
            )
    return entries


def render_index(entries):
    by_month = OrderedDict()
    for entry in entries:
        by_month.setdefault(entry["month"], []).append(entry)
    total = len(entries)
    days = len({(e["month"], e["date"]) for e in entries})
    lines = [
        "# 开发日志索引",
        "",
        "> 本文件由 `python scripts/maintenance/split_legacy_devlog.py --index-only` 生成，**不要手改**。",
        "> 新增条目：追加到对应日期的 `docs/devlog/<YYYY-MM>/<YYYY-MM-DD>.md`，再跑上面那条命令刷新索引。",
        "> 约定见 [README.md](README.md)。规则在 `CONTRIBUTING.md`，设计/审计/实验报告在各自目录，不进这里。",
        "",
        "共 **%d** 条，**%d** 个日期文件。" % (total, days),
        "",
        "| 月份 | 条目数 | 日期文件数 |",
        "|---|---|---|",
    ]
    for month, month_entries in by_month.items():
        lines.append(
            "| [%s](%s/) | %d | %d |"
            % (month, month, len(month_entries), len({e["date"] for e in month_entries}))
        )
    lines.append("")
    for month, month_entries in by_month.items():
        lines.append("## %s（%d 条）" % (month, len(month_entries)))
        lines.append("")
        current_day = None
        for entry in month_entries:
            if entry["date"] != current_day:
                current_day = entry["date"]
                lines.append("### %s" % current_day)
                lines.append("")
            lines.append(
                "- [%s](%s#%s)" % (entry["title"], entry["file"], entry["anchor"])
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="rewrite day files from sources")
    parser.add_argument("--index-only", action="store_true", help="rebuild INDEX.md only")
    args = parser.parse_args(argv)

    if args.index_only:
        entries = parse_devlog_files()
        if not entries:
            print("NO TEETH: no devlog entries found under %s" % DEVLOG)
            return 1
        (DEVLOG / "INDEX.md").write_text(render_index(entries), encoding="utf-8", newline="\n")
        print(
            "OK: indexed %d entries over %d days"
            % (len(entries), len({(e["month"], e["date"]) for e in entries}))
        )
        return 0

    existing = sorted(DEVLOG.glob("20*/*.md"))
    if existing and not args.force:
        print("refusing to overwrite existing devlog day files (use --force): %s" % DEVLOG)
        return 2

    if not HISTORY.is_file():
        print("missing source: %s" % HISTORY)
        return 1
    history_entries, history_skipped = collect(
        "docs/archive/AGENTS_HISTORY.md", HISTORY.read_text(encoding="utf-8")
    )
    legacy_entries, legacy_skipped = collect("git show %s" % LEGACY_REF, git_show(LEGACY_REF))
    entries, duplicates = dedupe(history_entries + legacy_entries)
    if not entries:
        print("NO TEETH: parsed 0 dated entries from the two sources")
        return 1

    written = write_days(entries)
    (DEVLOG / "INDEX.md").write_text(render_index(parse_devlog_files()), encoding="utf-8", newline="\n")
    print(
        "entries: %d (history %d + legacy %d, duplicates dropped %d)"
        % (len(entries), len(history_entries), len(legacy_entries), len(duplicates))
    )
    print("day files: %d over %d months" % (len(written), len({d.split('/')[-2] for d, _ in written})))
    print("skipped undated/pointer sections: %d" % (len(history_skipped) + len(legacy_skipped)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
