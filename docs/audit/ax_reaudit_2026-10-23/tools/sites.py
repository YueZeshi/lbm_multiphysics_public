"""Print definition/consumer sites for selected identifiers in src/."""
import re
import sys
from pathlib import Path

pats = sys.argv[1:]

files = {}
for p in Path("src").rglob("*.py"):
    try:
        files[str(p).replace("\\", "/")] = p.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        pass

out = open("docs/audit/ax_reaudit_2026-10-23/tools/sites.txt", "a", encoding="utf-8")
for pat in pats:
    out.write(f"= {pat}\n")
    r = re.compile(r"(?<![\w])" + re.escape(pat) + r"(?![\w])")
    n = 0
    for path, lines in files.items():
        for i, line in enumerate(lines, 1):
            if r.search(line):
                out.write(f"  {path}:{i}: {line.strip()[:130]}\n")
                n += 1
    out.write(f"  ({n} hits)\n")
out.close()
print("done")
