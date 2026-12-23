"""Cross-reference config key literals against the rest of src/.

For each key (from a TSV list or explicit args), print every non-config-layer
occurrence of the quoted/word token in src/**, so "parsed but never consumed"
can be separated from "consumed".

Usage: python consumer_scan.py keys.txt [--max N]
keys.txt: one key per line (leaf or dotted path).
"""
import re
import sys
from pathlib import Path

SKIP_DIRS = {
    "src/LBM/config",
    ".venv",
    "__pycache__",
}


def all_py():
    root = Path("src")
    for p in root.rglob("*.py"):
        s = str(p).replace("\\", "/")
        if any(s.startswith(d) or f"/{d}/" in s for d in SKIP_DIRS):
            continue
        yield s, p


def main():
    keys_file = sys.argv[1]
    maxn = 12
    if "--max" in sys.argv:
        maxn = int(sys.argv[sys.argv.index("--max") + 1])
    out_path = None
    if "--out" in sys.argv:
        out_path = sys.argv[sys.argv.index("--out") + 1]
    out = open(out_path, "w", encoding="utf-8") if out_path else sys.stdout
    keys = [
        ln.strip() for ln in open(keys_file, encoding="utf-8-sig").read().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    files = list(all_py())
    contents = {}
    for s, p in files:
        try:
            contents[s] = p.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            pass
    for key in keys:
        pat = re.compile(r"(?<![\w.])" + re.escape(key) + r"(?![\w])")
        hits = []
        for s, lines in contents.items():
            for i, line in enumerate(lines, 1):
                if pat.search(line):
                    hits.append((s, i, line.strip()[:110]))
        print(f"=== {key}\t{len(hits)} hits", file=out)
        for s, i, ln in hits[:maxn]:
            print(f"  {s}:{i}: {ln}", file=out)


if __name__ == "__main__":
    main()
