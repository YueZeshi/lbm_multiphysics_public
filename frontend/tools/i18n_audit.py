"""i18n 彻查脚本（一次性工具）：
1. 提取全部 t("...") 键，与 EN/FR 词典比对找缺失
2. 扫描未包裹 t() 的硬编码中文（粗筛）
"""
import re
import glob
from collections import OrderedDict

used = OrderedDict()
files = [f for f in glob.glob("**/*.tsx", recursive=True) + glob.glob("**/*.ts", recursive=True) if "i18n.ts" not in f]
for f in files:
    src = open(f, encoding="utf-8").read()
    for m in re.finditer(r'\bt\(\s*"([^"]+)"', src):
        used.setdefault(m.group(1), []).append(f)

def dict_keys(name):
    src = open("lib/i18n.ts", encoding="utf-8").read()
    m = re.search(r"const " + name + r"[^=]*= \{(.*?)\n\};", src, re.S)
    keys = set()
    for line in m.group(1).splitlines():
        l2 = line.strip()
        if l2.startswith('"') and '":' in l2:
            keys.add(l2.split('"')[1])
    return keys

en = dict_keys("EN")
fr = dict_keys("FR")
zh_used = set(used.keys())
missing_en = sorted(k for k in zh_used if k not in en)
missing_fr = sorted(k for k in zh_used if k not in fr)
print(f"t() keys: {len(zh_used)} | EN missing: {len(missing_en)} | FR missing: {len(missing_fr)}")
for k in missing_en:
    print("  EN-missing:", k, "| used at", used[k][0])
for k in missing_fr:
    print("  FR-missing:", k, "| used at", used[k][0])

print()
print("--- hardcoded Chinese suspects (no t() on line) ---")
cjk = re.compile(r"[\u4e00-\u9fff]")
count = 0
for f in files:
    for i, line in enumerate(open(f, encoding="utf-8"), 1):
        if "t(" in line or not cjk.search(line):
            continue
        s = line.strip()
        if s.startswith(("*", "//", "/*")):
            continue
        if re.search(r'title="[^"]*' + chr(0x4E00) + "-" + chr(0x9FFF), s) or re.search(r">[^<>]*" + chr(0x4E00), s):
            print(f"  {f}:{i}: {s[:110]}")
            count += 1
print(f"suspects: {count}")
