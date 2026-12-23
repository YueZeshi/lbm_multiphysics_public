import re, pathlib
root = pathlib.Path(r"D:\yzs\lbm_multiphysics")
tsv = root/"docs/audit/ax_reaudit_2026-10-23/tools/loader_keys.tsv"
rows = [ln.split("\t") for ln in tsv.read_text(encoding="utf-8-sig").splitlines() if len(ln.split("\t"))>=4]
src = [p for p in (root/"src").rglob("*.py") if p.parts[1] != "config"]
txt = {p: p.read_text(encoding="utf-8", errors="replace") for p in src}
loader = (root/"src/LBM/config/_config_loader.py").read_text(encoding="utf-8-sig").splitlines()
skip = {"value","type","name","data","enabled","interval","path","clear","model","min","max","LOD","units","mode","state","field","location","face","file","kind"}
out=[]; seen=set()
for r in rows:
    if r[2] not in (".get",) : continue
    line, func, key = int(r[0]), r[1], r[3]
    if key in skip or (func,key) in seen: continue
    seen.add((func,key))
    hits=[]
    for p,t in txt.items():
        if re.search(r'["\']'+re.escape(key)+r'["\']', t):
            for i,l in enumerate(t.splitlines(),1):
                if re.search(r'["\']'+re.escape(key)+r'["\']', l):
                    hits.append(f"{p.relative_to(root).as_posix()}:{i}")
    ep=[]
    for j in range(max(0,line-1), min(len(loader), line+40)):
        m=re.search(r"\b(set_[A-Za-z0-9_]+)\s*\(", loader[j])
        if m and m.group(1) not in ep: ep.append("setter:"+m.group(1))
        m2=re.search(r"lb\.([A-Za-z_][A-Za-z0-9_]*)\s*=", loader[j])
        if m2 and "attr:"+m2.group(1) not in ep: ep.append("attr:"+m2.group(1))
    out.append(f"| `{key}` | {func}:{line} | {' ; '.join(ep[:3]) or '-'} | {' ; '.join(hits[:3]) or '-'} |")
(root/"docs/audit/ax_reaudit_2026-10-23/tools/key_table.md").write_text("\n".join(sorted(out)), encoding="utf-8")
print(len(out)); print("no endpoint & no external:", sum(1 for x in out if x.endswith("| - |")))

