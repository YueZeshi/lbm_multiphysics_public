#!/bin/bash
# 自动二分 v2:crash=skip(不收窄),只有 ok/BAD 行为判定才收窄区间。
set -u
cd "$(dirname "$0")/../.."
lo=d70d4a2d
hi=$(git rev-parse HEAD)
declare -A skipped
round=0
while [ "$(git rev-list --count $lo..$hi)" -gt 1 ]; do
  round=$((round+1))
  if [ $round -gt 40 ]; then echo "GIVE UP: >40 rounds"; break; fi
  mapfile -t revs < <(git rev-list $lo..$hi)
  # 过滤已 skip 的
  cand=()
  for r in "${revs[@]}"; do [ -z "${skipped[$r]:-}" ] && cand+=("$r"); done
  if [ ${#cand[@]} -eq 0 ]; then echo "NO testable commits left in $lo..$hi"; break; fi
  mid=${cand[$(( ${#cand[@]} / 2 ))]}
  rm -rf _tmp/ab_step; mkdir -p _tmp/ab_step
  git archive $mid src configs | tar -x -C _tmp/ab_step 2>/dev/null || { echo "archive fail $mid"; skipped[$mid]=1; continue; }
  cp scripts/probe/ax_park_bisect_probe.py _tmp/ab_step/probe.py
  out=$(cd _tmp/ab_step && PYTHONPATH=src OMP_NUM_THREADS=4 TI_CPU_MULTI_THREAD=0 ../../.venv/Scripts/python.exe probe.py 2>&1 | grep -E "PROBE|Error|error" | tail -2)
  echo "ROUND $round [${#cand[@]} left] mid=$mid :: $(echo "$out" | tail -1)"
  if echo "$out" | grep -q '"verdict": "BAD"'; then
    hi=$mid
  elif echo "$out" | grep -q '"verdict": "ok"'; then
    lo=$mid
  else
    echo "  -> crash, skipping $mid"
    skipped[$mid]=1
  fi
done
echo "BISECT DONE: first-bad candidate range $lo..$hi"
git log --oneline $lo..$hi | head -8
