#!/bin/bash
set -e
cd /mnt/d/YZS/lbm_multiphysics
echo "=== final LF check on every file I will commit ==="
FILES="docs/INDEX.md
docs/audit/porousGasificationFoam_original_defects_2026-10-21.md
docs/audit/porousGasificationFoam_upstream_v2606_validation_2026-10-21.md
docs/audit/porousGasificationFoam_v2606_six_temperature_2026-10-21.md
docs/audit/porousGasificationFoam_srho_cache_2026-10-21.md
data/reference/park_macro_tga/README.md
data/reference/park_macro_tga/anchors.csv
data/reference/park_macro_tga/summary_yields.csv
data/reference/park_macro_tga/manifest.json
tests/docs/experiments/of_macro_tga_benchmark_2026-10.md
tests/docs/experiments/ax_macro_tga_of_benchmark_2026-09-23.md"
bad=0
for f in $FILES; do
  if [ -f "$f" ]; then
    n=$(grep -c $'\r' "$f" || true)
    [ "$n" -gt 0 ] && { echo "  CRLF $f ($n)"; bad=1; }
  fi
done
for T in 633 688 736 783 831 879; do
  for f in data/reference/park_macro_tga/${T}K/ofax/*; do
    n=$(grep -c $'\r' "$f" || true)
    [ "$n" -gt 0 ] && { echo "  CRLF $f ($n)"; bad=1; }
  done
done
[ $bad -eq 0 ] && echo "  all LF clean"
echo
echo "=== utf8 validity ==="
for f in $FILES; do [ -f "$f" ] && { iconv -f utf-8 -t utf-8 "$f" >/dev/null 2>&1 || echo "  BAD UTF8 $f"; }; done
echo "  checked"
