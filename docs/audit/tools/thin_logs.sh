#!/bin/bash
# Thin the per-step log CSVs to every 50th row (they are only used for plotting curves);
# keep the full-resolution series CSVs (only 41 KB each) and center_T CSVs.
D=/mnt/d/YZS/lbm_multiphysics/docs/audit/data
cd "$D"
for f in *_log.csv; do
  head -1 "$f" > "$f.tmp"
  tail -n +2 "$f" | awk 'NR%50==1' >> "$f.tmp"
  mv "$f.tmp" "$f"
done
echo "=== after thinning ==="
ls -laS *.csv | head -20
echo
echo "total: $(du -sh . | cut -f1)"
