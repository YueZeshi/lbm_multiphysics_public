#!/bin/bash
set -e
REF=/mnt/d/YZS/lbm_multiphysics/data/reference/park_macro_tga
BAK=/home/yzs/dev/refdata_backup_2026-10-22
echo "=== 1) schema comparison (736K) ==="
echo "--- OLD mass_yields.csv ---"
head -3 $BAK/736K/ofax/mass_yields.csv
echo "--- NEW ---"
head -4 $REF/736K/ofax/mass_yields.csv
echo
echo "--- OLD temperature ---"
head -3 $BAK/736K/ofax/temperature_probes_1s.csv
echo "--- NEW ---"
head -4 $REF/736K/ofax/temperature_probes_1s.csv
echo
echo "=== 2) row counts + column counts ==="
for T in 633 688 736 783 831 879; do
  for f in mass_yields.csv temperature_probes_1s.csv; do
    o=$BAK/${T}K/ofax/$f; n=$REF/${T}K/ofax/$f
    orow=$(grep -vc '^#' $o); nrow=$(grep -vc '^#' $n)
    ocol=$(grep -v '^#' $o | head -1 | awk -F, '{print NF}')
    ncol=$(grep -v '^#' $n | head -1 | awk -F, '{print NF}')
    echo "  ${T}K $f : OLD rows=$orow cols=$ocol | NEW rows=$nrow cols=$ncol"
  done
done
