#!/bin/bash
D=/mnt/d/YZS/lbm_multiphysics/docs/audit/data
B=/home/yzs/dev/benchmarks/v2606
echo "=== case log mtime vs derived csv mtime ==="
for p in UP:up_736 T633:T633 T688:T688 T783:T783 T831:T831 T879:T879; do
  c=${p%%:*}; n=${p##*:}
  lm=$(stat -c %y $B/$c/log.run 2>/dev/null | cut -c1-19)
  sm=$(stat -c %y $D/${n}_series.csv 2>/dev/null | cut -c1-19)
  lg=$(stat -c %y $D/${n}_log.csv 2>/dev/null | cut -c1-19)
  rows=$(wc -l < $D/${n}_series.csv 2>/dev/null)
  last=$(tail -1 $D/${n}_series.csv 2>/dev/null | cut -d, -f1)
  echo "$c  log=$lm  series=$sm  logcsv=$lg  rows=$rows lastT=$last"
done
echo
echo "=== center_T csv ==="
for n in UP T633 T688 T783 T831 T879; do
  f=$D/center_T_$n.csv
  rows=$(wc -l < $f 2>/dev/null); last=$(tail -1 $f 2>/dev/null | cut -d, -f1)
  echo "$n rows=$rows lastT=$last"
done
