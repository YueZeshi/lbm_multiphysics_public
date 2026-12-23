#!/bin/bash
# Timestamp audit: every number in the report must come from 2026-10-20/21/22 runs
echo "NOW: $(date '+%F %T %Z')"
echo
echo "=== A. upstream v2606 six runs: log + newest/oldest time dir ==="
B=/home/yzs/dev/benchmarks/v2606
for d in UP T633 T688 T783 T831 T879; do
  D=$B/$d
  echo "--- $d"
  echo "    case dir      : $(stat -c %y $D | cut -c1-19)"
  echo "    log.run mtime : $(stat -c %y $D/log.run | cut -c1-19)   size=$(stat -c %s $D/log.run)"
  echo "    0/  mtime     : $(stat -c %y $D/0.p 2>/dev/null || stat -c %y $D/0 | cut -c1-19)"
  first=$(ls -d $D/[0-9]* | sort -g | head -1)
  last=$(ls -d $D/[0-9]* | sort -g | tail -1)
  echo "    first time dir: $first  mtime=$(stat -c %y $first | cut -c1-19)"
  echo "    last  time dir: $last  mtime=$(stat -c %y $last | cut -c1-19)"
done
echo
echo "=== B. derived CSVs in docs/audit/data ==="
D=/mnt/d/YZS/lbm_multiphysics/docs/audit/data
for f in up_736_series.csv up_736_log.csv T633_series.csv T688_series.csv T783_series.csv T831_series.csv T879_series.csv; do
  [ -f $D/$f ] && echo "  $(stat -c %y $D/$f | cut -c1-19)  $f"
done
for f in center_T_UP.csv center_T_T633.csv center_T_T688.csv center_T_T783.csv center_T_T831.csv center_T_T879.csv; do
  [ -f $D/$f ] && echo "  $(stat -c %y $D/$f | cut -c1-19)  $f"
done
echo
echo "=== C. figures ==="
for f in /mnt/d/YZS/lbm_multiphysics/docs/audit/figures/fig_*.png; do
  echo "  $(stat -c %y $f | cut -c1-19)  $(basename $f)"
done
echo
echo "=== D. the OLD (suspect) OF8 port benchmark, for contrast ==="
O=/home/yzs/dev/benchmarks/of8/macroTGA_736K-ax
[ -d $O ] && echo "  case dir      : $(stat -c %y $O | cut -c1-19)" &&   echo "  log.porousGasificationFoam: $(stat -c %y $O/log.porousGasificationFoam | cut -c1-19)" &&   echo "  first/last time dir: $(ls -d $O/[0-9]* | sort -g | head -1) $(stat -c %y $(ls -d $O/[0-9]* | sort -g | head -1) | cut -c1-19)" &&   echo "                        $(ls -d $O/[0-9]* | sort -g | tail -1) $(stat -c %y $(ls -d $O/[0-9]* | sort -g | tail -1) | cut -c1-19)"
echo
echo "=== E. solver binary + libs actually linked ==="
L=/home/yzs/OpenFOAM/yzs-v2606/platforms/linux64GccDPInt32Opt
echo "  $(stat -c %y $L/bin/porousGasificationFoam | cut -c1-19)  bin/porousGasificationFoam"
for f in $L/lib/*.so; do echo "  $(stat -c %y $f | cut -c1-19)  lib/$(basename $f)"; done
echo
echo "=== F. log header of one new run (build + date) ==="
head -20 $B/T879/log.run | grep -E "Build|Date|Time|Case|Exec"
