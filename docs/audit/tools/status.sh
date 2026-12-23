#!/bin/bash
# status of the six macroTGA furnace runs (upstream v2606 build)
B=/home/yzs/dev/benchmarks/v2606
for d in UP T633 T688 T783 T831 T879; do
  D=$B/$d
  if [ ! -d "$D" ]; then echo "$d MISSING"; continue; fi
  last=$(tail -c 200000 "$D/log.run" 2>/dev/null | grep -a '^Time = ' | tail -1 | awk '{print $3}')
  end=$(tail -c 200000 "$D/log.run" 2>/dev/null | grep -ac '^End')
  nd=$(ls -d "$D"/[0-9]* 2>/dev/null | wc -l)
  echo "$d  t=$last  End=$end  dirs=$nd"
done
echo "--- procs ---"
pgrep -af porousGasificationFoam || echo NONE
echo "--- disk ---"
df -h /home | tail -1
