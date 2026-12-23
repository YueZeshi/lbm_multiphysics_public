#!/bin/bash
# after batch1 (UP3D T688_3D T783_3D) finish, launch batch2 (T831_3D T879_3D)
B=/home/yzs/dev/benchmarks/v2606
R=/mnt/d/YZS/lbm_multiphysics/docs/audit/tools/run_case3d.sh
alive() { for p in $(pgrep -f porousGasificationFoam); do [ "$(readlink /proc/$p/cwd 2>/dev/null)" = "$1" ] && return 0; done; return 1; }
while :; do
  n=0
  for c in UP3D T688_3D T783_3D; do
    D=$B/$c
    if tail -c 200000 "$D/log.run" 2>/dev/null | grep -aq '^End'; then n=$((n+1)); continue; fi
    alive "$D" || n=$((n+1))
  done
  [ $n -ge 3 ] && break
  sleep 120
done
echo "BATCH1 DONE $(date +%F_%T)"
for c in T879_3D; do
  D=$B/$c
  for i in 0 1 2 3; do
    last=$(ls -d $D/processor$i/[0-9]* 2>/dev/null | awk -F/ '{print $NF}' | sort -g | tail -1)
    if [ "$last" != "0" ]; then
      nf=$(ls $D/processor$i/$last 2>/dev/null | wc -l)
      [ "$nf" -lt 60 ] && rm -rf $D/processor$i/$last && echo "  cleaned $c proc$i/$last ($nf files)"
    fi
  done
  setsid nohup bash $R "$D" >> "$D/log.run" 2>&1 < /dev/null &
  echo "  launched $c pid=$!"
done
while :; do
  n=0
  for c in T831_3D T879_3D; do
    D=$B/$c
    if tail -c 200000 "$D/log.run" 2>/dev/null | grep -aq '^End'; then n=$((n+1)); continue; fi
    alive "$D" || n=$((n+1))
  done
  [ $n -ge 2 ] && break
  sleep 120
done
echo "ALL 3D DONE $(date +%F_%T)"
for c in UP3D T633_3D T688_3D T783_3D T831_3D T879_3D; do
  D=$B/$c
  t=$(grep -a '^Time = ' $D/log.run | tail -1 | awk '{print $3}')
  tail -c 200000 $D/log.run | grep -aq '^End' && s=OK || s=NO-END
  echo "$c $s t=$t"
done