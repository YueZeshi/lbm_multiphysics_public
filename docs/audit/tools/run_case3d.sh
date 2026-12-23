#!/bin/bash
# 3D upstream-v2606 runner: $1 = case dir
source /home/yzs/OpenFOAM/OpenFOAM-v2606/etc/bashrc
cd "$1" || exit 1
echo "HOST_START $(date +%F_%T)"
exec mpirun -np 4 porousGasificationFoam -parallel
