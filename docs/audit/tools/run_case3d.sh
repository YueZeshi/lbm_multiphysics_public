#!/bin/bash
# 3D upstream-OF8 runner: $1 = case dir
source /home/yzs/OpenFOAM/OpenFOAM-8/etc/bashrc
cd "$1" || exit 1
echo "HOST_START $(date +%F_%T)"
exec mpirun -np 4 porousGasificationFoam -parallel
