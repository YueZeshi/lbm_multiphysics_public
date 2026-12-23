#!/bin/bash
# qz350 升温速率灵敏度扫描（粗网格 0.5mm 筛查版）
# 三例 @ 峰值 1100K，各跑到床层完全热解；顺序跑以独占 16 核、最大化单步速率。
# ramp 用 LBM_QZ_RAMP="wall_s,wall_r,wall_e, in_s,in_r,in_e"（K/s），壁/入口/辐射同步。
cd D:/YZS/lbm_multiphysics
export PYTHONPATH=.
CFG=configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml
PY=.venv/Scripts/python.exe

run_case () {
  local RUN="$1" RATE_KS="$2" STEPS="$3" SNAP="$4"
  echo "===== $RUN  rate=${RATE_KS} K/s  steps=$STEPS  start=$(date +%H:%M:%S) ====="
  LBM_QZ_CFG=$CFG LBM_QZ_RUN=$RUN \
  LBM_QZ_RAMP="300,$RATE_KS,1100,300,$RATE_KS,1100" \
  LBM_QZ_SNAP=$SNAP \
  $PY -u scripts/experiments/run_qz350_full.py full $STEPS \
    > runs/${RUN}.log 2>&1
  echo "$RUN exit=$?  end=$(date +%H:%M:%S)"
}

# 升温速率灵敏度 @ 峰值 1100K
run_case qz350_sens_rate10 0.166667 8000000 400000   # 10 K/min, 8000s
run_case qz350_sens_rate20 0.333333 5000000 250000   # 20 K/min, 5000s
run_case qz350_sens_rate40 0.666667 3000000 150000   # 40 K/min, 3000s
echo "ALL RATE SWEEP DONE $(date +%H:%M:%S)"
