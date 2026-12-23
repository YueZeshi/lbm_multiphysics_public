#!/bin/bash
# qz350 峰值炉温灵敏度扫描（粗网格 0.5mm 筛查版）
# 三例 @ 20 K/min 升温，峰值 1000/1100/1200 K；各跑到床层完全热解。
# 注：1100K 例与速率扫描的 rate20 相同，分析时复用，不必重跑。
cd D:/YZS/lbm_multiphysics
export PYTHONPATH=.
CFG=configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml
PY=.venv/Scripts/python.exe

run_case () {
  local RUN="$1" END_T="$2" STEPS="$3" SNAP="$4"
  echo "===== $RUN  end=${END_T}K  steps=$STEPS  start=$(date +%H:%M:%S) ====="
  LBM_QZ_CFG=$CFG LBM_QZ_RUN=$RUN \
  LBM_QZ_RAMP="300,0.333333,$END_T,300,0.333333,$END_T" \
  LBM_QZ_SNAP=$SNAP \
  $PY -u scripts/experiments/run_qz350_full.py full $STEPS \
    > runs/${RUN}.log 2>&1
  echo "$RUN exit=$?  end=$(date +%H:%M:%S)"
}

# 峰值炉温灵敏度 @ 20 K/min
run_case qz350_sens_peak1000 1000 8000000 400000   # 8000s
run_case qz350_sens_peak1200 1200 5000000 250000   # 5000s
echo "ALL PEAK SWEEP DONE $(date +%H:%M:%S)"
