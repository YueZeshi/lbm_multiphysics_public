#!/bin/bash
# qz350 多轴灵敏度扫描（粗网格 0.5mm 筛查版）—— 顺序跑以独占 16 核。
# 先等 rate40（正在跑的速率扫描最后一例）结束，再启动本套件，避免抢核。
# 覆盖轴：平台温度(1000/1200K@20K/min) | 孔隙率(0.3/0.5) | 阻力(darcy 1e7) | 动力学(A×0.5/×2)
# 注：厚度(几何 surgery) 与阻力 1e6 作为次级轴，可后续追加。
cd D:/YZS/lbm_multiphysics
export PYTHONPATH=.
CFG=configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml
PY=.venv/Scripts/python.exe

# ---- 生成变体配置（瞬时，无计算）----
$PY scripts/experiments/make_sens_config.py configs/ax_qz350_sens_poro030.yaml --porosity 0.3
$PY scripts/experiments/make_sens_config.py configs/ax_qz350_sens_poro050.yaml --porosity 0.5
$PY scripts/experiments/make_sens_config.py configs/ax_qz350_sens_darcy1e7.yaml --darcy 1e7
$PY scripts/experiments/make_sens_config.py configs/ax_qz350_sens_kin05.yaml --kin 0.5
$PY scripts/experiments/make_sens_config.py configs/ax_qz350_sens_kin20.yaml --kin 2.0

run_case () {
  local RUN="$1" CFGI="$2" RAMP="$3" STEPS="$4" SNAP="$5"
  echo "===== $RUN  ramp=[$RAMP] steps=$STEPS  start=$(date +%H:%M:%S) ====="
  LBM_QZ_CFG=$CFGI LBM_QZ_RUN=$RUN LBM_QZ_RAMP="$RAMP" LBM_QZ_SNAP=$SNAP \
  $PY -u scripts/experiments/run_qz350_full.py full $STEPS > runs/${RUN}.log 2>&1
  echo "$RUN exit=$?  end=$(date +%H:%M:%S)"
}

# ---- 等 rate40 结束（最多等 8h）----
# 完成标记：rate40 日志出现 "step 3000000/3000000"（runner 不打印 "exit=0"，
# 旧等待串永远匹配不到，会导致无限轮询直到 8h 超时，已修正）。
echo "waiting for rate40 to finish ..."
n=0
while ! grep -q "step 3000000/3000000" runs/qz350_sens_rate40.log 2>/dev/null; do
  sleep 60; n=$((n+1)); [ $n -ge 480 ] && { echo "TIMEOUT waiting rate40"; exit 1; }
done
echo "rate40 done @ $(date +%H:%M:%S); starting multi-axis suite"

# ---- 平台温度（env 覆盖，复用粗基准配置）----
run_case qz350_sens_peak1000  $CFG  "300,0.333333,1000,300,0.333333,1000"  5000000 250000
run_case qz350_sens_peak1200  $CFG  "300,0.333333,1200,300,0.333333,1200"  5000000 250000
# ---- 孔隙率 ----
run_case qz350_sens_poro030   configs/ax_qz350_sens_poro030.yaml  "" 5000000 250000
run_case qz350_sens_poro050   configs/ax_qz350_sens_poro050.yaml  "" 5000000 250000
# ---- 阻力系数 ----
run_case qz350_sens_darcy1e7  configs/ax_qz350_sens_darcy1e7.yaml "" 5000000 250000
# ---- 动力学参数（整体 A 缩放）----
run_case qz350_sens_kin05     configs/ax_qz350_sens_kin05.yaml   "" 5000000 250000
run_case qz350_sens_kin20     configs/ax_qz350_sens_kin20.yaml   "" 5000000 250000

echo "ALL MULTI-AXIS SENSITIVITY DONE $(date +%H:%M:%S)"
