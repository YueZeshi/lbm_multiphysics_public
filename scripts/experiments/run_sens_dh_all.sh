#!/bin/bash
# qz350 全轴灵敏度 —— darcy-high 统一重跑（用户指令："整条灵敏度用 darcy-high 重跑"）
#
# 复用 qz350_sens_rate20_dh（darcy-high，已完赛），本脚本跑其余 13 例，顺序独占 16 核。
# 旧 default-darcy 算例已归档到 runs/_legacy_default_darcy/，本脚本用同名 RUN 覆盖出新 darcy-high 数据集。
#
# 覆盖轴：
#   速率(rate10/20/40)   —— env ramp 覆盖，基准粗网格（darcy-high）
#   平台温度(peak1000/1200)
#   孔隙率(poro030/050)
#   阻力(darcy1e7)
#   动力学(kin05/20)
#   几何(bedR012/018, tubeR020/028)
#
# 时长估算（~300 step/s）：
#   rate10  8000000  ≈ 7.4 h
#   rate40  3000000  ≈ 2.8 h
#   10×5000000       ≈ 46  h  （含 peak/poro/darcy/kin/geom）
#   合计 ≈ 56 h
cd D:/YZS/lbm_multiphysics
export PYTHONPATH=.
CFG=configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml
PY=.venv/Scripts/python.exe

run_case () {
  local RUN="$1" CFGI="$2" RAMP="$3" STEPS="$4" SNAP="$5"
  echo "===== $RUN  cfg=$CFGI ramp=[$RAMP] steps=$STEPS  start=$(date +%H:%M:%S) ====="
  LBM_QZ_CFG=$CFGI LBM_QZ_RUN=$RUN LBM_QZ_RAMP="$RAMP" LBM_QZ_SNAP=$SNAP \
  $PY -u scripts/experiments/run_qz350_full.py full $STEPS > runs/${RUN}.log 2>&1
  local rc=$?
  echo "$RUN exit=$rc  end=$(date +%H:%M:%S)"
  return $rc
}

# ---- 前置冒烟：从未实跑过的新配置 darcy1e7/kin05/kin20，各 30k 步，失败即中止 ----
echo "=== pre-smoke: darcy1e7 / kin05 / kin20 (30000 steps each) ==="
for c in darcy1e7 kin05 kin20; do
  C=configs/ax_qz350_sens_${c}.yaml
  echo "----- SMOKE $c start=$(date +%H:%M:%S) -----"
  LBM_QZ_CFG=$C LBM_QZ_RUN=qz350_sens_${c}_smoke LBM_QZ_RAMP="" LBM_QZ_SNAP=30000 \
  $PY -u scripts/experiments/run_qz350_full.py full 30000 > runs/qz350_sens_${c}_smoke.log 2>&1
  if grep -q "step 30000/30000" runs/qz350_sens_${c}_smoke.log; then
    echo "SMOKE $c ok @ $(date +%H:%M:%S)"
  else
    echo "SMOKE $c FAILED — see runs/qz350_sens_${c}_smoke.log; ABORTING whole suite"
    exit 1
  fi
done

# ===== 速率轴（env ramp 覆盖，粗基准 darcy-high）=====
run_case qz350_sens_rate10  $CFG  "300,0.166667,1100,300,0.166667,1100"  8000000 400000
run_case qz350_sens_rate40  $CFG  "300,0.666667,1100,300,0.666667,1100"  3000000 150000
# ===== 平台温度轴（env ramp 覆盖终温）=====
run_case qz350_sens_peak1000  $CFG  "300,0.333333,1000,300,0.333333,1000"  5000000 250000
run_case qz350_sens_peak1200  $CFG  "300,0.333333,1200,300,0.333333,1200"  5000000 250000
# ===== 孔隙率轴 =====
run_case qz350_sens_poro030  configs/ax_qz350_sens_poro030.yaml  "" 5000000 250000
run_case qz350_sens_poro050  configs/ax_qz350_sens_poro050.yaml  "" 5000000 250000
# ===== 阻力系数轴 =====
run_case qz350_sens_darcy1e7  configs/ax_qz350_sens_darcy1e7.yaml "" 5000000 250000
# ===== 动力学轴（整体 A 缩放）=====
run_case qz350_sens_kin05  configs/ax_qz350_sens_kin05.yaml   "" 5000000 250000
run_case qz350_sens_kin20  configs/ax_qz350_sens_kin20.yaml   "" 5000000 250000
# ===== 几何轴（床半径 + 管半径）=====
run_case qz350_sens_bedR012  configs/ax_qz350_sens_bedR012.yaml  "" 5000000 250000
run_case qz350_sens_bedR018  configs/ax_qz350_sens_bedR018.yaml  "" 5000000 250000
run_case qz350_sens_tubeR020 configs/ax_qz350_sens_tubeR020.yaml "" 5000000 250000
run_case qz350_sens_tubeR028 configs/ax_qz350_sens_tubeR028.yaml "" 5000000 250000

echo "ALL DARCI-HIGH SENSITIVITY DONE $(date +%H:%M:%S)"
