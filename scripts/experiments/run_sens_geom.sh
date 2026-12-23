#!/bin/bash
# qz350 几何灵敏度扫描（粗网格 0.5mm）—— 第二阶段，必须在多轴套件
# （run_sens_full.sh，任务 IqR9Xo）完成后跑，避免抢 16 核。
#
# 覆盖轴（用户指定"床半径 R + 管半径都扫"）：
#   bedR012 / bedR018 : 料柱(床+棉)半径缩小，管径 Lr 固定 24mm → 出现气环，
#                       测"缩小床半径"这唯一便宜杠杆（滞后∝R²、时间∝R²）。
#                       基准对照 = rate20（床填满 24.5mm 管）。
#   tubeR020 / tubeR028: 床+棉填满更小/更大管，测"炉膛尺度"对壁→床距离/流场的影响
#                       （与 bedR 耦合：床即填满管；nr<60 保 viz DX 判档）。
#
# 各 5000s（5e6 步），顺序独占 16 核。
cd D:/YZS/lbm_multiphysics
export PYTHONPATH=.
CFG=configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml
PY=.venv/Scripts/python.exe

run_case () {
  local RUN="$1" CFGI="$2" RAMP="$3" STEPS="$4" SNAP="$5"
  echo "===== $RUN  ramp=[$RAMP] steps=$STEPS  start=$(date +%H:%M:%S) ====="
  LBM_QZ_CFG=$CFGI LBM_QZ_RUN=$RUN LBM_QZ_RAMP="$RAMP" LBM_QZ_SNAP=$SNAP \
  $PY -u scripts/experiments/run_qz350_full.py full $STEPS > runs/${RUN}.log 2>&1
  echo "$RUN exit=$?  end=$(date +%H:%M:%S)"
}

# ---- 前置冒烟：先拿 bedR018 跑 50k 步，确认几何 surgery 能被 loader 正常加载/出图，
#      不崩、无 NaN，再放 4 例长程（避免几何改坏后白跑数小时）。----
echo "===== SMOKE bedR018 50000 steps (geometry load test) ====="
LBM_QZ_CFG=configs/ax_qz350_sens_bedR018.yaml LBM_QZ_RUN=qz350_sens_bedR018_smoke \
LBM_QZ_RAMP="" LBM_QZ_SNAP=50000 \
$PY -u scripts/experiments/run_qz350_full.py full 50000 > runs/qz350_sens_bedR018_smoke.log 2>&1
if grep -q "step 50000/50000" runs/qz350_sens_bedR018_smoke.log; then
  echo "SMOKE ok @ $(date +%H:%M:%S); starting geometry sweep"
else
  echo "SMOKE FAILED — see runs/qz350_sens_bedR018_smoke.log; aborting geometry sweep"
  exit 1
fi

# ---- 床半径轴（管固定 24mm）----
run_case qz350_sens_bedR012  configs/ax_qz350_sens_bedR012.yaml  "" 5000000 250000
run_case qz350_sens_bedR018  configs/ax_qz350_sens_bedR018.yaml  "" 5000000 250000
# ---- 管半径轴（床填满管）----
run_case qz350_sens_tubeR020 configs/ax_qz350_sens_tubeR020.yaml "" 5000000 250000
run_case qz350_sens_tubeR028 configs/ax_qz350_sens_tubeR028.yaml "" 5000000 250000

echo "ALL GEOMETRY SENSITIVITY DONE $(date +%H:%M:%S)"
