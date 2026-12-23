#!/bin/bash
# qz350 「直筒 vs 收口锥」严格几何 A/B —— 2026-11-08
#
# 用户附件 ax_qz_350mm_m3_base_2.yaml 是 straight-bore（无入口喷嘴、无出口锥）。
# 但那份配置与生产 ifc.yaml 除几何外口径全不同（DT、入口速度、壁温 ramp、
# 阻力车道、气固换热、内边界），直接对拍无法归因。
# 因此这里以 configs/ax_qz350_ifc.yaml 为底，由 make_qz350_nocone_config.py
# 只删两处块：
#     geometry.outlet_cone          (24mm 实心石英锥，壁线 r=24.5-0.136667*(z-200))
#     initialCondition.solid.cone   (porosity 0 -> solid=1)
# 生成 configs/ax_qz350_ifc_nocone.yaml；解析后其余逐键一致（校验 True）。
# boot 实测：solid>=1 由 5897 -> 0，石英棉 960 / 床 288 逐格不变，
# 气相 27155 -> 33052（正好 +5897）。
#
# 四腿（A=有锥 / B=直筒），环境变量除 CFG/RUN 外完全相同：
#   flow 10000 步 = 5 s    —— 纯流场：出口速度、面积收缩、床段流动是否受下游影响
#   full 100000 步 = 50 s  —— 全物理：床温/热解产率/出口气相温度与物种
# 两条 full 腿每 25000 步一帧（t=12.5/25/37.5/50 s），可画等时时间序列。
# 两条腿都用配置里已统一的 darcy-high，不设 LBM_QZ_POROUS（避免覆盖干扰）。
#
# 注意 RUN_ID 末段要唯一：run_qz350_full.py 用 RUN_ID.split('_')[-1]
# 生成 PNG 文件名后缀，同名会互相覆盖。
cd D:/YZS/lbm_multiphysics
export PYTHONPATH=.
export TI_CPU_MAX_NUM_THREADS=8
export LBM_QZ_REPORT_S=120
PY=.venv/Scripts/python.exe
LOG=runs/qz350_cone_ab_driver.log
: > "$LOG"
log () { echo "$1 $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"; }

log "CONE A/B START (flow 10000 + full 100000, A=ifc / B=nocone)"

# ---- A. flow-only 严格对拍 (t=5s) ----
LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_cone_Aflow \
LBM_QZ_SNAP=5000 "$PY" -u scripts/experiments/run_qz350_full.py flow 10000 \
  > runs/qz350_cone_Aflow.log 2>&1
log "A flow 10000 steps exit=$?"

LBM_QZ_CFG=configs/ax_qz350_ifc_nocone.yaml LBM_QZ_RUN=qz350_cone_Bflow \
LBM_QZ_SNAP=5000 "$PY" -u scripts/experiments/run_qz350_full.py flow 10000 \
  > runs/qz350_cone_Bflow.log 2>&1
log "B flow 10000 steps exit=$?"

log "FLOW PAIR DONE"

# ---- B. full 全物理严格对拍 (t=50s) ----
LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_cone_Afull \
LBM_QZ_SNAP=25000 "$PY" -u scripts/experiments/run_qz350_full.py full 100000 \
  > runs/qz350_cone_Afull.log 2>&1
log "A full 100000 steps exit=$?"

LBM_QZ_CFG=configs/ax_qz350_ifc_nocone.yaml LBM_QZ_RUN=qz350_cone_Bfull \
LBM_QZ_SNAP=25000 "$PY" -u scripts/experiments/run_qz350_full.py full 100000 \
  > runs/qz350_cone_Bfull.log 2>&1
log "B full 100000 steps exit=$?"

log "CONE A/B ALL DONE"
