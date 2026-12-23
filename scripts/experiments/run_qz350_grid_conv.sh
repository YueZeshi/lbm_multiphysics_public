#!/bin/bash
# qz350 细网格 (DX=0.25mm) 补实验 —— 2026-11-07 实验缺口 #4
#
# 已有 15 份终态数据全部是粗网格 0.5mm；configs/ax_qz350_ifc_dx025.yaml 只有
# 初始化冒烟，从来没有一条真实生产腿。本驱动补两条：
#   A. 粗细网格 flow-only 严格对拍（同一物理时刻 t=5s）
#        粗 DT=5e-4  -> 10000 步
#        细 DT=2.5e-4 -> 20000 步
#      只差 DX/DT，用来量喉口开口、轴线速度、出口流量的网格收敛性。
#   B. 细网格全物理生产腿（t=25s，100000 步），终态与粗网格 A/B 腿的
#      full_snap_0050000.npz (t=25s) 严格等时对拍。
#
# 本机 16 核被后台灵敏度长跑占用，这里显式把 Taichi 线程限到 8，
# 避免把在跑的 kin20 / 几何轴四腿饿死。
cd D:/YZS/lbm_multiphysics
export PYTHONPATH=.
export TI_CPU_MAX_NUM_THREADS=8
export LBM_QZ_REPORT_S=60
PY=.venv/Scripts/python.exe
LOG=runs/qz350_grid_conv.log
: > "$LOG"
log () { echo "$1 $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"; }

log "GRID CONV START"

# ---- A. flow-only 等时对拍（t=5s）----
LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_gridconv_coarse \
LBM_QZ_SNAP=10000 "$PY" -u scripts/experiments/run_qz350_full.py flow 10000 \
  > runs/qz350_gridconv_coarse.log 2>&1
log "coarse flow 10000 steps exit=$?"

LBM_QZ_CFG=configs/ax_qz350_ifc_dx025.yaml LBM_QZ_RUN=qz350_gridconv_fine \
LBM_QZ_SNAP=20000 "$PY" -u scripts/experiments/run_qz350_full.py flow 20000 \
  > runs/qz350_gridconv_fine.log 2>&1
log "fine   flow 20000 steps exit=$?"

log "GRID PAIR DONE"

# ---- B. 细网格全物理生产腿（等时 t=25s 对拍点）----
LBM_QZ_CFG=configs/ax_qz350_ifc_dx025.yaml LBM_QZ_RUN=qz350_dx025_t25 \
LBM_QZ_SNAP=25000 "$PY" -u scripts/experiments/run_qz350_full.py full 100000 \
  > runs/qz350_dx025_t25.log 2>&1
log "dx025 full 100000 steps exit=$?"

log "GRID CONV ALL DONE"
