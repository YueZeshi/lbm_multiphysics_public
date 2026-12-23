#!/usr/bin/env bash
# Role: ofax 侧「计算速度」取证脚本 —— 在装有 porousGasificationFoam 的 WSL 里重跑一遍
#       macroTGA ax 算例，抓取 OpenFOAM 自报的 ExecutionTime / ClockTime 与真实平均 dt，
#       并同时给出单核与 4 子域并行两档读数，供与 LBM ax 同口径对比。
# Callers: 人工在 DESKTOP-2TT9FKC（WSL Ubuntu 22.04 / 16 核）上执行；
#          产出喂给 tests/docs/experiments/ax_vs_ofax_cost_scale_2026-10-25.md §2.2 的折算表。
#
# 为什么需要它：仓内只有 yields.csv 与 5 s 采样，**没有**求解器的 ClockTime 行
# → ofax 的步时只能从「实跑起止时间戳」折算，误差不可控。本脚本把这条缺口闭合。
#
# 用法（在 WSL 里，仓库根目录）：
#   bash scripts/experiments/ofax_timing_run.sh                    # 全默认
#   bash scripts/experiments/ofax_timing_run.sh /path/to/UP 800    # 指定算例与 endTime
#   RUN_NPROCS=4 bash scripts/experiments/ofax_timing_run.sh       # 另跑 4 子域并行档
#
# 默认行为（不改动原始算例）：
#   1. 复制源算例到 <repo>/_tmp/ofax_timing/<stamp>/ 下两档：serial / nproc
#   2. serial 档：controlDict 写 numberOfSubdomains 无关，直接求解
#   3. nproc 档：decomposePar → mpirun -np N → reconstructPar（仅为统计，不重建场）
#   4. 两档都：endTime 改成指定值，writeInterval 放大到 endTime（只写末帧，减少 I/O）
#   5. 抓 ExecutionTime / ClockTime、Time = 行数（= 实际步数）、dt 统计，落到 timing.csv

set -euo pipefail

SRC_CASE="${1:-/home/yzs/dev/benchmarks/v2606/UP}"
END_TIME="${2:-800}"
RUN_NPROCS="${RUN_NPROCS:-4}"
SOLVER="${SOLVER:-porousGasificationFoam}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
WORK="$REPO_ROOT/_tmp/ofax_timing/$STAMP"
mkdir -p "$WORK"

if [[ ! -d "$SRC_CASE" ]]; then
    echo "ERROR: 算例目录不存在: $SRC_CASE" >&2
    echo "       试: ls /home/yzs/dev/benchmarks/v2606/" >&2
    exit 2
fi
if ! command -v "$SOLVER" >/dev/null 2>&1; then
    echo "ERROR: 找不到求解器 $SOLVER —— 先 source OpenFOAM 的 etc/bashrc" >&2
    exit 2
fi

echo "== ofax timing run =="
echo "  源算例 : $SRC_CASE"
echo "  endTime: $END_TIME"
echo "  工作区 : $WORK"
echo "  求解器 : $(command -v "$SOLVER")"

# ---------------------------------------------------------------------------
# 复制 + 改 controlDict（只动 endTime / writeInterval，物理一个字不改）
# ---------------------------------------------------------------------------
prepare() {
    local dst="$1"
    cp -a "$SRC_CASE" "$dst"
    # 清掉旧的时间目录与日志，避免 startFrom latestTime 直接秒退
    find "$dst" -maxdepth 1 -type d -regex '.*/[0-9]+\(\.[0-9]+\)?' -exec rm -rf {} + 2>/dev/null || true
    rm -f "$dst"/log.* 2>/dev/null || true
    local cd="$dst/system/controlDict"
    sed -i -E "s/^endTime[[:space:]]+.*;/endTime         $END_TIME;/" "$cd"
    sed -i -E "s/^writeInterval[[:space:]]+.*;/writeInterval   $END_TIME;/" "$cd"
    sed -i -E "s/^startFrom[[:space:]]+.*;/startFrom       startTime;/" "$cd"
    echo "  [prepared] $dst"
}

# ---------------------------------------------------------------------------
# 统计：步数 / 平均 dt / 求解器自报耗时
# ---------------------------------------------------------------------------
summarise() {
    local case_dir="$1" log="$2" label="$3"
    local nsteps avg_dt exec_s clock_s
    # Time = <t> 行数 = 实际推进的步数（每步一行）
    nsteps=$(grep -cE '^Time = ' "$log" || true)
    # 平均 dt：末个 Time 值 / 步数
    local t_last
    t_last=$(grep -E '^Time = ' "$log" | tail -1 | awk '{print $3}' || echo 0)
    avg_dt=$(awk -v t="$t_last" -v n="$nsteps" 'BEGIN{ if(n>0) printf "%.6g", t/n; else print 0 }')
    # OpenFOAM 自报
    exec_s=$(grep -E '^ExecutionTime = ' "$log" | tail -1 | sed -E 's/.*= ([0-9.eE+-]+) s.*/\1/' || echo "")
    clock_s=$(grep -E '^ClockTime = ' "$log" | tail -1 | sed -E 's/.*= ([0-9.eE+-]+) s.*/\1/' || echo "")
    printf '%s,%s,%s,%s,%s,%s,\n' \
        "$label" "$nsteps" "$t_last" "$avg_dt" "${exec_s:-NA}" "${clock_s:-NA}" \
        >> "$WORK/timing.csv"
    echo "  [$label] steps=$nsteps  t_last=$t_last  avg_dt=$avg_dt  ExecutionTime=${exec_s:-NA}s  ClockTime=${clock_s:-NA}s"
}

echo "label,nsteps,t_last,avg_dt,ExecutionTime_s,ClockTime_s,wall_s" > "$WORK/timing.csv"

# ---------------------------------------------------------------------------
# 档 1：串行单核
# ---------------------------------------------------------------------------
C1="$WORK/serial"
prepare "$C1"
T0=$(date +%s)
( cd "$C1" && "$SOLVER" > log.solver 2>&1 ) || { echo "串行档失败，见 $C1/log.solver" >&2; tail -20 "$C1/log.solver" >&2; exit 1; }
T1=$(date +%s)
echo "$((T1-T0))" > "$WORK/.wall_serial"
summarise "$C1" "$C1/log.solver" "serial_1core"

# ---------------------------------------------------------------------------
# 档 2：N 子域并行（可选，默认 4）
# ---------------------------------------------------------------------------
if command -v mpirun >/dev/null 2>&1; then
    C2="$WORK/nproc$RUN_NPROCS"
    prepare "$C2"
    # decomposeParDict 写死子域数，与 -np 一致；不覆盖原算例
    cat > "$C2/system/decomposeParDict" <<EOF
FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains $RUN_NPROCS;
method          simple;
simpleCoeffs    { n (2 2 1); delta 0.001; }
EOF
    ( cd "$C2" && decomposePar -force > log.decompose 2>&1 ) || { echo "decomposePar 失败" >&2; exit 1; }
    T0=$(date +%s)
    ( cd "$C2" && mpirun -np "$RUN_NPROCS" "$SOLVER" -parallel > log.solver 2>&1 ) \
        || { echo "并行档失败，见 $C2/log.solver" >&2; tail -20 "$C2/log.solver" >&2; exit 1; }
    T1=$(date +%s)
    echo "$((T1-T0))" > "$WORK/.wall_nproc"
    # 并行档的 ExecutionTime 是每 rank 的，取 master 的即可
    summarise "$C2" "$C2/log.solver" "nproc${RUN_NPROCS}"
else
    echo "  [skip] 没有 mpirun —— 只跑了串行档" >&2
fi

# ---------------------------------------------------------------------------
# 收口：把墙钟与核数补齐成一张可直接引用的表
# ---------------------------------------------------------------------------
python3 - "$WORK" "$RUN_NPROCS" <<'PY'
import csv, sys, pathlib
work = pathlib.Path(sys.argv[1]); np_ = sys.argv[2]
rows = list(csv.DictReader(open(work / "timing.csv")))
for r in rows:
    tag = "serial" if r["label"].startswith("serial") else f"nproc{np_}"
    f = work / f".wall_{tag}"
    r["wall_s"] = f.read_text().strip() if f.exists() else "NA"
    try:
        r["cores"] = 1 if tag == "serial" else int(np_)
    except ValueError:
        r["cores"] = "NA"
    try:
        r["core_sec_per_phys_sec"] = round(float(r["wall_s"]) * int(r["cores"]) / float(r["t_last"]), 2)
    except Exception:
        r["core_sec_per_phys_sec"] = "NA"
w = csv.DictWriter(open(work / "timing_full.csv", "w", newline=""), fieldnames=list(rows[0].keys()))
w.writeheader(); w.writerows(rows)
print("\n== 核对表 ==")
for r in rows:
    print(f"  {r['label']:<14} cores={r['cores']:<3} wall={r['wall_s']:<7} "
          f"steps={r['nsteps']:<8} avg_dt={r['avg_dt']:<10} "
          f"core*s/phys_s={r['core_sec_per_phys_sec']}")
print(f"\n落到: {work/'timing_full.csv'}")
print("把这个文件的内容抄进 tests/docs/experiments/ax_vs_ofax_cost_scale_2026-10-25.md §2.2 即可闭合缺口。")
PY
