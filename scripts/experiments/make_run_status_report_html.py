"""Generate a self-contained HTML + PDF status report (2026-11-09).

Reads run_status_matrix.json and embeds two key figures as base64 so the
HTML is fully portable and prints to PDF cleanly (no file:// resolution
issues). PDF is produced via the local headless Chrome if available.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DOC = os.path.join(ROOT, "tests", "docs", "experiments")
FIG_DIR = os.path.join(HERE)
MATRIX = os.path.join(HERE, "run_status_matrix.json")


def b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def fig(name: str, cap: str) -> str:
    p = os.path.join(FIG_DIR, name)
    if not os.path.exists(p):
        return ""
    return (f'<figure><img src="data:image/png;base64,{b64(p)}" '
            f'alt="{cap}"/><figcaption>{cap}</figcaption></figure>')


def matrix_table() -> str:
    data = json.load(open(MATRIX, encoding="utf-8"))
    rows = ""
    for r in data:
        cls = "ok" if r["status"] == "OK" else "fail"
        rb = r.get("rho_band") or [0, 0]
        rows += (
            f"<tr><td>{r['id']}</td><td>{r['family']}</td>"
            f"<td>{'x'.join(str(x) for x in r['grid'])}</td>"
            f"<td>{r['dx']*1e3:.3f}</td><td>{r['t_phys']:.4f}</td>"
            f"<td>[{rb[0]:.5f},{rb[1]:.5f}]</td>"
            f"<td>{r['u_max']:.5f}</td>"
            f"<td>{'否' if not r.get('nan') else '是'}</td>"
            f"<td class='{cls}'>{r['status']}</td></tr>")
    return rows


HTML = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>qz350/射流 多工况「能不能跑」状态报告 (2026-11-09)</title>
<style>
@page {{ size: A4; margin: 16mm 14mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: "Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;
  color:#1a1a1a; line-height:1.6; font-size:13px; max-width:920px; margin:0 auto; padding:18px; }}
h1 {{ font-size:22px; border-bottom:3px solid #2c5f8a; padding-bottom:8px; }}
h2 {{ font-size:17px; margin-top:26px; color:#2c5f8a; border-left:5px solid #2c5f8a; padding-left:8px; }}
h3 {{ font-size:14px; margin-top:16px; }}
.meta {{ color:#666; font-size:12px; margin-bottom:18px; }}
table {{ border-collapse:collapse; width:100%; margin:10px 0; font-size:12px; }}
th,td {{ border:1px solid #bbb; padding:5px 7px; text-align:center; }}
th {{ background:#2c5f8a; color:#fff; }}
tr:nth-child(even) td {{ background:#f3f7fb; }}
td.ok {{ color:#1a7a1a; font-weight:bold; }}
td.fail {{ color:#c0392b; font-weight:bold; }}
.yes {{ color:#1a7a1a; font-weight:bold; }}
.warn {{ color:#c0392b; font-weight:bold; }}
figure {{ margin:14px 0; text-align:center; }}
figure img {{ max-width:100%; border:1px solid #ccc; }}
figcaption {{ font-size:11px; color:#555; margin-top:4px; }}
code {{ background:#eee; padding:1px 4px; border-radius:3px; font-size:11px; }}
.note {{ background:#fff8e6; border:1px solid #f0d68a; padding:8px 12px; border-radius:5px; }}
</style></head><body>

<h1>qz350 / 射流 多工况「能不能跑」状态报告</h1>
<div class="meta">日期：2026-11-09 ｜ 分支：develop ｜ 口径：flow-only 冒烟 + 既有长腿证据</div>

<p><b>用户提问：</b>当前状态是什么？<b>射流可不可以跑、锥形收口可不可以跑、普通均匀流可不可以跑？</b>
本报告用一套统一口径（flow-only、arch=cpu、4000 步、关闭输出）对三族共 6 条腿实跑冒烟，
并叠加既有长腿（锥 300k 步、射流 32812 步）与 Poiseuille 体检结论，逐族给出判断。</p>

<h2>0. 结论速览（直接回答三个问题）</h2>
<table>
<tr><th>工况</th><th>能不能跑</th><th>实据</th><th>备注</th></tr>
<tr><td>普通均匀流</td><td class="yes">✅ 能跑</td>
<td>uniform_clean / straight_bed 均 OK，rho 带 [0.999,1.000]</td>
<td>干净直管与直筒+床都稳定；基核精度 R²=1.0000000</td></tr>
<tr><td>锥形收口</td><td class="yes">✅ 能跑</td>
<td>cone_coarse(DX0.5) / cone_fine(DX0.25) 均 OK；长腿 300k 步/t=150s 无 NaN</td>
<td>弱可压缓慢发展，非严格稳态；粗网格斜边有阶梯</td></tr>
<tr><td>受限射流（无床）</td><td class="yes">✅ 能跑且长时稳定</td>
<td>jet_confined_ax OK；长腿 32812 步 SURVIVED，rho [0.999,1.031]</td>
<td>半角实测 9.01°，与受限射流理论一致</td></tr>
<tr><td>受限射流 + 多孔床</td><td class="warn">⚠ 待复核</td>
<td>jet_poro_bed 短跑无 NaN，但密度带单调扩张（rho_max 1.10→1.14）超保守阈值 → FAIL</td>
<td>自由射流无密度锚出口 + Darcy 床耦合；多孔模块单步开销 ~40×</td></tr>
</table>

<div class="note"><b>一句话：</b>均匀流与锥形收口可放心跑；受限射流本身稳定；
<b>射流+多孔床组合</b>在 4000 步短跑内未见发散但密度持续漂移，需长腿（≥3 万步）复核后才能下「可长时间跑」的结论。</div>

<h2>1. 统一冒烟矩阵（flow-only，arch=cpu，4000 步）</h2>
<p>脚本：<code>scripts/experiments/check_run_status_matrix.py --steps 4000</code>；
产物：<code>scripts/experiments/run_status_matrix.json</code>。判据：全程有限 + rho 带不失控
（rho_max≤1.10 且 rho_min≥0.90）+ 速度不爆。</p>
<table>
<tr><th>id</th><th>族</th><th>网格</th><th>DX(mm)</th><th>t(s)</th><th>rho 带</th><th>|u|max</th><th>NaN</th><th>状态</th></tr>
{matrix_table()}
</table>

<h2>2. A 族：普通均匀流 —— ✅ 能跑</h2>
<p>两条腿都 OK，rho 带极紧（≤5e-3），说明等温直管/直筒床启动后迅速进入守恒状态：</p>
<ul>
<li><b>uniform_clean</b>：剥掉全部几何与多孔区的干净直管，均匀入口 + <code>outlet_pressure</code>，rho [0.99890,1.00005]。</li>
<li><b>straight_bed</b>：直筒 + 石英棉/生物质床（无锥），多孔模块 ON，rho [0.99919,1.00002]。</li>
</ul>
<p><b>交叉验证（Poiseuille 体检 2026-11-07）：</b>生产配置路径下压力出口
<code>q_out/q_in = 1.0008</code>（质量守恒），速度剖面 <code>R²=1.00000</code>。
诊断还修好两类历史缺陷：① <code>outlet_convective</code> 无密度锚会在干净管线性充气
（M 30000 步→3.04×），qz350 生产用 <code>outlet_pressure</code> 不踩坑；
② 均匀速度入口被壁角点截掉最外圈流量（nr=20 时少 9.3%），改用
<code>velocityProfile: parabolic</code> 后误差降到 O(1/n²)。基核本身精确
（2D/AX 周期+Guo 力 Poiseuille：<code>u_max/u_ana</code> 误差 ~1e-4，R²=1.0000000），
<b>求解器流体没有坏</b>。</p>

<h2>3. B 族：锥形收口 —— ✅ 能跑</h2>
<p>粗细网格两条腿冒烟均 OK，叠加长腿证据：</p>
<ul>
<li><b>cone_coarse</b>（生产口径 24mm 实心锥，DX=0.5mm）：rho [1.00000,1.00648]，|u|max 0.030 m/s。</li>
<li><b>cone_fine</b>（同一锥的 dx025 孪生，DX=0.25mm）：rho [1.00000,1.00428]，|u|max 0.0155 m/s。</li>
<li><b>长腿</b>（100k+300k 步合并，t 到 150s）：<b>全程无 NaN</b>，rho 带始终 [1.000000,1.0106]，
|u|max 从 0.053（10s）→0.068（150s），增速逐段递减（弱可压正常发展，非严格稳态）。</li>
</ul>
<p><b>阶梯问题（与「能不能跑」独立，但影响精度）：</b>粗网格斜边台高 0.5/1.0mm、与设计壁线偏差 max 0.522mm、
出口气相半径读到 4.50mm；细网格 dx025 台高减半、偏差 0.302mm、出口 4.00mm 逐格吻合设计。
<b>「加厚出口锥盒子」不能消阶梯</b>（台阶由 DX 体素化决定，与盒厚无关；错误加厚还会把出口喉口从 4.50 吃到 0.50mm 导致必发散）。
真正平滑的方案是切到 <code>configs/ax_qz350_ifc_dx025.yaml</code>（已有配置，且对喉口/出口面积敏感量本就要求走 dx025 孪生）。</p>
{fig("qz350_cone_stability.png", "图1 锥出口长腿：rho 带与 |u|max 演化（无 NaN，弱可压缓慢发展）")}
{fig("qz350_cone_thickness.png", "图2 出口锥阶梯量化：粗/细网格台高与偏差对比")}

<h2>4. C 族：射流 —— ✅ 射流本身能跑；⚠ 射流+多孔床待复核</h2>
<h3>4.1 受限圆形射流（无床）✅</h3>
<ul>
<li><b>jet_confined_ax</b>（2mm 喷嘴 / 15mm 管，Re≈12.5，DX=0.1mm）：冒烟 OK，rho [0.91077,1.09739]
（自由射流 <code>outlet_convective</code> 出口无密度锚，带宽是设计预期）。</li>
<li><b>长腿复核</b>（<code>jet_stability_cpu.log</code>，32812 步 / 2.37e9 cell-steps / 102s）：
<code>SURVIVED</code>，rho 稳态段 [0.9989,1.0307]，半角实测 <b>9.01°</b>（受限射流非自由射流 5.7°，与理论一致），
<code>Q(last)/Q(0)=1.3386</code>、<code>M(last)/M(0)=1.3264</code> 为轴向空间通量比（近场穿透/回流建立），非时间漂移。</li>
</ul>
<h3>4.2 受限射流 + 多孔床（jet_poro_bed）⚠</h3>
<p>短跑 4000 步（物理时长仅 <b>0.0267s</b>）内 <b>无 NaN</b>，但密度带<b>单调扩张</b>：</p>
<table>
<tr><th>step</th><th>rho_min</th><th>rho_max</th><th>|u|max</th></tr>
<tr><td>500</td><td>0.90906</td><td>1.09692</td><td>0.12636</td></tr>
<tr><td>2000</td><td>0.93879</td><td>1.13029</td><td>0.12773</td></tr>
<tr><td>4000</td><td>0.94514</td><td>1.13854</td><td>0.13004</td></tr>
</table>
<p>rho_min 与 rho_max 同步单调上升，增速约 1.2e-5/步。在 0.027s 内就触及 1.14 阈值，按保守判据判 <b>FAIL</b>。
成因：<b>自由射流 <code>outlet_convective</code> 无密度锚</b> + <b>多孔床 Darcy 阻力</b>的耦合——
床的阻力建立压强/密度梯度，而锚定出口缺位使该梯度持续累积（与 Poiseuille 体检③「强阻力把格子密度撑大」同源）。
注意 <code>jet_confined_ax</code>（无床）长腿 rho 始终 [0.999,1.031]，说明<b>床是密度漂移的触发项</b>，而非射流本身。</p>
<div class="note"><b>结论：</b>射流+多孔床组合<b>短跑不发散但趋势不利</b>，不能直接下「可长时间跑」论断；
需补一条 ≥3 万步长腿看漂移是否饱和。另外该腿单步开销 <b>~40×</b>（多孔 ON：4000 步 1163s vs 多孔 OFF 29s），
提示多孔模块逐步进的阻力计算开销偏大，属性能待查项（与稳定性无关）。</div>

<h2>5. 综合判定与遗留</h2>
<p><b>已确认可跑（放心使用）：</b></p>
<ol>
<li>普通均匀流（干净直管 / 直筒+床）。</li>
<li>锥形收口（粗、细网格；长腿 300k 步无 NaN）。</li>
<li>受限圆形射流（无床），长时稳定。</li>
</ol>
<p><b>待复核 / 注意：</b></p>
<ul>
<li>⚠ <code>jet_poro_bed</code>：补 ≥3 万步长腿，确认密度漂移是否饱和；若该组合确为生产所需，
考虑给出口加锚或缩小床阻力 Ma。</li>
<li>⚠ 锥出口 150s 时 |u|max 仍在缓慢爬升，长生产腿（~2500s）需把 rho 上界/|u|max 纳入进度日志持续监控。</li>
<li>阶梯：生产口径建议整体切 <code>ax_qz350_ifc_dx025.yaml</code> 消斜边台阶。</li>
<li>性能：多孔模块逐步进开销 ~40×，影响带床算例周转，建议排查。</li>
</ul>

<h2>6. 复现命令</h2>
<pre><code>cd D:/YZS/lbm_multiphysics
# 三族统一冒烟矩阵（6 腿 × 4000 步，约 30 min，arch=cpu）
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=4 \\
  .venv/Scripts/python.exe -u scripts/experiments/check_run_status_matrix.py --steps 4000

# 射流稳定性长腿（CPU 适配层，自带 NaN tripwire）
PYTHONPATH=. .venv/Scripts/python.exe -u \\
  scripts/experiments/check_jet_stability_cpu.py --tag stability_cpu --seconds 0.35 --every 2000

# 锥出口稳定性长腿（两条：100k + 300k 步）
PYTHONPATH=. TI_CPU_MAX_NUM_THREADS=8 \\
  LBM_QZ_CFG=configs/ax_qz350_ifc.yaml LBM_QZ_RUN=qz350_cone_stabA \\
  LBM_QZ_SNAP=20000 .venv/Scripts/python.exe -u scripts/experiments/run_qz350_full.py flow 100000</code></pre>

<h2>7. 产物清单</h2>
<ul>
<li><code>scripts/experiments/run_status_matrix.json</code> / <code>runs/run_status_matrix.log</code>：三族冒烟原始数据。</li>
<li><code>runs/jet_stability_cpu.log</code>：射流长腿稳定性原始日志。</li>
<li><code>tests/docs/experiments/qz350_cone_thickness_stability_2026-11-08.md</code>：锥稳定性与加厚/阶梯量化。</li>
<li><code>tests/docs/experiments/poiseuille_health_2026-11-07.md</code>：均匀流基核体检。</li>
<li>图件：<code>qz350_cone_stability.png</code>、<code>qz350_cone_thickness.png</code>、<code>qz350_cone_ab_geometry_flow.png</code>、<code>qz350_cone_ab_physics.png</code>。</li>
</ul>

</body></html>"""

HTML_PATH = os.path.join(DOC, "run_status_report_2026-11-09.html")
PDF_PATH = os.path.join(DOC, "run_status_report_2026-11-09.pdf")

os.makedirs(DOC, exist_ok=True)
with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(HTML)
print("wrote", HTML_PATH, os.path.getsize(HTML_PATH), "bytes")

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if os.path.exists(CHROME):
    try:
        subprocess.run(
            [CHROME, "--headless", "--disable-gpu", "--no-sandbox",
             f"--print-to-pdf={PDF_PATH}",
             "--run-all-compositor-stages-before-draw",
             "--virtual-time-budget=10000",
             f"file://{HTML_PATH}"],
            check=True, capture_output=True, timeout=120)
        print("wrote", PDF_PATH, os.path.getsize(PDF_PATH), "bytes")
    except Exception as exc:  # noqa: BLE001
        print("PDF FAILED:", type(exc).__name__, exc)
else:
    print("chrome not found, skip PDF")
