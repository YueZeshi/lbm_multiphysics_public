#!/usr/bin/env python3
"""
LBM 2D Benchmark 验证脚本
===========================
运行所有 benchmark 算例并生成验证可视化。
用法:
  python benchmark_validate.py                         # 跑所有算例 + 可视化
  python benchmark_validate.py --visualize-only        # 只可视化已有结果
  python benchmark_validate.py --case poiseuille       # 只跑指定算例
  python benchmark_validate.py --skip-run              # 跳过运行,只绘图
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

# 项目 src 路径
SRC_DIR = Path(__file__).resolve().parents[0] / 'src'
sys.path.insert(0, str(SRC_DIR))

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# 算例定义
# ============================================================
CASES = [
    ('01 Poiseuille BGK',   '01_poiseuille/config_bgk_quick.yaml',
     'poiseuille_bgk',     '01_poiseuille/vtk', 'BGK'),
    ('02 Poiseuille MRT',   '01_poiseuille/config_mrt_quick.yaml',
     'poiseuille_mrt',     '01_poiseuille/vtk', 'MRT'),
    ('03 Cavity BGK',       '02_lid_driven_cavity/config_bgk_quick.yaml',
     'cavity_bgk',         '02_lid_driven_cavity/vtk', 'BGK'),
    ('04 Cavity MRT',       '02_lid_driven_cavity/config_mrt_quick.yaml',
     'cavity_mrt',         '02_lid_driven_cavity/vtk', 'MRT'),
    ('05 Thermal Channel',  '03_thermal_channel/config_quick.yaml',
     'thermal',            '03_thermal_channel/vtk', 'BGK'),
    ('06 Porous Flow',      '04_porous_flow/config_quick.yaml',
     'porous',             '04_porous_flow/vtk', 'BGK'),
    ('07 Pyrolysis',        '05_pyrolysis/config_quick.yaml',
     'pyrolysis',          '05_pyrolysis/vtk', 'BGK'),
]

BENCH_DIR = Path(__file__).parent.resolve()
OUTPUT_DIR = BENCH_DIR / '_validation'
OUTPUT_DIR.mkdir(exist_ok=True)

CWD_VTK = Path.cwd() / 'vtk'  # 部分配置写 path: vtk 会到 CWD

# ============================================================
# 运行算例
# ============================================================
def run_case(name, rel_path, short_name):
    """运行单个 benchmark 算例，返回耗时和状态。"""
    import logging

    from ruamel.yaml import YAML

    cfg_path = BENCH_DIR / rel_path
    vtk_dir = cfg_path.parent / 'vtk'

    if vtk_dir.exists():
        shutil.rmtree(vtk_dir)

    logger = logging.getLogger(f"LBM_{short_name}")
    logger.setLevel(logging.WARNING)
    for h in logger.handlers[:]:
        logger.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.WARNING)
    logger.addHandler(handler)

    yaml = YAML()
    with open(cfg_path, 'r', encoding='utf8') as f:
        config = yaml.load(f)

    config['basic']['arch'] = 'cpu'

    from LBM.app import application
    print(f"  [{name}] 运行中...", end=' ', flush=True)
    t0 = time.time()
    try:
        application(config, logger)
        elapsed = time.time() - t0
        vtk_files = sorted(vtk_dir.glob('*.vts')) if vtk_dir.exists() else []
        print(f"OK ({elapsed:.1f}s, {len(vtk_files)} 个 VTS 文件)")
        return {'status': 'OK', 'elapsed': elapsed, 'vtk_files': vtk_files, 'vtk_dir': vtk_dir}
    except Exception as e:
        elapsed = time.time() - t0
        print(f"FAIL ({elapsed:.1f}s): {e}")
        import traceback
        traceback.print_exc()
        return {'status': 'FAIL', 'elapsed': elapsed, 'vtk_files': [], 'vtk_dir': vtk_dir}

# ============================================================
# 读取 VTK（使用 vtk Python 模块，更健壮）
# ============================================================
def read_vtk_field(vtk_dir, short_name=None):
    """用 vtk 模块读取最后一个 VTS 文件的场数据。
    先查 case 目录, 再查 CWD/vtk/ 下匹配短名的文件。"""
    vts_files = []
    if vtk_dir and vtk_dir.exists():
        vts_files = sorted(vtk_dir.glob('*.vts'))
    if not vts_files and short_name and CWD_VTK.exists():
        vts_files = sorted(CWD_VTK.glob(f'*{short_name}*.vts'))
    if not vts_files:
        return None

    from vtk import vtkXMLStructuredGridReader
    from vtk.util import numpy_support

    reader = vtkXMLStructuredGridReader()
    reader.SetFileName(str(vts_files[-1]))
    reader.Update()
    output = reader.GetOutput()

    points = output.GetPoints()
    n_pts = output.GetNumberOfPoints()
    pts_array = np.zeros((n_pts, 3))
    for i in range(n_pts):
        pts_array[i] = points.GetPoint(i)

    # 读取所有场
    fields = {}
    for i in range(output.GetPointData().GetNumberOfArrays()):
        arr = output.GetPointData().GetArray(i)
        name = arr.GetName()
        ncomp = arr.GetNumberOfComponents()
        if ncomp == 1:
            data = numpy_support.vtk_to_numpy(arr)
        else:
            data = numpy_support.vtk_to_numpy(arr)
        fields[name] = data

    # 检查数据是否有效
    valid = True
    for name, data in fields.items():
        if np.any(np.isnan(data)):
            print(f"    [警告] {vts_files[-1].name}: {name} 含 NaN")
            valid = False

    if not valid:
        print(f"    [警告] {vts_files[-1].name}: VTK 数据无效 (NaN)，跳过可视化")
        return None

    return {
        'points': pts_array[:, :2],  # 只取 xy
        'fields': fields,
        'vts_file': vts_files[-1].name,
        'n_points': n_pts,
    }

# ============================================================
# Poiseuille 验证
# ============================================================
def plot_poiseuille(data, case_name, short_name):
    if data is None:
        print(f"  ⚠ {case_name}: 跳过")
        return

    pts = data['points']
    f = data['fields']

    vel = f.get('velocity', f.get('v'))
    if vel is None:
        print(f"  ⚠ {case_name}: 无速度场")
        return

    vx = vel[:, 0] if vel.ndim == 2 else vel
    x, y = pts[:, 0], pts[:, 1]

    # 中心截面
    x_mid = (x.max() + x.min()) / 2
    margin = (x.max() - x.min()) * 0.05
    mask = np.abs(x - x_mid) < margin
    if mask.sum() < 3:
        print(f"  ⚠ {case_name}: 截面点不足")
        return

    y_c = y[mask]
    v_c = vx[mask]

    # 解析抛物线
    y_min, y_max = y_c.min(), y_c.max()
    H = y_max - y_min
    y_norm = (y_c - y_min) / H
    v_max_fit = v_c.max()
    v_analytic = 4 * v_max_fit * y_norm * (1 - y_norm)

    rmse = np.sqrt(np.mean((v_c - v_analytic)**2))
    mape = np.mean(np.abs((v_c - v_analytic) / (np.abs(v_c) + 1e-10))) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f'{case_name} — Poiseuille Profile Validation')

    sc = ax1.scatter(x, y, c=vx, s=3, cmap='viridis')
    ax1.set_xlabel('x'); ax1.set_ylabel('y')
    ax1.set_title('Velocity Field vx')
    ax1.set_aspect('equal')
    plt.colorbar(sc, ax=ax1)

    sort = np.argsort(y_c)
    ax2.plot(v_c[sort], y_c[sort], 'b.-', label='LBM', markersize=4)
    ax2.plot(v_analytic[sort], y_c[sort], 'r--', label='Parabola (fit)', lw=2)
    ax2.set_xlabel('vx'); ax2.set_ylabel('y')
    ax2.set_title(f'Profile at x={x_mid:.4f}\nRMSE={rmse:.6f}  MAPE={mape:.1f}%')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    p = OUTPUT_DIR / f'{short_name}_profile.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"  ✅ {case_name}: 抛物线 MAPE={mape:.1f}% → {p.name}")

# ============================================================
# Cavity 验证
# ============================================================
def plot_cavity(data, case_name, short_name):
    if data is None:
        print(f"  ⚠ {case_name}: 跳过"); return

    pts, f = data['points'], data['fields']
    v = f.get('velocity', f.get('v'))
    if v is None:
        print(f"  ⚠ {case_name}: 无速度"); return

    vx, vy = v[:, 0], v[:, 1]
    x, y = pts[:, 0], pts[:, 1]
    xmid, ymid = (x.max()+x.min())/2, (y.max()+y.min())/2
    mx, my = (x.max()-x.min())*0.02, (y.max()-y.min())*0.02

    vm = vx[(np.abs(x-xmid) < mx)]  # 垂直线

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f'{case_name} — Cavity Velocity Profiles')
    sort = np.argsort(y[np.abs(x-xmid) < mx])
    ax1.plot(vx[np.abs(x-xmid) < mx][sort], y[np.abs(x-xmid) < mx][sort], 'b.-', ms=3)
    ax1.set_xlabel('vx'); ax1.set_ylabel('y'); ax1.set_title('Vertical Profile')
    ax1.grid(True, alpha=0.3)
    sort = np.argsort(x[np.abs(y-ymid) < my])
    ax2.plot(x[np.abs(y-ymid) < my][sort], vy[np.abs(y-ymid) < my][sort], 'b.-', ms=3)
    ax2.set_xlabel('x'); ax2.set_ylabel('vy'); ax2.set_title('Horizontal Profile')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    p = OUTPUT_DIR / f'{short_name}_profiles.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"  ✅ {case_name}: 速度剖面 → {p.name}")

    # 速度幅值
    fig, ax = plt.subplots(figsize=(6, 5))
    vm = np.sqrt(vx**2 + vy**2)
    sc = ax.scatter(x, y, c=vm, s=3, cmap='plasma')
    ax.set_aspect('equal'); plt.colorbar(sc, ax=ax, label='|v|')
    ax.set_title(f'{case_name} Velocity Magnitude')
    plt.tight_layout()
    p = OUTPUT_DIR / f'{short_name}_mag.png'
    fig.savefig(p, dpi=150); plt.close(fig)

# ============================================================
# Thermal 验证
# ============================================================
def plot_thermal(data, case_name, short_name):
    if data is None:
        print(f"  ⚠ {case_name}: 跳过"); return
    pts, f = data['points'], data['fields']
    x, y = pts[:, 0], pts[:, 1]

    # 找温度场
    tkeys = [k for k in f if k.lower() in ('temp','temperature','t','tf','ts','t_fluid')]
    print(f"  [诊断] 可用场: {list(f.keys())}")
    print(f"  [诊断] 疑似温度: {tkeys}")

    v = f.get('velocity', f.get('v'))
    rho = f.get('rho')
    n_plots = (1 if v is not None else 0) + len(tkeys) + (1 if rho is not None else 0)
    fig, axes = plt.subplots(1, max(2, n_plots), figsize=(6*max(2,n_plots), 4))
    if not hasattr(axes, '__len__'): axes = [axes]
    axes = axes.flatten()
    fig.suptitle(f'{case_name} — Thermal Channel')
    idx = 0
    if v is not None:
        vm = np.sqrt(v[:,0]**2 + v[:,1]**2)
        sc = axes[idx].scatter(x, y, c=vm, s=3, cmap='viridis')
        axes[idx].set_title('|v|'); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1
    for tk in tkeys:
        sc = axes[idx].scatter(x, y, c=f[tk], s=3, cmap='hot')
        axes[idx].set_title(tk); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1
    if rho is not None:
        sc = axes[idx].scatter(x, y, c=rho, s=3, cmap='plasma')
        axes[idx].set_title('rho'); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1
    for i in range(idx, len(axes)): axes[i].set_visible(False)
    plt.tight_layout()
    p = OUTPUT_DIR / f'{short_name}_fields.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"  ✅ {case_name}: 场图 → {p.name}")

# ============================================================
# Porous 验证
# ============================================================
def plot_porous(data, case_name, short_name):
    if data is None:
        print(f"  ⚠ {case_name}: 跳过"); return
    pts, f = data['points'], data['fields']
    x, y = pts[:, 0], pts[:, 1]

    print(f"  [诊断] 可用场: {list(f.keys())}")
    v = f.get('velocity', f.get('v'))
    rho = f.get('rho')
    solid = f.get('solid')

    n_plots = (1 if v is not None else 0) + (1 if rho is not None else 0)
    fig, axes = plt.subplots(1, max(2, n_plots), figsize=(6*max(2,n_plots), 4))
    if not hasattr(axes, '__len__'): axes = [axes]
    axes = axes.flatten()
    fig.suptitle(f'{case_name} — Porous Flow')
    idx = 0
    if v is not None:
        vm = np.sqrt(v[:,0]**2 + v[:,1]**2)
        sc = axes[idx].scatter(x, y, c=vm, s=3, cmap='viridis')
        axes[idx].set_title('|v|'); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1
    if rho is not None:
        sc = axes[idx].scatter(x, y, c=rho, s=3, cmap='plasma')
        axes[idx].set_title('rho'); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1
    if solid is not None:
        # 叠加上固体轮廓
        try:
            nx, ny = int(np.sqrt(len(x))), int(np.sqrt(len(x)))
            axes[0].contour(x.reshape(ny,nx), y.reshape(ny,nx),
                           solid.reshape(ny,nx), levels=[0.5], colors='r', lw=1)
        except Exception:  # solid contour is best-effort decoration
            pass
    for i in range(idx, len(axes)): axes[i].set_visible(False)
    plt.tight_layout()
    p = OUTPUT_DIR / f'{short_name}_fields.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"  ✅ {case_name}: 多孔介质场 → {p.name}")

# ============================================================
# Pyrolysis 验证
# ============================================================
def plot_pyrolysis(data, case_name, short_name):
    if data is None:
        print(f"  ⚠ {case_name}: 跳过"); return
    pts, f = data['points'], data['fields']
    x, y = pts[:, 0], pts[:, 1]

    print(f"  [诊断] 可用场: {list(f.keys())}")

    # 分物种场和温度场
    species = {k: v for k, v in f.items() if any(s in k.lower() for s in ['wood','tar','char','gas','n2','specie','y_'])}
    temps = {k: v for k, v in f.items() if any(s in k.lower() for s in ['temp','tf','ts','t_fluid','t_solid'])}
    v = f.get('velocity', f.get('v'))
    rho = f.get('rho')

    n_plots = 1 + len(species) + len(temps) + (1 if rho is not None else 0)
    ncols = max(3, (n_plots + 1) // 2)
    fig, axes = plt.subplots(2, ncols, figsize=(5*ncols, 8))
    axes = axes.flatten()
    fig.suptitle(f'{case_name} — Pyrolysis Fields')
    idx = 0

    if v is not None:
        vm = np.sqrt(v[:,0]**2+v[:,1]**2)
        sc = axes[idx].scatter(x, y, c=vm, s=3, cmap='viridis')
        axes[idx].set_title('|v|'); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1

    for name, arr in species.items():
        sc = axes[idx].scatter(x, y, c=arr, s=3, cmap='RdYlGn')
        axes[idx].set_title(name); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1

    for name, arr in temps.items():
        sc = axes[idx].scatter(x, y, c=arr, s=3, cmap='hot')
        axes[idx].set_title(name); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1

    if rho is not None:
        sc = axes[idx].scatter(x, y, c=rho, s=3, cmap='plasma')
        axes[idx].set_title('rho'); axes[idx].set_aspect('equal')
        plt.colorbar(sc, ax=axes[idx]); idx += 1

    for i in range(idx, len(axes)): axes[i].set_visible(False)
    plt.tight_layout()
    p = OUTPUT_DIR / f'{short_name}_fields.png'
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"  ✅ {case_name}: 热解场 → {p.name}")

    # 打印统计
    for name, arr in species.items():
        print(f"    [{name}] sum={arr.sum():.4f}  avg={arr.mean():.4f}  max={arr.max():.4f}")
    for name, arr in temps.items():
        print(f"    [{name}] avg={arr.mean():.4f}  max={arr.max():.4f}")

# ============================================================
# 路由表
# ============================================================
PLOTTERS = {
    'poiseuille': plot_poiseuille,
    'cavity':     plot_cavity,
    'thermal':    plot_thermal,
    'porous':     plot_porous,
    'pyrolysis':  plot_pyrolysis,
}

def get_plotter(short_name):
    for key, fn in PLOTTERS.items():
        if key in short_name:
            return fn
    return None

# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='LBM 2D Benchmark 验证')
    parser.add_argument('--visualize-only', action='store_true',
                        help='只可视化已有结果，不重新运行')
    parser.add_argument('--case', type=str, default=None,
                        help='只跑指定算例')
    args = parser.parse_args()

    print("=" * 60)
    print("LBM 2D Benchmark 验证")
    print(f"  模式: {'仅可视化' if args.visualize_only else '运行 + 可视化'}")
    print(f"  筛选: {args.case or '全部'}")
    print("=" * 60)

    summary = []

    for name, rel_path, short_name, vtk_rel, model in CASES:
        if args.case and args.case not in short_name:
            continue

        print(f"\n── {name} ({model}) ──")

        vtk_dir = BENCH_DIR / vtk_rel
        if not args.visualize_only:
            result = run_case(name, rel_path, short_name)
        else:
            vtk_files = sorted(vtk_dir.glob('*.vts')) if vtk_dir.exists() else []
            print(f"  [仅可视化] VTK: {len(vtk_files)} 个")
            result = {'status': 'OK' if vtk_files else 'N/A',
                      'vtk_dir': vtk_dir, 'elapsed': 0}

        plotter = get_plotter(short_name)
        if plotter:
            data = read_vtk_field(vtk_dir if result['status'] == 'OK' else None, short_name=short_name)
            plotter(data, name, short_name)
            summary.append({'name': name, 'status': result['status'],
                           'elapsed': result.get('elapsed', 0)})
        else:
            print(f"  ⚠ {name}: 无对应绘图器")

    # 汇总
    print("\n" + "=" * 60)
    print("汇总")
    print("-" * 60)
    for s in summary:
        m = '✅' if s['status'] == 'OK' else '❌'
        print(f"  {m}  {s['name']:25s} [{s['elapsed']:.1f}s]")
    print("=" * 60)

    pngs = sorted(OUTPUT_DIR.glob('*.png'))
    print(f"\n生成图片: {len(pngs)} 张")
    for p in pngs:
        print(f"  {p.name}")

if __name__ == '__main__':
    main()
