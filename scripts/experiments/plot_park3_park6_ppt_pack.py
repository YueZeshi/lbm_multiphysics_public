import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'PPT_资料_park3三反应_vs_park6六反应_2026-10-30'
OUT.mkdir(parents=True,exist_ok=True)
T=(633,688,736,783,831,879)
P6=ROOT/'runs/park6_ofaligned_2026-10-29'
P6B=ROOT/'runs/park6_lead_2026-10-30'
M3=ROOT/'runs/park3_ofaligned_2026-10-28'
REF=ROOT/'data/reference/park_macro_tga'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
Q_EN={'中心温度':'Centre temperature','表面温度':'Surface temperature','失重曲线':'Mass loss'}

def readcsv(path):
    rows=[]
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.reader(f):
            if r and not r[0].startswith('#'): rows.append(r)
    return rows

def _is_float(v):
    try: float(v); return True
    except (TypeError,ValueError): return False

def pair(path):
    rows=[]
    for r in readcsv(path):
        if len(r)>=2:
            try: rows.append((float(r[0]),float(r[1])))
            except ValueError: pass
    a=np.asarray(rows,float)
    if a.size==0: raise ValueError(f'No numeric two-column rows in {path}')
    return a[:,0],a[:,1]
def park6dir(t):
    d=P6B/f'park6_T{t}'/f'T{t}'
    return d if d.is_dir() else P6/f'park6_T{t}'/f'T{t}'
def exp_temp(t,kind):
    p=REF/f'{t}K/experiment/temperature_park.csv'
    if p.exists():
        a=np.array([[float(r[0]),float(r[1]),float(r[2])] for r in readcsv(p) if len(r)>=3 and _is_float(r[0])])
        return a[:,0],a[:,2 if kind=='center' else 1]
    if t==736:
        nm='center' if kind=='center' else 'surface'
        p=ROOT/'docs/comsol'/f'pyrolysis_wood_experimental_data_T_{nm}.txt'
        if p.exists():
            a=np.array([[float(x) for x in r.split(';')[:2]] for r in p.read_text(encoding='utf-8-sig').splitlines() if ';' in r])
            return a[:,0],a[:,1]
    p=REF/'fig3'/f'park_fig3_T{t}_{kind}.csv'
    if p.exists(): return pair(p)
    return None

def of_temp(t, kind):
    p=REF/f'{t}K'/'ofax'/'temperature_probes_1s.csv'
    if not p.exists(): return None
    col=4 if kind=='center' else 6
    rows=[]
    for r in readcsv(p):
        if len(r)>col and _is_float(r[0]) and _is_float(r[col]): rows.append((float(r[0]),float(r[col])))
    if not rows: return None
    a=np.asarray(rows,float)
    return a[:,0],a[:,1]

def of_mass(t):
    p=REF/f'{t}K'/'ofax'/'mass_yields.csv'
    if not p.exists(): return None
    rows=[]
    for r in readcsv(p):
        if len(r)>5 and _is_float(r[0]) and _is_float(r[5]): rows.append((float(r[0]),float(r[5])))
    if not rows: return None
    a=np.asarray(rows,float)
    return a[:,0],a[:,1]

def plot_one(t,qty):
    fig,ax=plt.subplots(figsize=(8.3,4.8),layout='constrained')
    qtitle=Q_EN[qty]
    if qty in ('中心温度','表面温度'):
        kind='center' if qty=='中心温度' else 'surface'; field='TS_center_point' if kind=='center' else 'TS_surface_point'
        field='TS_center_point' if qty=='中心温度' else 'TS_surface_point'
        series=[]
        for leg,d,label,color,ls in [('park6 six reactions',park6dir(t),'Park6 (6 reactions)','#6f42c1','-'),('model-3 three reactions',M3/f'T{t}','Model-3 (3 reactions)','#d62728','--')]:
            p=d/f'{field}.csv'
            if p.exists():
                x,y=pair(p); ax.plot(x,y,label=label,color=color,lw=2.2,ls=ls); series.append((x,y))
        e=exp_temp(t,kind)
        if e is not None:
            ax.plot(*e,label='Experiment',color='#202020',lw=1.8,ls=':')
        o=of_temp(t,kind)
        if o is not None:
            ax.plot(*o,label='OpenFOAM (3-reaction model)',color='#008c95',lw=1.8,ls='-.')
        ax.set_ylabel('Temperature (K)'); ax.set_xlabel('Time (s)')
    else:
        # Plot remaining solid mass ratio, consistent definition: wood+intermediate+char / initial solid.
        for d,label,color,ls in [(park6dir(t),'Park6 (6 reactions)','#6f42c1','-'),(M3/f'T{t}','Model-3 (3 reactions)','#d62728','--')]:
            files=[d/f'{n}_S_global_integral.csv' for n in ('wood','intermediate','char')]
            if all(p.exists() for p in files):
                x,w=pair(files[0]); _,i=pair(files[1]); _,c=pair(files[2]); ax.plot(x,(w+i+c)/(w[0]+i[0]+c[0]),label=label,color=color,lw=2.2,ls=ls)
        p=REF/f'{t}K/experiment'/f'massdrop_{t}K_column.csv'
        if p.exists():
            x,y=pair(p); ax.plot(x,y,label='Experiment',color='#202020',lw=1.8,ls=':')
        o=of_mass(t)
        if o is not None:
            ax.plot(*o,label='OpenFOAM (3-reaction model)',color='#008c95',lw=1.8,ls='-.')
        ax.set_ylabel('Remaining mass / initial mass (-)'); ax.set_xlabel('Time (s)'); ax.set_ylim(-.04,1.04)
    ax.set_title(f'{t} K | {qtitle}',loc='left',fontweight='bold'); ax.grid(alpha=.23); ax.legend(frameon=False)
    # Do not extend OF beyond its measured/simulated coverage; keep longer LBM/experiment tails visible.
    p=OUT/f'{t}K_{qty}.png'; fig.savefig(p,dpi=220); fig.savefig(p.with_suffix('.pdf')); plt.close(fig)
    return p

for t in T:
    for q in ('中心温度','表面温度','失重曲线'):
        plot_one(t,q)

# All-temperature overview, one quantity per figure.
for qty in ('中心温度','表面温度','失重曲线'):
    fig,axs=plt.subplots(2,3,figsize=(14,8.2))
    for ax,t in zip(axs.flat,T):
        if qty in ('中心温度','表面温度'):
            kind='center' if qty=='中心温度' else 'surface'; field='TS_center_point' if kind=='center' else 'TS_surface_point'
            field='TS_center_point' if qty=='中心温度' else 'TS_surface_point'
            for d,label,color,ls in [(park6dir(t),'Park6 (6R)','#6f42c1','-'),(M3/f'T{t}','Model-3 (3R)','#d62728','--')]:
                p=d/f'{field}.csv'
                if p.exists(): ax.plot(*pair(p),label=label,color=color,lw=1.7,ls=ls)
            e=exp_temp(t,kind)
            if e is not None: ax.plot(*e,label='Experiment',color='#222',ls=':',lw=1.3)
            o=of_temp(t,kind)
            if o is not None: ax.plot(*o,label='OpenFOAM (3R)',color='#008c95',ls='-.',lw=1.3)
            ax.set_ylabel('T (K)')
        else:
            for d,label,color,ls in [(park6dir(t),'Park6 (6R)','#6f42c1','-'),(M3/f'T{t}','Model-3 (3R)','#d62728','--')]:
                fs=[d/f'{n}_S_global_integral.csv' for n in ('wood','intermediate','char')]
                if all(p.exists() for p in fs):
                    x,w=pair(fs[0]); _,i=pair(fs[1]); _,c=pair(fs[2]); ax.plot(x,(w+i+c)/(w[0]+i[0]+c[0]),label=label,color=color,lw=1.7,ls=ls)
            p=REF/f'{t}K/experiment'/f'massdrop_{t}K_column.csv'
            if p.exists(): ax.plot(*pair(p),label='Experiment',color='#222',ls=':',lw=1.3)
            o=of_mass(t)
            if o is not None: ax.plot(*o,label='OpenFOAM (3R)',color='#008c95',ls='-.',lw=1.3)
            ax.set_ylim(-.04,1.04); ax.set_ylabel('m/m0 (-)')
        # Preserve the full LBM/experiment duration for low-temperature cases.
        ax.set_title(f'{t} K'); ax.set_xlabel('Time (s)'); ax.grid(alpha=.2)
    handles={}
    for axis in axs.flat:
        hh,ll=axis.get_legend_handles_labels()
        for handle,label in zip(hh,ll): handles.setdefault(label,handle)
    fig.legend(handles.values(),handles.keys(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005))
    fig.suptitle(f'Park3 model-3 (3 reactions) vs Park6 (6 reactions) | {Q_EN[qty]}',y=.99,fontweight='bold')
    fig.tight_layout(rect=(0,.06,1,.94))
    fig.savefig(OUT/f'Overview_{Q_EN[qty].replace(" ","_")}.png',dpi=220,bbox_inches='tight'); fig.savefig(OUT/f'Overview_{Q_EN[qty].replace(" ","_")}.pdf',bbox_inches='tight'); plt.close(fig)

# All current VTS snapshots are step 0 with Ts=305 K; a time-evolution GIF would be misleading.
try:
    snapshots=[]
    for t in T:
        d=park6dir(t).parents[1]/f'vtk_T{t}'
        for p in sorted(d.glob('*.vts')) if d.exists() else []:
            import pyvista as pv
            grid=pv.read(p)
            if 'Ts' in grid.point_data and float(np.ptp(grid.point_data['Ts']))>1e-6:
                snapshots.append((t,p))
    if snapshots:
        (OUT/'场图数据有效性.txt').write_text('Found spatially varying terminal snapshots; GIF disabled until multiple time snapshots are available.\n',encoding='utf-8')
    else:
        (OUT/'场图GIF说明.txt').write_text('未生成场图变化 GIF：现存 VTS 均为 step 0 初始快照，Ts=305 K 常值（无场变化）；用其制作 GIF 会造成误导。请重新输出多个时刻的 VTK 场后再生成时间演化 GIF。\n',encoding='utf-8')
except Exception as exc:
    (OUT/'场图GIF说明.txt').write_text('未生成场图 GIF：VTK 场数据检查失败。\n'+repr(exc)+'\n',encoding='utf-8')

# Data source caveat and index.
lines=['# PPT 图件包：三反应模型、OpenFOAM 与六反应模型对比','', '每档温度分别提供中心温度、表面温度、失重曲线 PNG（高分辨率）和 PDF（矢量）；另附每个物理量的六温总览图。','', '## 数据口径','- 六反应：LBM Park6（Park 2010 Table 10），优先使用隔离重跑 `runs/park6_lead_2026-10-30/park6_T<T>/T<T>/`；缺失温度则取 `runs/park6_ofaligned_2026-10-29/park6_T<T>/T<T>/`。','- 三反应 LBM：model-3，来自 `runs/park3_ofaligned_2026-10-28/T<T>/`。','- OpenFOAM（OF）数据只对应三反应模型，本图作为独立的三反应 OF 结果展示，**不包含六反应 OF 结果**。温度取 `ofax/temperature_probes_1s.csv` 的固体中心/表面探针，失重取 `ofax/mass_yields.csv` 的总质量比 m_total_m0。','- 实验：中心/表面温度优先使用原始温度记录；736 K 用 COMSOL 实验探针；783/831 K 使用 Park Fig. 3 数字化曲线。失重使用相应温度实验 massdrop 文件。','- LBM 失重按 `(wood + intermediate + char) / 初始固体总量` 计算；OF 与实验按各自数据中的总质量比 m/m0 绘制。','- 场图 GIF 未生成：现存 VTS 为 step 0 初始快照（Ts=305 K 常值），无场变化信息。','', '## 文件命名','- `<温度>K_中心温度|表面温度|失重曲线.png/.pdf`：单工况单物理量。','- `Overview_<quantity>.png/.pdf`：六温面板总览。','']
(OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
print(f'Created charts in {OUT}')
