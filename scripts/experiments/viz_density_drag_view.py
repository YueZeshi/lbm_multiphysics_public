"""Build a self-contained interactive HTML viewer for the Darcy flow fields.

Reads density_drag_flowfields_2026-11-07.{npz,json} (viz_density_drag_capture.py)
and writes tests/docs/experiments/density_drag_flowfield_view_2026-11-07.html.
All field data is embedded as one base64 float32 blob -- no server, no CDN,
no external files. Controls: leg / variable / time slider / playback / mirror /
velocity vectors / colour scale mode; hover shows the value at (z, r).

Usage:
    .venv/Scripts/python.exe scripts/experiments/viz_density_drag_view.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "docs" / "experiments" / "data"
OUT = ROOT / "tests" / "docs" / "experiments" / "density_drag_flowfield_view_2026-11-07.html"
STEM = "density_drag_flowfields_2026-11-07"

NOTES = {
    "ax_pressure": "有密度锚的 Zou-He 压力出口：压降把密度抬成稳定台阶 Δρ≈0.54，"
                   "域质量收敛到 1.30。这是 p=c_s²ρ 的弱可压 LBM 固有行为，不是格式 bug。",
    "ax_conv_off": "无密度锚：出口只盖章宏观 ρ/u、不重建缺失分布 ⇒ 强阻力压低出口速度后"
                   "形成「入口灌 → 出口不排 → ρ 升 → 阻力更大」正反馈。10000 步质量 1→16.14，速度冻结。",
    "ax_conv_on": "开启 basic.outletConvectiveMassConserving：convective 走 "
                  "open_z_missing_pop_bc + 绝对 bc_rho 锚，收敛结果与 outlet_pressure 逐位相同。",
    "ax_dh_on": "darcy-high 三开关（dragSeedCompensation / darcyExactIntegrator / "
                "wallMassProjection）抹平裸 lane 的 β 依赖径向假密度，ρ_min 从 0.79 回到 0.99。",
    "2d_pressure": "2D 同样出现压降密度台阶（实测 0.816 / 解析 0.767）。"
                   "2D 也有 ⇒ 台阶是 LBM 固有，不是 AX 格式缺陷。",
    "ax_lowma": "同步放大 ν_SI 保持 τ 恒定，Ma 降 8× ⇒ Δρ 线性降到 ~0.04。"
                "代价：同样物理时间需要 8× 步数，且工况已被改动。",
    "ax_eqsplit": "eqSplit: pressure 只把动量 carrier 常数化：相对 span 0.541→0.340，"
                  "台阶并未消失。ladder 与 density 臂逐位相同的 pressureEvolution 更是零影响。",
}

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>强 Darcy 阻力 · 流场可视化</title>
<style>
:root{--bg:#0e1116;--panel:#171c24;--line:#2a3240;--fg:#e8edf5;--mut:#93a1b5;
--acc:#4ea1ff;--warn:#ff6b6b;--ok:#43d18a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 "Microsoft YaHei",
"Segoe UI",system-ui,sans-serif;padding:22px}
.wrap{max-width:1240px;margin:0 auto}
h1{font-size:21px;margin:0 0 4px;font-weight:600}
.sub{color:var(--mut);font-size:12.5px;margin-bottom:14px}
.banner{display:flex;gap:9px;flex-wrap:wrap;margin-bottom:14px}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:8px 11px;font-size:12px;flex:1;min-width:230px}
.chip b{display:block;color:var(--acc);font-size:12px;margin-bottom:2px}
.chip.bad b{color:var(--warn)} .chip.good b{color:var(--ok)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;
padding:13px 15px;margin-bottom:12px}
.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
label{font-size:12px;color:var(--mut);display:flex;align-items:center;gap:6px}
select,button{background:#212936;color:var(--fg);border:1px solid var(--line);
border-radius:6px;padding:6px 9px;font:12px "Microsoft YaHei",sans-serif;cursor:pointer}
button:hover,select:hover{border-color:var(--acc)}
input[type=range]{width:260px;accent-color:var(--acc)}
input[type=checkbox]{accent-color:var(--acc)}
.stage{position:relative;background:#0b0e13;border:1px solid var(--line);
border-radius:8px;padding:8px}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated}
#hover{position:absolute;pointer-events:none;background:#000c;color:#fff;
border:1px solid var(--line);border-radius:5px;padding:4px 7px;font-size:11px;
display:none;white-space:nowrap}
.cbar{display:flex;align-items:center;gap:10px;margin-top:9px;font-size:11px;color:var(--mut)}
#cbar{width:230px;height:13px;border-radius:3px;border:1px solid var(--line);image-rendering:auto}
.info{display:grid;grid-template-columns:1.05fr 1fr;gap:12px}
.box{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 15px}
.box h3{margin:0 0 7px;font-size:13px;color:var(--acc);font-weight:600}
#stats{font:12px/1.85 ui-monospace,Consolas,monospace;color:var(--fg);white-space:pre-wrap}
#note{font-size:12.5px;color:var(--fg);margin-top:8px}
#legdesc{font-size:12.5px;color:var(--mut)}
.legend{font-size:11.5px;color:var(--mut);margin-top:5px}
kbd{background:#212936;border:1px solid var(--line);border-radius:4px;padding:1px 5px}
</style></head><body>
<div class="wrap">
<h1>强 Darcy 阻力下的流场 · Dc = 1×10⁹</h1>
<div class="sub">开口通道：速度入口 0.1 m/s → 5 mm 多孔层（虚线之间）→ 出口；
AX 管半径 2 mm / 长 10 mm。横轴 z、纵轴 r（AX 已镜像成完整圆管截面）。
数据来自同一套求解器实跑，格子密度 ρ 的 1.0 即参考密度。</div>
<div class="banner">
 <div class="chip"><b>① 压降台阶是 LBM 固有</b>2D 与 AX 都有；p = c_s²ρ，
 Δρ = 3·β·u_lu·L_lu ≈ 0.54，与解析一致。</div>
 <div class="chip bad"><b>② 「凭空涨很多倍」= 出口缺陷</b>AX outlet_convective OFF
 无密度锚，10000 步质量 1 → 16.14×，速度冻结。</div>
 <div class="chip good"><b>③ 唯一实测有效手段是降 Ma</b>保 τ 降 8× 把
 Δρ 压到 0.04；两条压力格式都消不掉台阶。</div>
</div>
<div class="panel controls">
 <label>工况 <select id="leg"></select></label>
 <label>变量 <select id="var">
   <option value="rho">格子密度 ρ</option>
   <option value="uz">轴向速度 u_z (m/s)</option>
   <option value="speed">速度模 |u| (m/s)</option>
   <option value="solid">固相份额 solid</option>
 </select></label>
 <label>色标 <select id="scale">
   <option value="auto">自动（本帧极值）</option>
   <option value="fixed">固定（ρ 0.90–1.70 / u 0–0.12）</option>
   <option value="log">对数（仅格子密度 ρ 0.9–17）</option>
 </select></label>
 <label><input type="checkbox" id="mirror" checked> 镜像圆管</label>
 <label><input type="checkbox" id="vec"> 速度矢量</label>
 <label>时刻 <input type="range" id="step" min="0" max="4" value="4" step="1">
   <span id="steplab"></span></label>
 <button id="play">▶ 播放</button>
</div>
<div class="panel"><div class="stage"><canvas id="field" width="1200" height="480"></canvas>
 <div id="hover"></div></div>
 <div class="cbar"><canvas id="cbar" width="230" height="13"></canvas>
  <span id="crange"></span></div>
 <div class="legend">灰带 = 多孔层 2.5–7.5 mm；鼠标悬停可读该点 (z, r) 的数值；
 固定色标下超出量程会饱和成亮色（对流出口 OFF 腿正是这种情形）。</div>
</div>
<div class="info">
 <div class="box"><h3>当前工况</h3><div id="legdesc"></div>
  <div id="note"></div></div>
 <div class="box"><h3>该时刻标量读数</h3><div id="stats"></div></div>
</div>
</div>
<script>
const META = __META__;
const INDEX = __INDEX__;
const B64 = "__B64__";
const DX = META.dx * 1000.0;              // mm per cell
const LUT = {
 inferno:[[0,0,4],[40,11,84],[110,22,110],[187,55,84],[249,142,9],[252,255,164]],
 viridis:[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],
 coolwarm:[[5,48,97],[67,147,195],[247,247,247],[214,96,77],[178,24,43]],
 gray:[[24,28,35],[235,240,248]]};
function makeLut(name){const a=LUT[name],o=new Uint8Array(256*3);
 for(let i=0;i<256;i++){const t=i/255*(a.length-1),k=Math.min(a.length-2,Math.floor(t)),f=t-k;
  for(let c=0;c<3;c++)o[i*3+c]=a[k][c]+(a[k+1][c]-a[k][c])*f;}return o;}
const LUTS={inferno:makeLut('inferno'),viridis:makeLut('viridis'),
 coolwarm:makeLut('coolwarm'),gray:makeLut('gray')};
const bin=atob(B64), bytes=new Uint8Array(bin.length);
for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
const F=new Float32Array(bytes.buffer);
function get(leg,step,v){const k=leg+'/'+step+'/'+v,e=INDEX[k];
 return e?F.subarray(e[0],e[0]+e[1]*e[2]):null;}
function getMeta(id){return META.legs.find(x=>x.id===id);}
const el=id=>document.getElementById(id);
const LADDER=META.ladder;
META.legs.forEach((L,i)=>{const o=document.createElement('option');
 o.value=L.id;o.textContent=L.label;el('leg').appendChild(o);});
el('leg').value='ax_pressure';
el('step').max=String(LADDER.length-1);el('step').value=String(LADDER.length-1);
let timer=null, playing=false;
function curStep(){return LADDER[+el('step').value];}
function curLeg(){return el('leg').value;}
function legObj(){return getMeta(curLeg());}

function rawVar(leg,step,v){
 // 'speed' is derived from uz+ur; the npz only stores uz/ur, so the blob
 // lookup key must fall back to 'uz' or this branch would return null.
 const key=(v==='speed')?'uz':v;
 const a=get(leg,step,key); if(!a)return null;
 const L=getMeta(leg), e=INDEX[leg+'/'+step+'/'+key], ns=e[1], nc=e[2];
 let out=new Float32Array(ns*nc), scale=1;
 if(v==='uz')scale=L.u_ref;
 if(v==='speed'){const ur=get(leg,step,'ur');
  for(let i=0;i<out.length;i++)out[i]=Math.hypot(a[i],ur[i])*L.u_ref;
  return {d:out,ns:ns,nc:nc};}
 for(let i=0;i<out.length;i++)out[i]=a[i]*scale;
 return {d:out,ns:ns,nc:nc};}

function buildView(R,leg,mir){
 const ns=R.ns,nc=R.nc, doMirror=(mir&&leg.fmt==='ax');
 const cols=ns, rows=doMirror?2*nc:nc, out=new Float32Array(cols*rows);
 for(let s=0;s<ns;s++)for(let r=0;r<rows;r++){
  let c;
  if(doMirror) c = r<nc ? (nc-1-r) : (r-nc);
  else c=r;
  out[r*cols+s]=R.d[s*nc+c];}
 return {d:out,cols:cols,rows:rows,doMirror:doMirror};}

function range(v,mode,view){
 let lo,hi;
 if(mode==='fixed'){
  if(v==='rho'){lo=0.90;hi=1.70;} else if(v==='solid'){lo=0;hi=1;}
  else {lo=0;hi=0.12;}
 } else {
  lo=Infinity;hi=-Infinity;
  for(let i=0;i<view.d.length;i++){const x=view.d[i];
   if(!Number.isFinite(x))continue; if(x<lo)lo=x;if(x>hi)hi=x;}
  if(!Number.isFinite(lo)){lo=0;hi=1;}
  if(v==='rho'&&mode==='log'){lo=Math.max(lo,0.9);hi=Math.min(Math.max(hi,1.7),17);}
  else if(hi-lo<1e-9){hi=lo+Math.max(1e-6,Math.abs(lo)*0.01);}
  else {const pad=(hi-lo)*0.02;lo-=pad;hi+=pad;}
  if(v==='speed'){lo=Math.max(0,lo);}       // |u| can never be negative
  else if(v==='uz'){lo=Math.min(0,lo);}      // u_z may show backflow
 }
 return {lo:lo,hi:hi,log:(mode==='log'&&v==='rho')};}
function norm(x,r){if(!Number.isFinite(x))return 0;
 if(r.log){const a=Math.log(Math.max(0.9,Math.min(17,x))),
  b=Math.log(0.9),c=Math.log(17);return Math.max(0,Math.min(1,(a-b)/(c-b)));}
 return Math.max(0,Math.min(1,(x-r.lo)/(r.hi-r.lo)));}
function cmap(v){return v==='rho'?'inferno':v==='solid'?'gray':
 v==='coolwarm'?'coolwarm':'viridis';}

const PAD={l:58,r:18,t:14,b:34};
function draw(){
 const leg=legObj(), step=curStep(), v=el('var').value, mode=el('scale').value;
 const R=rawVar(curLeg(),step,v); if(!R)return;
 const view=buildView(R,leg,el('mirror').checked);
 const r=range(v,mode,view), L=LUTS[cmap(v)];
 const cv=el('field'),ctx=cv.getContext('2d');
 const W=cv.width,H=cv.height, pw=W-PAD.l-PAD.r, ph=H-PAD.t-PAD.b;
 ctx.clearRect(0,0,W,H);ctx.fillStyle='#0b0e13';ctx.fillRect(0,0,W,H);
 const off=document.createElement('canvas');off.width=view.cols;off.height=view.rows;
 const octx=off.getContext('2d'),img=octx.createImageData(view.cols,view.rows);
 for(let i=0;i<view.d.length;i++){const t=Math.round(norm(view.d[i],r)*255)*3;
  img.data[i*4]=L[t];img.data[i*4+1]=L[t+1];img.data[i*4+2]=L[t+2];img.data[i*4+3]=255;}
 octx.putImageData(img,0,0);
 ctx.imageSmoothingEnabled=false;
 ctx.drawImage(off,PAD.l,PAD.t,pw,ph);
 // porous slab shading + dashed walls
 const ns=view.cols, half=(leg.fmt==='ax'?R.nc:R.nc/2)*DX;
 const xOf=z=>PAD.l+z/(ns*DX)*pw;
 ctx.fillStyle='rgba(160,170,190,0.10)';
 ctx.fillRect(xOf(META.layer_lo*1000),PAD.t,
   xOf(META.layer_hi*1000)-xOf(META.layer_lo*1000),ph);
 ctx.strokeStyle='rgba(255,255,255,0.7)';ctx.setLineDash([5,4]);ctx.lineWidth=1;
 [META.layer_lo,META.layer_hi].forEach(z=>{const x=xOf(z*1000);
  ctx.beginPath();ctx.moveTo(x,PAD.t);ctx.lineTo(x,PAD.t+ph);ctx.stroke();});
 ctx.setLineDash([]);
 // axes
 ctx.strokeStyle='#3a4658';ctx.lineWidth=1;
 ctx.strokeRect(PAD.l,PAD.t,pw,ph);
 ctx.fillStyle='#93a1b5';ctx.font='11px "Microsoft YaHei",sans-serif';
 ctx.textAlign='center';
 for(let k=0;k<=5;k++){const z=k*2,x=xOf(z);
  ctx.fillText(z.toFixed(0),x,H-13);}
 ctx.fillText('z (mm)',PAD.l+pw/2,H-2);
 ctx.textAlign='right';
 const labels=[-half,0,half];
 labels.forEach((yy,i)=>{const y=PAD.t+ph*i/2;ctx.fillText(yy.toFixed(1),PAD.l-7,y+4);});
 ctx.save();ctx.translate(15,PAD.t+ph/2);ctx.rotate(-Math.PI/2);
 ctx.textAlign='center';ctx.fillText('r (mm)',0,0);ctx.restore();
 // velocity vectors
 if(el('vec').checked){
  const A=get(curLeg(),step,'uz'),B=get(curLeg(),step,'ur');
  if(A&&B){const stride=Math.max(4,Math.round(R.ns/28));
   ctx.strokeStyle='rgba(255,255,255,0.72)';ctx.lineWidth=1;
   // P90 instead of the max: a single inlet corner spike would otherwise
   // shrink every bulk arrow to a dot.
   const sp=Array.from(rawVar(curLeg(),step,'speed').d).sort((a,b)=>a-b);
   const umax=Math.max(0.005,sp[Math.floor(sp.length*0.90)]);
   for(let s=stride;s<R.ns-stride;s+=stride)
    for(let rr=1;rr<(view.doMirror?R.nc*2:R.nc);rr+=Math.max(3,Math.round(R.nc/7))){
     const c=view.doMirror?(rr<R.nc?R.nc-1-rr:rr-R.nc):rr;
     const idx=s*R.nc+c, uz=A[idx]*leg.u_ref, ur=B[idx]*leg.u_ref;
     const flip=view.doMirror&&rr<R.nc?-1:1;
     const x=PAD.l+(s+0.5)/R.ns*pw, y=PAD.t+(rr+0.5)/view.rows*ph;
     const dx=uz/umax*16, dy=-flip*ur/umax*16;
     ctx.beginPath();ctx.moveTo(x-dx/2,y-dy/2);ctx.lineTo(x+dx/2,y+dy/2);ctx.stroke();
     ctx.beginPath();ctx.arc(x+dx/2,y+dy/2,1.4,0,7);ctx.fillStyle='rgba(255,255,255,0.8)';ctx.fill();}
  }}
 drawBar(r,L);
 el('crange').textContent=(r.log?'log  ':'')+fmt(r.lo)+'  →  '+fmt(r.hi)+
   '   ('+(v==='rho'?'格子密度':v==='solid'?'固相份额':'m/s')+')';
 el('steplab').textContent='step '+step+'  /  t='+(step*leg.dt).toFixed(4)+' s';
 updateInfo(leg,step,view,r);
}
function fmt(x){return Math.abs(x)>=100?x.toExponential(2):x.toFixed(3);}
function drawBar(r,L){const c=el('cbar'),x=c.getContext('2d');
 const im=x.createImageData(c.width,c.height);
 for(let i=0;i<c.width;i++){const t=Math.round(i/(c.width-1)*255)*3;
  for(let j=0;j<c.height;j++){const k=(j*c.width+i)*4;
   im.data[k]=L[t];im.data[k+1]=L[t+1];im.data[k+2]=L[t+2];im.data[k+3]=255;}}
 x.putImageData(im,0,0);}
function updateInfo(leg,step,view,r){
 el('legdesc').textContent=leg.label+'  |  '+leg.fmt.toUpperCase()+'  |  '+
  leg.bc+'  |  DT='+leg.dt.toExponential(1)+' s  |  u_ref='+leg.u_ref.toFixed(1)+' m/s';
 const s=leg.samples.find(x=>x.step===step)||leg.samples[leg.samples.length-1];
 el('stats').textContent=
  'step        '+step+'\n'+
  't_phys      '+(step*leg.dt).toFixed(5)+' s\n'+
  'mass        '+s.mass.toFixed(5)+'\n'+
  'rho_min     '+s.rho_min.toFixed(5)+'\n'+
  'rho_max     '+s.rho_max.toFixed(5)+'\n'+
  'rho_span    '+s.rho_span.toFixed(5)+'\n'+
  'u_bulk      '+s.u_bulk.toFixed(6)+' LU\n'+
  'flux        '+s.flux.toFixed(6)+' LU\n'+
  'finite      '+s.finite;
 el('note').innerHTML='<b style="color:#4ea1ff">结论 · </b>'+(NOTES[leg.id]||'');
}
const NOTES=__NOTES__;
// hover
el('field').addEventListener('mousemove',e=>{
 const cv=el('field'),b=cv.getBoundingClientRect();
 const x=(e.clientX-b.left)*cv.width/b.width, y=(e.clientY-b.top)*cv.height/b.height;
 const pw=cv.width-PAD.l-PAD.r,ph=cv.height-PAD.t-PAD.b;
 if(x<PAD.l||x>PAD.l+pw||y<PAD.t||y>PAD.t+ph){el('hover').style.display='none';return;}
 const leg=legObj(),step=curStep(),v=el('var').value;
 const R=rawVar(curLeg(),step,v);if(!R)return;
 const view=buildView(R,leg,el('mirror').checked);
 const s=Math.min(view.cols-1,Math.max(0,Math.floor((x-PAD.l)/pw*view.cols)));
 const rr=Math.min(view.rows-1,Math.max(0,Math.floor((y-PAD.t)/ph*view.rows)));
 const val=view.d[rr*view.cols+s];
 const half=(leg.fmt==='ax'?R.nc:R.nc/2)*DX;
 const z=(s+0.5)*DX, rad=-(half-(rr+0.5)/(view.rows)*2*half);
 el('hover').style.display='block';
 el('hover').style.left=Math.min(e.clientX-b.left+12,b.width-170)+'px';
 el('hover').style.top=(e.clientY-b.top+12)+'px';
 el('hover').textContent='z='+z.toFixed(2)+' mm  r='+rad.toFixed(2)+
  ' mm  |  '+fmt(val)+(v==='rho'?'':v==='solid'?'':' m/s');
});
el('field').addEventListener('mouseleave',()=>el('hover').style.display='none');
['leg','var','scale','mirror','vec','step'].forEach(id=>
 el(id).addEventListener(id==='step'?'input':'change',draw));
el('play').addEventListener('click',()=>{
 if(playing){clearInterval(timer);playing=false;el('play').textContent='▶ 播放';return;}
 playing=true;el('play').textContent='❚❚ 暂停';
 timer=setInterval(()=>{let i=+el('step').value;i=(i+1)%LADDER.length;
  el('step').value=String(i);draw();},700);});
draw();
</script></body></html>
"""


def main() -> None:
    npz = np.load(DATA / (STEM + ".npz"))
    meta = json.loads((DATA / (STEM + ".json")).read_text(encoding="utf-8"))
    buf = bytearray()
    index: dict[str, list[int]] = {}
    for lid in [x["id"] for x in meta["legs"]]:
        for step in meta["ladder"]:
            for var in ("rho", "uz", "ur", "solid"):
                key = "%s/%06d/%s" % (lid, step, var)
                arr = np.ascontiguousarray(npz[key], dtype=np.float32)
                index["%s/%d/%s" % (lid, step, var)] = [
                    len(buf) // 4, arr.shape[0], arr.shape[1]]
                buf += arr.tobytes()
    b64 = base64.b64encode(bytes(buf)).decode("ascii")
    html = (HTML.replace("__META__", json.dumps(meta, ensure_ascii=False))
            .replace("__INDEX__", json.dumps(index, separators=(",", ":")))
            .replace("__NOTES__", json.dumps(NOTES, ensure_ascii=False))
            .replace("__B64__", b64))
    OUT.write_text(html, encoding="utf-8")
    print("saved %s  (%.2f MB, %d arrays)"
          % (OUT.name, len(html.encode("utf-8")) / 1e6, len(index)), flush=True)


if __name__ == "__main__":
    main()
