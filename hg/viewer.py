"""Build docs/viewer.html: a dependency-free 3-D viewer of the recorded geometry.

    python -m hg.viewer --res results --out docs/viewer.html
"""
import argparse
import json

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hidden Geometry Viewer</title>
<style>
:root{--bg:#f7f6f2;--fg:#1d1d1f;--muted:#6b6b70;--card:#ffffff;--line:#d9d7d0;--accent:#3b6fb6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121214;--fg:#ececef;--muted:#9a9aa2;--card:#1c1c20;--line:#33333a;--accent:#7fa7e8}}
:root[data-theme="dark"]{--bg:#121214;--fg:#ececef;--muted:#9a9aa2;--card:#1c1c20;--line:#33333a;--accent:#7fa7e8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:26px;margin:0 0 4px;font-weight:650;letter-spacing:-.01em}p.lead{color:var(--muted);margin:0 0 18px;max-width:760px}
.controls{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin-bottom:12px}
label{font-size:13px;color:var(--muted)}select,input[type=range]{font:inherit;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:4px 8px}
input[type=range]{padding:0;width:260px;accent-color:var(--accent)}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 280px;gap:16px}
@media (max-width:820px){.wrap{grid-template-columns:1fr}input[type=range]{width:100%}}
canvas{width:100%;aspect-ratio:1/1;max-height:640px;background:var(--card);border:1px solid var(--line);border-radius:14px;touch-action:none;cursor:grab}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;font-size:14px}
.card h2{font-size:14px;margin:0 0 8px}.row{display:flex;justify-content:space-between;border-bottom:1px solid var(--line);padding:4px 0}
.row span:last-child{font-variant-numeric:tabular-nums;font-weight:600}.note{color:var(--muted);font-size:12.5px;margin-top:10px}
.wheel{height:10px;border-radius:5px;background:linear-gradient(90deg,hsl(0 80% 55%),hsl(60 80% 55%),hsl(120 80% 45%),hsl(180 80% 45%),hsl(240 80% 60%),hsl(300 80% 55%),hsl(360 80% 55%));margin:6px 0 2px}
</style></head><body><main>
<h1>Hidden Geometry Viewer</h1>
<p class="lead">Each point is a model's mean activity for one physical situation, projected onto its first three principal components at the chosen layer. Colour is the true direction of motion. Drag to rotate.</p>
<div class="controls">
 <label>World <select id="world"><option value="direction">One ball, 24 directions</option><option value="torus">Two balls, 16 × 16 directions</option></select></label>
 <label>Model stream <select id="stream"></select></label>
 <label id="colorby" hidden>Colour by <select id="cb"><option value="1">red ball θ₁</option><option value="2">blue ball θ₂</option></select></label>
 <label>Layer <input id="layer" type="range" min="0" max="0" value="0"> <b id="lv"></b></label>
</div>
<div class="wrap"><canvas id="c" width="900" height="900"></canvas>
<div class="card"><h2 id="mt">Layer measurements</h2><div id="metrics"></div>
<div class="wheel"></div><div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted)"><span>0°</span><span>90°</span><span>180°</span><span>270°</span><span>360°</span></div>
<p class="note">Direction R² is measured on a background the probe never saw. Harmonic k1 is the share of the loop that turns once per full circle of motion. k2 is the share that turns twice, which treats opposite motions as one. Torus probes are tested on directions of the other ball they never saw.</p></div></div>
</main>
<script>
const V=__VIEWER__, M=__METRICS__, NAMES=__NAMES__;
const $=id=>document.getElementById(id), cv=$('c'), ctx=cv.getContext('2d');
let rx=-0.5, ry=0.6, drag=null, auto=true;
function streams(){return Object.keys(V[$('world').value])}
function fill(){const s=$('stream'),cur=s.value;s.innerHTML='';for(const k of streams()){const o=document.createElement('option');o.value=k;o.textContent=NAMES[k]||k;s.appendChild(o)}
 if(streams().includes(cur))s.value=cur; else s.value=streams().includes('cos_gen_obs')?'cos_gen_obs':streams()[0]; setL(true)}
function setL(reset){const L=V[$('world').value][$('stream').value].length,r=$('layer');r.max=L-1;if(reset)r.value=Math.round((L-1)*0.6);$('lv').textContent=r.value+' / '+(L-1);$('colorby').hidden=$('world').value!=='torus';info();draw()}
function info(){const w=$('world').value,k=$('stream').value,l=+$('layer').value,d=(M[w]&&M[w][k]||[])[l];const rows=[];
 if(d){if(w==='direction'){rows.push(['Direction R²',d.dir_r2],['Axis R² (orientation)',d.axis_r2],['Mean angle error',d.dir_err.toFixed(1)+'°'],['Harmonic k1',d.harmonics[0]],['Harmonic k2',d.harmonics[1]],['Background accuracy',d.bg_acc],['Intrinsic dimension',d.id])}
 else{rows.push(['Red ball θ₁ R²',d.t1_r2],['Blue ball θ₂ R²',d.t2_r2],['Factorised share',d.separable],['Intrinsic dimension',d.id])}}
 $('metrics').innerHTML=rows.map(([a,b])=>`<div class="row"><span>${a}</span><span>${typeof b==='number'?b.toFixed(2):b}</span></div>`).join('')}
function draw(){const w=$('world').value,k=$('stream').value,l=+$('layer').value,P=V[w][k][l];const W=cv.width,H=cv.height;ctx.clearRect(0,0,W,H);
 const cs=getComputedStyle(document.documentElement),line=cs.getPropertyValue('--line'),mut=cs.getPropertyValue('--muted');
 const cx=Math.cos(rx),sx=Math.sin(rx),cy=Math.cos(ry),sy=Math.sin(ry);
 const pr=P.map((p,i)=>{let [x,y,z]=p;let x1=x*cy+z*sy,z1=-x*sy+z*cy;let y1=y*cx-z1*sx,z2=y*sx+z1*cx;const f=2.6/(3.4+z2);return {i,X:W/2+x1*f*W*0.36,Y:H/2-y1*f*H*0.36,z:z2}});
 // axes gizmo
 ctx.strokeStyle=line;ctx.lineWidth=1;ctx.strokeRect(1,1,W-2,H-2);
 const n=P.length;
 if(w==='direction'){ctx.lineWidth=2.2;for(let i=0;i<n;i++){const a=pr[i],b=pr[(i+1)%n];ctx.strokeStyle=`hsla(${(i+0.5)/n*360},70%,55%,.55)`;ctx.beginPath();ctx.moveTo(a.X,a.Y);ctx.lineTo(b.X,b.Y);ctx.stroke()}}
 const order=[...pr].sort((a,b)=>b.z-a.z);const t=+$('cb').value;
 for(const q of order){let h;if(w==='direction')h=q.i/n*360;else{const i1=Math.floor(q.i/16),i2=q.i%16;h=(t===1?i1:i2)/16*360}
  const r=w==='direction'?9:5.5;ctx.beginPath();ctx.arc(q.X,q.Y,r*(1.15-q.z*0.25),0,6.283);ctx.fillStyle=`hsl(${h},75%,52%)`;ctx.fill();ctx.strokeStyle='rgba(0,0,0,.25)';ctx.lineWidth=1;ctx.stroke()}
 ctx.fillStyle=mut;ctx.font='22px system-ui';ctx.fillText((NAMES[k]||k)+' · layer '+l,22,38)}
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];auto=false;cv.setPointerCapture(e.pointerId)});
cv.addEventListener('pointermove',e=>{if(!drag)return;ry+=(e.clientX-drag[0])*0.01;rx+=(e.clientY-drag[1])*0.01;drag=[e.clientX,e.clientY];draw()});
cv.addEventListener('pointerup',()=>drag=null);
$('world').onchange=fill;$('stream').onchange=()=>setL(false);$('layer').oninput=()=>setL(false);$('cb').onchange=draw;
(function spin(){if(auto){ry+=0.004;draw()}requestAnimationFrame(spin)})();
fill();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results')
    ap.add_argument('--out', default='docs/viewer.html')
    a = ap.parse_args()
    v = json.load(open(f'{a.res}/viewer.json'))
    v = {w: v[w] for w in ('direction', 'torus') if w in v}
    m = json.load(open(f'{a.res}/metrics.json'))
    keep = {'direction': ('dir_r2', 'axis_r2', 'dir_err', 'harmonics', 'bg_acc', 'id'),
            'torus': ('t1_r2', 't2_r2', 'separable', 'id')}
    mm = {w: {k: [{f: d[f] for f in keep[w]} for d in m[w][k]] for k in v[w]} for w in v}
    html = (TEMPLATE.replace('__VIEWER__', json.dumps(v, separators=(',', ':')))
            .replace('__METRICS__', json.dumps(mm, separators=(',', ':')))
            .replace('__NAMES__', json.dumps(m['streams'])))
    open(a.out, 'w', encoding='utf-8').write(html)
    print('wrote', a.out, f'{len(html) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
