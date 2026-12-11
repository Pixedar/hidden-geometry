"""Build docs/dense_viewer.html: a self-contained, animated 3-D viewer of the densely sampled worlds.

python -m hg.dense_viewer --data results/dense_view.json --out docs/dense_viewer.html
"""
import argparse, os

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hidden Geometry: dense shapes, layer by layer</title>
<style>
html,body{margin:0;height:100%;background:#0b0d12;color:#d8dde8;font:13px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;touch-action:none;cursor:grab}
#panel{position:absolute;top:12px;left:12px;width:310px;max-height:calc(100vh - 24px);overflow:auto;background:rgba(18,21,29,.88);border:1px solid #262b38;border-radius:10px;padding:12px 14px;backdrop-filter:blur(6px)}
#panel h1{font-size:15px;margin:0 0 6px;color:#fff}
#panel label{display:block;margin:9px 0 3px;color:#9aa3b5;font-size:11px;text-transform:uppercase;letter-spacing:.05em}
select,button,input[type=range]{width:100%;box-sizing:border-box}
select,button{background:#1b2030;color:#e3e7f0;border:1px solid #303750;border-radius:6px;padding:5px 6px;font:inherit}
button{cursor:pointer;width:auto;padding:5px 10px}
.row{display:flex;gap:6px;align-items:center}
.row>*{flex:1}
#stats{margin-top:10px;padding-top:8px;border-top:1px solid #262b38;color:#c7cedd}
#stats b{color:#fff}
.note{color:#8f98ab;font-size:12px;margin-top:8px}
#layerbig{position:absolute;right:18px;bottom:14px;font-size:30px;font-weight:600;color:rgba(255,255,255,.75);text-align:right}
#layerbig small{display:block;font-size:12px;font-weight:400;color:#8f98ab}
#hide{position:absolute;top:12px;right:12px}
</style></head><body>
<canvas id="c"></canvas>
<div id="panel">
<h1>Dense shapes inside the models</h1>
<div class="note" style="margin-top:0"><b>Real recorded activations only</b>, nothing fitted to an ideal shape. Every point is one clip. Its position is the model's internal activity for that clip, projected to 3-D. Colours come from the stimulus, never from the model.</div>
<label>World</label><select id="world"></select>
<label>Stream</label><select id="stream"></select>
<label>Layer</label>
<div class="row"><input id="layer" type="range" min="0" max="1" step="0.001" value="0"></div>
<div class="row" style="margin-top:6px"><button id="play">Play through depth</button><button id="spin">Spin: on</button></div>
<label>Projection</label><select id="emb">
<option value="p123">PCA 1-2-3 (linear, unsmoothed)</option>
<option value="iso">Isomap 3-D (neighbour graph; can tidy irregularities)</option>
<option value="p234">PCA 2-3-4 (linear)</option>
<option value="p124">PCA 1-2-4 (linear)</option></select>
<label>Colour</label><select id="col">
<option value="both">red ball: hue / blue ball: brightness</option>
<option value="t1">red ball direction only</option>
<option value="t2">blue ball direction only</option></select>
<div class="row" style="margin-top:8px"><button id="mesh">Grid lines: on</button><button id="pts">Size: M</button></div>
<div id="stats"></div>
<div class="note">Grid lines join clips that are neighbours in the stimulus (one step in either ball's direction). If the model holds a clean doughnut-like surface, the grid stays smooth and unbroken. <b>Grid-neighbour score</b>: share of each clip's 8 nearest neighbours in the model (50 PCs) that are also stimulus neighbours; 1 = perfect surface, chance ≈ 0.4%.<br><br>Drag to rotate, wheel or pinch to zoom. A 3-D view is a projection of a high-dimensional shape: a flat torus needs 4 dimensions, so no 3-D view can show it without folding.</div>
</div>
<button id="hide">Hide panel</button>
<div id="layerbig"></div>
<script>
const DATA = __DATA__;
const SNAME = {vjepa_enc:'V-JEPA 2 encoder', cos_vis:'Cosmos vision tower (each frame alone)', cos_llm_video:'Cosmos reasoner, the describing side (video tokens)', cos_gen_obs:'Cosmos generator, the simulating side (given frames)', cos_gen_imag:'Cosmos generator, frames it must imagine'};
const WNAME = {torus_dense:'Two balls, 48 × 48 directions (2,304 clips)', direction_dense:'One ball, 360 directions (360 clips)'};
const $ = id => document.getElementById(id);
const cv = $('c'), ctx = cv.getContext('2d');
let W=0,H=0,DPR=1;
function resize(){DPR=Math.min(window.devicePixelRatio||1,2.5);W=innerWidth;H=innerHeight;cv.width=W*DPR;cv.height=H*DPR;ctx.setTransform(DPR,0,0,DPR,0,0);}
addEventListener('resize',resize);resize();

function dec(b64,scale){const bin=atob(b64),n=bin.length/2,out=new Float32Array(n);for(let i=0;i<n;i++){let v=bin.charCodeAt(2*i)|(bin.charCodeAt(2*i+1)<<8);if(v>32767)v-=65536;out[i]=v*scale;}return out;}
const cache={};
function get(w,s){const k=w+'|'+s;if(!cache[k]){const S=DATA[w].streams[s];cache[k]={pca:dec(S.pca,S.pca_scale),iso:dec(S.iso,S.iso_scale)};}return cache[k];}

const st={w:Object.keys(DATA)[0],s:null,pos:0,emb:'p123',col:'both',mesh:true,size:1,spin:true,play:false,yaw:0.6,pitch:0.35,zoom:1};
for(const w of Object.keys(DATA)){const o=document.createElement('option');o.value=w;o.textContent=WNAME[w]||w;$('world').appendChild(o);}
function fillStreams(){const sel=$('stream');sel.innerHTML='';for(const s of Object.keys(DATA[st.w].streams)){const o=document.createElement('option');o.value=s;o.textContent=SNAME[s]||s;sel.appendChild(o);}
  if(!DATA[st.w].streams[st.s])st.s=Object.keys(DATA[st.w].streams)[0];sel.value=st.s;
  const tor=!!DATA[st.w].params.theta1;$('col').disabled=!tor;buildColours();buildEdges();}
let COL=[],EDGES=null;
function hsl(h,s,l){return `hsl(${h.toFixed(1)},${s}%,${l.toFixed(1)}%)`;}
function buildColours(){const P=DATA[st.w].params,n=DATA[st.w].n;COL=new Array(n);
  for(let i=0;i<n;i++){
    if(P.theta1){const a=P.theta1[i]/P.steps,b=P.theta2[i]/P.steps;
      if(st.col==='both')COL[i]=[a*360,78,38+24*(0.5+0.5*Math.cos(2*Math.PI*b))];
      else if(st.col==='t1')COL[i]=[a*360,80,58];else COL[i]=[b*360,80,58];}
    else COL[i]=[P.theta[i],80,58];}}
function buildEdges(){const P=DATA[st.w].params,n=DATA[st.w].n,e=[];
  if(P.theta1){const N=P.steps,idx={};for(let i=0;i<n;i++)idx[P.theta1[i]*N+P.theta2[i]]=i;
    for(let i=0;i<n;i++){const a=P.theta1[i],b=P.theta2[i];e.push(i,idx[((a+1)%N)*N+b],i,idx[a*N+(b+1)%N]);}}
  else{const idx={};for(let i=0;i<n;i++)idx[P.theta[i]]=i;for(let i=0;i<n;i++)e.push(i,idx[(P.theta[i]+1)%360]);}
  EDGES=new Int32Array(e);}

function coords(li){const S=DATA[st.w].streams[st.s],n=DATA[st.w].n,g=get(st.w,st.s),out=new Float32Array(n*3);
  if(st.emb==='iso'){out.set(g.iso.subarray(li*n*3,(li+1)*n*3));return out;}
  const d={p123:[0,1,2],p234:[1,2,3],p124:[0,1,3]}[st.emb],base=li*n*4;
  for(let i=0;i<n;i++)for(let k=0;k<3;k++)out[i*3+k]=g.pca[base+i*4+d[k]];return out;}
function current(){const L=DATA[st.w].streams[st.s].layers.length,x=st.pos*(L-1),a=Math.floor(x),b=Math.min(L-1,a+1);let t=x-a;t=t*t*(3-2*t);
  const A=coords(a),B=coords(b),n=A.length,o=new Float32Array(n);for(let i=0;i<n;i++)o[i]=A[i]*(1-t)+B[i]*t;
  // normalise spread so the shape stays in view
  let r=0;for(let i=0;i<n;i++)r+=o[i]*o[i];r=Math.sqrt(r/(n/3))||1;for(let i=0;i<n;i++)o[i]/=r;
  return {X:o,li:x<0.5*(L-1)*2?Math.round(x):Math.round(x)};}

function draw(){const n=DATA[st.w].n,{X,li}=current(),cy=Math.cos(st.yaw),sy=Math.sin(st.yaw),cp=Math.cos(st.pitch),sp=Math.sin(st.pitch);
  const sx=new Float32Array(n),sY=new Float32Array(n),sz=new Float32Array(n),pw=($('panel').style.display==='none'||W<700)?0:334,f=Math.min(W-pw,H)*0.24*st.zoom,cx0=pw+(W-pw)/2;
  for(let i=0;i<n;i++){const x=X[3*i],y=X[3*i+1],z=X[3*i+2];const x1=cy*x+sy*z,z1=-sy*x+cy*z;const y2=cp*y-sp*z1,z2=sp*y+cp*z1;const p=3.2/(3.2+z2*0.6);
    sx[i]=cx0+x1*f*p;sY[i]=H/2-y2*f*p;sz[i]=z2;}
  ctx.fillStyle='#0b0d12';ctx.fillRect(0,0,W,H);
  if(st.mesh&&EDGES){ctx.lineWidth=DATA[st.w].params.theta1?0.6:1.6;
    for(let k=0;k<EDGES.length;k+=2){const i=EDGES[k],j=EDGES[k+1];const dz=(sz[i]+sz[j])/2;const c=COL[i];
      ctx.strokeStyle=`hsla(${c[0].toFixed(0)},${c[1]}%,${c[2].toFixed(0)}%,${(0.30-0.12*dz).toFixed(3)})`;
      ctx.beginPath();ctx.moveTo(sx[i],sY[i]);ctx.lineTo(sx[j],sY[j]);ctx.stroke();}}
  const ord=Array.from({length:n},(_,i)=>i).sort((a,b)=>sz[b]-sz[a]);
  const base=(DATA[st.w].params.theta1?2.1:3.2)*[0.6,1,1.6][st.size];
  for(const i of ord){const c=COL[i],shade=Math.max(-14,Math.min(14,-sz[i]*9));ctx.fillStyle=hsl(c[0],c[1],c[2]+shade);
    const r=base*(3.2/(3.2+sz[i]*0.6));ctx.beginPath();ctx.arc(sx[i],sY[i],r,0,6.2832);ctx.fill();}
  const S=DATA[st.w].streams[st.s],L=S.layers.length,k=Math.round(st.pos*(L-1)),layer=S.layers[k];
  $('layerbig').innerHTML=`layer ${layer}<small>${SNAME[st.s]||st.s}</small>`;
  const ev=S.ev[k],g=S.grid[k];
  $('stats').innerHTML=`Nearest kept layer: <b>${layer}</b> (of ${S.layers[L-1]})<br>Variance in PC1–4: <b>${ev.map(v=>(100*v).toFixed(1)+'%').join(' · ')}</b><br>Grid-neighbour score: <b>${g.toFixed(2)}</b>`;
}
let last=performance.now();
function loop(t){const dt=Math.min(0.05,(t-last)/1000);last=t;
  if(st.spin&&!drag)st.yaw+=dt*0.25;
  if(st.play){st.pos+=dt*0.07;if(st.pos>1)st.pos=0;$('layer').value=st.pos;}
  draw();requestAnimationFrame(loop);}
let drag=null,pinch=null;
cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};cv.setPointerCapture(e.pointerId);cv.style.cursor='grabbing';});
cv.addEventListener('pointermove',e=>{if(!drag)return;st.yaw+=(e.clientX-drag.x)*0.008;st.pitch=Math.max(-1.5,Math.min(1.5,st.pitch+(e.clientY-drag.y)*0.008));drag={x:e.clientX,y:e.clientY};});
cv.addEventListener('pointerup',()=>{drag=null;cv.style.cursor='grab';});
cv.addEventListener('wheel',e=>{e.preventDefault();st.zoom*=Math.exp(-e.deltaY*0.001);},{passive:false});
cv.addEventListener('touchmove',e=>{if(e.touches.length===2){const d=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);if(pinch)st.zoom*=d/pinch;pinch=d;}},{passive:true});
cv.addEventListener('touchend',()=>{pinch=null;});
$('world').onchange=e=>{st.w=e.target.value;fillStreams();};
$('stream').onchange=e=>{st.s=e.target.value;};
$('layer').oninput=e=>{st.pos=+e.target.value;st.play=false;$('play').textContent='Play through depth';};
$('play').onclick=()=>{st.play=!st.play;$('play').textContent=st.play?'Pause':'Play through depth';};
$('spin').onclick=()=>{st.spin=!st.spin;$('spin').textContent='Spin: '+(st.spin?'on':'off');};
$('emb').onchange=e=>{st.emb=e.target.value;};
$('col').onchange=e=>{st.col=e.target.value;buildColours();};
$('mesh').onclick=()=>{st.mesh=!st.mesh;$('mesh').textContent='Grid lines: '+(st.mesh?'on':'off');};
$('pts').onclick=()=>{st.size=(st.size+1)%3;$('pts').textContent='Size: '+['S','M','L'][st.size];};
$('hide').onclick=()=>{const p=$('panel');const h=p.style.display!=='none';p.style.display=h?'none':'block';$('hide').textContent=h?'Show panel':'Hide panel';};
fillStreams();
// start at the stream's best grid score
(function(){const S=DATA[st.w].streams[st.s];let b=0;S.grid.forEach((g,i)=>{if(g>S.grid[b])b=i;});st.pos=b/(S.layers.length-1);$('layer').value=st.pos;})();
requestAnimationFrame(loop);
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='results/dense_view.json')
    ap.add_argument('--out', default='docs/dense_viewer.html')
    a = ap.parse_args()
    html = HTML.replace('__DATA__', open(a.data).read())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, 'w', encoding='utf-8').write(html)
    print('wrote', a.out, round(os.path.getsize(a.out) / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()
