#!/usr/bin/env python3
"""Animated network view of LoRA versions, as one self-contained web page.

    python neural_view.py runs/v1 [runs/v2 ...] --out network.html

Every dot is one trained part of the model, sized by how much it changed.
Every wave joins a part that writes a signal to a later part that reads it. Its
height is |change of reader x change of writer|: how strongly one change feeds
the other. tune.py makes this page by itself, with test scores added.
"""
import argparse
import json
import re
from pathlib import Path

import torch

LAYER = re.compile(r"\.(?:layers|h|blocks|block)\.(\d+)\.(.+)$")
WRITERS = {"o_proj", "out_proj", "down_proj", "c_proj", "dense_4h_to_h", "fc2", "w2", "wo", "fc_out"}
ATTENTION = re.compile(r"attn|attention|q_proj|k_proj|v_proj|o_proj")


def measure(adapters, keep=400):
    """Size of every node and strength of the strongest links, for each version."""
    keys = {}
    for k in sorted(set().union(*adapters)):
        m = LAYER.search(k)
        if m and not re.search(r"\.\d+\.", "." + m.group(2) + "."):  # one node per part, no MoE experts
            keys[k] = (int(m.group(1)), m.group(2))
    parts = sorted({p for _, p in keys.values()},
                   key=lambda p: (not ATTENTION.search(p), p.split(".")[-1] in WRITERS, p))
    order = sorted(keys, key=lambda k: (keys[k][0], parts.index(keys[k][1])))
    writes = lambda k: keys[k][1].split(".")[-1] in WRITERS
    stage = lambda k: 2 * keys[k][0] + (0 if ATTENTION.search(keys[k][1]) else 1)

    size, links = [], []
    for ad in adapters:
        ra, rb = {}, {}
        for k in order:
            if k in ad:
                a, b = ad[k]
                ra[k], rb[k] = torch.linalg.qr(a.T)[1].T, torch.linalg.qr(b)[1]
        size.append([float((rb[k] @ ra[k]).norm()) if k in ad else 0.0 for k in order])
        found = {}
        for i, w in enumerate(order):
            if w not in ad:
                continue
            for j, r in enumerate(order):
                if r not in ad or writes(r) == writes(w) or ad[w][1].shape[0] != ad[r][0].shape[1]:
                    continue
                inside = stage(w) == stage(r) and writes(r) and not ATTENTION.search(keys[r][1])
                if (writes(w) and stage(r) > stage(w)) or inside:
                    found[i, j] = float((rb[r] @ (ad[r][0] @ ad[w][1]) @ ra[w]).norm())
        links.append(found)
    every = sorted(set().union(*links), key=lambda e: -max(f.get(e, 0) for f in links))[:keep]
    num = lambda x: float(f"{x:.3g}")
    return {"parts": parts, "attention": [bool(ATTENTION.search(p)) for p in parts],
            "nodes": [[keys[k][0], parts.index(keys[k][1])] for k in order],
            "size": [[num(x) for x in s] for s in size],
            "links": [[i, j] + [num(f.get((i, j), 0)) for f in links] for i, j in every]}


CSS = """
.net{--ground:#0a2a30;--ink:#f3f7f6;--soft:#a9c4c4;--attn:#ff7a59;--mlp:#8fd8d2;background:var(--ground);color:var(--ink)}
.net canvas{display:block;width:100%;height:clamp(430px,66vh,680px);touch-action:pan-y;cursor:crosshair}
.net .bar{display:flex;flex-wrap:wrap;gap:12px 22px;align-items:center}
.net button,.net select{font:inherit;color:var(--ink);background:#123a41;border:1px solid #3b636a;border-radius:6px;min-height:44px;padding:0 16px}
.net button{background:var(--ink);color:#0a2a30;border:0;font-weight:600;min-width:88px;cursor:pointer}
.net select option{background:#123a41;color:#fff}
.net label{display:flex;align-items:center;gap:10px;color:var(--soft);font-size:15px}
.net input[type=range]{accent-color:var(--attn);height:44px;width:min(210px,42vw)}
.net :focus-visible{outline:3px solid #fff;outline-offset:2px}
.net .now{display:flex;flex-wrap:wrap;gap:4px 34px;align-items:baseline;margin:10px 0 0}
.net .now b{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}
.net .now span{color:var(--soft);font-size:15px}
.net .say{min-height:3.1em;margin:0;color:var(--soft);font-size:15px;max-width:75ch}
.net .say strong{color:var(--ink)}
"""

HTML = """
<div class="bar">
<button id="play" type="button">Pause</button>
<label for="run">Run <select id="run"></select></label>
<label for="ver">Training progress <input id="ver" type="range" min="0" step="1"></label>
<label for="top">Waves shown <input id="top" type="range" min="10" step="10"></label>
</div>
<div class="now" id="now" aria-live="off"></div>
<canvas id="web" role="img" aria-label="Network of model layers. Dots are trained parts, sized by how much they changed. Waves show which changes feed later parts."></canvas>
<p class="say" id="say"></p>
"""

JS = r"""
{
const D=window.NET,$=i=>document.getElementById(i),cv=$('web'),g=cv.getContext('2d');
const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
const V=D.versions,N=D.nodes,L=D.links,layers=[...new Set(N.map(n=>n[0]))].sort((a,b)=>a-b);
const runs=[...new Set(V.map(v=>v.run))],of=r=>V.map((v,i)=>i).filter(i=>V[i].run===r);
// scale to a typical strong version, so one runaway run does not make the rest look empty
const typical=a=>{const b=[...a].sort((x,y)=>x-y);return Math.max(b[Math.floor((b.length-1)*.6)],1e-9)};
const maxS=typical(D.size.map(v=>Math.max(...v))),maxL=typical(V.map((v,i)=>Math.max(0,...L.map(l=>l[2+i]))));
const A='255,122,89',M='143,216,210',col=n=>D.attention[N[n][1]]?A:M;
const nice=p=>p.replace(/^(self_attn|attn|attention|mlp|feed_forward)\./,'').replace(/_proj$/,'');
const long={q:'query',k:'key',v:'value',o:'attention output',up:'feed-forward in',gate:'feed-forward gate',down:'feed-forward out'};
const name=n=>`layer ${N[n][0]} ${long[nice(D.parts[N[n][1]])]||nice(D.parts[N[n][1]])}`;
let cur=Math.max(0,V.findIndex(v=>v.winner)),playing=!still,hover=-1,P=[],W=0,H=0,tall=false,held=0,t0=0,phase=0;
const s=D.size[0].map(()=>0),e=L.map(()=>0);
$('run').innerHTML=runs.map((r,i)=>`<option value="${i}"></option>`).join('');
[...$('run').options].forEach((o,i)=>o.textContent=runs[i]+(V.some(v=>v.winner&&v.run===runs[i])?' (winner)':''));
$('top').max=Math.max(10,Math.min(400,Math.ceil(L.length/10)*10));$('top').value=Math.min(90,$('top').max);
const cell=(b,x)=>{const d=document.createElement('div'),q=document.createElement('b'),z=document.createElement('span');q.textContent=b;z.textContent=' '+x;d.append(q,z);return d};
function show(i){cur=i;const v=V[i],ids=of(v.run);$('run').value=runs.indexOf(v.run);$('ver').max=ids.length-1;$('ver').value=ids.indexOf(i);
 const total=Math.sqrt(D.size[i].reduce((a,x)=>a+x*x,0)),c=[cell(v.name,v.winner?'winner':'')];
 if(v.task!=null)c.push(cell(v.task.toFixed(0),'task score'+(D.baseTask!=null?` (base ${D.baseTask.toFixed(0)})`:'')));
 if(v.kept!=null)c.push(cell(v.kept+'%','general ability kept'));
 c.push(cell(total.toFixed(1),'total weight change'));$('now').replaceChildren(...c);tell()}
function tell(){const p=$('say');p.replaceChildren();const st=document.createElement('strong');
 if(hover<0){let b=0;D.size[cur].forEach((x,i)=>{if(x>D.size[cur][b])b=i});st.textContent='Biggest change: '+name(b)+'. ';p.append(st,'Bigger dots changed more. Taller waves mean one change feeds more strongly into a later part. Point at or tap a dot to follow its links.');return}
 const near=L.map((l,i)=>[l,l[2+cur]]).filter(([l])=>l[0]===hover||l[1]===hover).sort((a,b)=>b[1]-a[1]).slice(0,3).filter(x=>x[1]>0);
 st.textContent=name(hover)[0].toUpperCase()+name(hover).slice(1)+'. ';p.append(st,`Changed by ${D.size[cur][hover].toFixed(2)}. `+(near.length?'Strongest links: '+near.map(([l,x])=>(l[0]===hover?'feeds ':'fed by ')+name(l[0]===hover?l[1]:l[0])).join('; ')+'.':'No strong links.'))}
function fit(){const r=cv.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1);W=r.width;H=r.height;cv.width=W*d;cv.height=H*d;g.setTransform(d,0,0,d,0,0);tall=W<560;
 const a=layers.length,b=D.parts.length,pad=tall?[34,20,44,26]:[96,40,30,52];
 P=N.map(([l,p])=>{const u=a>1?layers.indexOf(l)/(a-1):.5,w=b>1?p/(b-1):.5,bow=Math.sin(u*Math.PI*2.2+p*1.7)*(tall?5:9);
  return tall?[pad[0]+w*(W-pad[0]-pad[1])+bow,pad[2]+u*(H-pad[2]-pad[3])]:[pad[0]+u*(W-pad[0]-pad[1]),pad[2]+w*(H-pad[2]-pad[3])+bow]})}
function wave(i,hot,front){const l=L[i],a=P[l[0]],b=P[l[1]],k=Math.min(1.6,Math.sqrt(e[i]/maxL));if(k<.03)return;
 const same=N[l[0]][0]===N[l[1]][0],dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy)||1,nx=-dy/len,ny=dx/len,arc=same?26:Math.min(60,len*.14)*(l[0]%2?1:-1);
 const turns=Math.max(1.5,Math.min(9,len/75)),seg=Math.ceil(turns*14),amp=1+k*9,mid=(layers.indexOf(N[l[0]][0])+layers.indexOf(N[l[1]][0]))/2;
 const lit=Math.exp(-((mid-front)**2)*.55);g.beginPath();
 for(let j=0;j<=seg;j++){const u=j/seg,env=Math.sin(u*Math.PI),y=arc*env*4*.25+Math.sin(u*turns*6.283-phase*3+i)*amp*env,x0=a[0]+dx*u+nx*y,y0=a[1]+dy*u+ny*y;j?g.lineTo(x0,y0):g.moveTo(x0,y0)}
 const al=hot===false?.05:Math.min(1,.16+k*.5+lit*k*.6+(hot?.4:0));g.strokeStyle=`rgba(${col(l[0])},${al})`;g.lineWidth=.6+k*2.1+(hot?.6:0);g.stroke()}
function draw(){g.clearRect(0,0,W,H);const front=still?-9:((phase*.55)%1.25)*(layers.length+1)-1,n=+$('top').value;
 const rank=L.map((l,i)=>i).sort((a,b)=>e[a]-e[b]).slice(-n);
 for(const i of rank){const on=hover<0?null:L[i][0]===hover||L[i][1]===hover;if(on!==true)wave(i,on,front)}
 if(hover>=0)L.forEach((l,i)=>{if(l[0]===hover||l[1]===hover)wave(i,true,front)});
 const R=tall?13:Math.min(20,Math.max(7,(W-120)/layers.length*.3));
 N.forEach((q,i)=>{const [x,y]=P[i],r=2+R*Math.min(1.5,Math.sqrt(s[i]/maxS)),lit=Math.exp(-((layers.indexOf(q[0])-front)**2)*.9);
  g.fillStyle=`rgba(${col(i)},${.1+.25*lit})`;g.beginPath();g.arc(x,y,r+4+6*lit,0,7);g.fill();
  g.fillStyle=`rgb(${col(i)})`;g.beginPath();g.arc(x,y,r,0,7);g.fill();
  if(i===hover){g.strokeStyle='#fff';g.lineWidth=2.5;g.beginPath();g.arc(x,y,r+4,0,7);g.stroke()}});
 g.fillStyle='#a9c4c4';g.font='14px '+getComputedStyle(cv).fontFamily;g.textBaseline='middle';
 const step=Math.ceil(layers.length/(tall?16:Math.max(4,W/60|0)));
 layers.forEach((l,i)=>{if(i%step)return;const u=layers.length>1?i/(layers.length-1):.5;
  if(tall){g.textAlign='left';g.fillText(l,6,44+u*(H-70))}else{g.textAlign='center';g.fillText(i?l:'layer '+l,96+u*(W-136),H-12)}});
 D.parts.forEach((p,i)=>{const u=D.parts.length>1?i/(D.parts.length-1):.5;g.fillStyle=`rgb(${D.attention[i]?A:M})`;
  if(tall){g.textAlign='center';g.fillText(nice(p),34+u*(W-54),14)}else{g.textAlign='left';g.fillText({q:'query',k:'key',v:'value',o:'output',up:'up',gate:'gate',down:'down'}[nice(p)]||nice(p),6,30+u*(H-82))}})}
let last=0;function tick(t){const dt=Math.min(.05,(t-last)/1000||0);last=t;const f=still?1:1-Math.exp(-dt*4);
 s.forEach((x,i)=>s[i]+=(D.size[cur][i]-x)*f);e.forEach((x,i)=>e[i]+=(L[i][2+cur]-x)*f);
 if(!still)phase+=dt*(playing?1:.35);
 if(playing&&t>held&&t-t0>3200){t0=t;show((cur+1)%V.length)}
 draw();if(!still)requestAnimationFrame(tick)}
const again=()=>{if(still){tick(0)}};
const hold=()=>{playing=false;$('play').textContent='Play'};
$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play';t0=last;again()};
$('run').onchange=x=>{hold();const ids=of(runs[x.target.value]);show(ids[ids.length-1]);again()};
$('ver').oninput=x=>{hold();show(of(V[cur].run)[x.target.value]);again()};$('top').oninput=again;
const pick=x=>{const r=cv.getBoundingClientRect(),mx=x.clientX-r.left,my=x.clientY-r.top;let b=-1,d=24;P.forEach((p,i)=>{const q=Math.hypot(p[0]-mx,p[1]-my);if(q<d){d=q;b=i}});if(b!==hover){hover=b;tell();again()}};
cv.onpointermove=pick;cv.onpointerdown=pick;cv.onpointerleave=x=>{if(x.pointerType==='mouse'){hover=-1;tell();again()}};
const ro=new ResizeObserver(()=>{fit();again()});ro.observe(cv);
if(still)$('play').hidden=true;held=5000;show(cur);fit();requestAnimationFrame(tick);
}
"""


def payload(versions, adapters, extra=None):
    data = {**measure(adapters), "versions": versions, **(extra or {})}
    return json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")


def write(path, versions, adapters, extra=None):
    Path(path).write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Network view</title>
<style>*{{box-sizing:border-box}}body{{margin:0;font:16px/1.5 system-ui,sans-serif;background:#0a2a30}}
.net{{padding:20px max(3vw,16px);min-height:100vh}}h1{{font-size:26px;margin:0 0 12px}}{CSS}</style></head>
<body><main class="net"><h1>How the changes connect</h1>{HTML}</main>
<script>window.NET={payload(versions, adapters, extra)}</script><script>{JS}</script></body></html>""",
                          encoding="utf-8")


if __name__ == "__main__":
    from track_versions import find_versions, load_adapter
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("versions", nargs="+")
    p.add_argument("--out", default="network.html")
    a = p.parse_args()
    folders, names, _ = find_versions(a.versions)
    write(a.out, [{"name": n, "run": f.parent.name} for f, n in zip(folders, names)],
          [load_adapter(f) for f in folders])
    print("Open", a.out, "in a browser")
