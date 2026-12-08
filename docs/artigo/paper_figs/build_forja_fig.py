"""Full-width paper figure of the Forja environment (new recipe book).

(a) a real snapshot: the HKNP agent on a 13x13 map with N = 12 points, at the moment it finds its
    first plan (after exploring by counts); unknown points shown as '?', the route it plans dashed.
(b) the two levels (same drawing as before).
(c) the recipe book, one row per goal item, alternatives side by side.

Usage: python docs/artigo/paper_figs/build_forja_fig.py  ->  forja_fig.html
       node docs/artigo/paper_figs/render_forja_fig.js   ->  fig_forja.pdf / fig_forja.png
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
from forja.clean.planners import hknp                       # noqa: E402
from forja.clean.world import (MOVES, Model, Params, Sim, generate, move, points, workshop)  # noqa: E402

# ------------------------------------------------------------------ (a) a real snapshot
P = Params(size=13, n_points=12)


def snapshot():
    for s in range(200):
        for g in ("stone_pickaxe", "lantern", "iron_pickaxe"):
            content = generate(P, s, g)
            if len(set(content) - {None}) < 4:
                continue
            sim, M, rng = Sim(P, content), Model(P), random.Random(s)
            dom, tried, trail = M.initial(sim.observe()), {}, [sim.x]
            for _ in range(3000):
                x = M.cid(sim.x)
                r = hknp(M, x, sim.inv, dom, g)
                if r.actions:
                    break
                a = min(MOVES, key=lambda m: (tried.get((x, m), 0), rng.random()))
                tried[(x, a)] = tried.get((x, a), 0) + 1
                dom = M.update(dom, sim.step(a))
                trail.append(sim.x)
            known = [M.known_content(dom, p) is not None for p in range(M.n)]
            if sum(known) >= 5 and known.count(False) >= 4 and len(r.actions) >= 14 and len(trail) > 20:
                path, cur = [], sim.x                           # cells of the planned route
                for a in r.actions:
                    if a in MOVES:
                        cur = move(P, cur, a)
                    path.append(list(cur))
                return dict(seed=s, goal=g, steps=len(trail) - 1, agent=list(sim.x), trail=[list(t) for t in trail],
                            points=[dict(pos=list(q), content=content[p] if known[p] else "?")
                                    for p, q in enumerate(points(P))],
                            workshop=list(workshop(P)), route=[list(sim.x)] + path, size=P.size, radius=P.radius)
    raise SystemExit("no snapshot found")


snap = snapshot()

# ------------------------------------------------------------------ (b) the two levels (old drawing)
S = "/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/"
src = open(S + "forja_illus2.py").read()
body = src.split("svg = ''.join(o)")[0].split("# callouts")[0] + "A('</svg>')\n"
body = body.replace('viewBox="0 0 1000 560"', 'viewBox="40 34 740 516"')
body = body.replace('<circle cx="{x}" cy="{y}" r="11" fill="var(--fg)"/><text x="{x}" y="{y+4}" class="bn">{n}</text>',
                    '<circle cx="{x}" cy="{y}" r="15" fill="var(--fg)"/><text x="{x}" y="{y+6.5}" class="bn">{n}</text>')
g = {}
exec(body, g)
svg_b = "".join(g["o"])
import re                                                    # no numbered badges (1, 2, 3)
svg_b = re.sub(r'<circle cx="[^"]*" cy="[^"]*" r="15" fill="var\(--fg\)"/><text [^>]*class="bn">\d</text>', "", svg_b)

T = os.path.join(ROOT, "forja", "base", "viz", "template.html")
tpl = open(T).read()
root = tpl[tpl.index(":root{") + 6: tpl.index("}", tpl.index(":root{"))]
icons = tpl[tpl.index("const ICON = {"): tpl.index("\n};\nfunction drawCell") + 4]

html = r'''<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@700&display=swap">
<style>
:root{''' + root + r''';
 --surface:#fff; --fg:#17202b; --muted:#5d6877; --line:#c9d0d9; --soft:#eef1f5; --hi:#2a5bd7; --hi-soft:#eef3fd; --lo:#0f8a8c; --obs:#7a55c9;
 --route:#d27a1f; --route-soft:#fbe6d2; --bad:#b4372b; --fogc:#cdd3da; --groundc:#eef5e6; --gridc:#dde8d2; --rockc:#98a1ab; --crate-dk:#9a6b37}
@page{size:7in 2.5in;margin:0}
html,body{margin:0;background:#fff}
body{width:7in;height:2.5in;font-family:Inter,Helvetica,Arial,sans-serif;color:#17202b;overflow:hidden}
.row{display:flex;gap:.1in;align-items:flex-start;justify-content:center;padding:.03in 0 0}
.panel{position:relative;padding-top:.12in}
.tagp{position:absolute;left:0;top:0;font:700 7pt Inter,sans-serif;line-height:1}
.a svg{height:1.92in;width:1.92in;display:block}
.b svg{height:1.92in;width:auto;display:block}
.c svg{height:1.92in;width:auto;display:block}
svg text{font-family:Inter,Helvetica,Arial,sans-serif}
.pl{font:700 24px 'JetBrains Mono',monospace;letter-spacing:.08em}
.qm{font:700 22px Inter,sans-serif;fill:var(--crate-dk);text-anchor:middle}
.bn{font:700 18px Inter,sans-serif;fill:var(--surface);text-anchor:middle}
.legend{display:flex;flex-wrap:wrap;justify-content:center;gap:3px 8px;margin:.07in .05in 0;font-size:5.9pt;line-height:1}
.legend span{display:inline-flex;align-items:center;gap:2px;white-space:nowrap}
.legend canvas{width:11px;height:11px}
.legend .sep{width:100%;height:2px}
</style></head><body>
<div class="row">
 <div class="panel a"><div class="tagp">(a)</div><svg id="map" viewBox="0 0 390 390"></svg></div>
 <div class="panel b"><div class="tagp">(b)</div>''' + svg_b + r'''</div>
 <div class="panel c"><div class="tagp">(c)</div><svg id="book" viewBox="0 0 330 330"></svg></div>
</div>
<div class="legend" id="legend"></div>
<script>
const SNAP = ''' + json.dumps(snap) + r''';
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function rr(ctx,x,y,w,h,r){ ctx.beginPath(); ctx.roundRect(x,y,w,h,r); }
''' + icons + r'''
const url=k=>{ const c=document.createElement('canvas'); c.width=c.height=192; const x=c.getContext('2d'); ICON[k](x,96,100,168); return c.toDataURL(); };
const NAMES={wood:'wood',stone:'stone',iron:'iron',fiber:'fiber',plank:'plank',rope:'rope',ingot:'ingot',
 stone_pickaxe:'stone pickaxe',iron_pickaxe:'iron pickaxe',furnace:'furnace',ladder:'ladder',lantern:'lantern'};

// ---- (a) map
(function(){
  const C=30, n=SNAP.size, s=document.getElementById('map'); let o='';
  o+=`<rect x="0" y="0" width="${n*C}" height="${n*C}" fill="${css('--groundc')}"/>`;
  for(let i=0;i<=n;i++){ o+=`<line x1="0" y1="${i*C}" x2="${n*C}" y2="${i*C}" stroke="${css('--gridc')}" stroke-width="1"/><line x1="${i*C}" y1="0" x2="${i*C}" y2="${n*C}" stroke="${css('--gridc')}" stroke-width="1"/>`; }
  const seen=new Set(); SNAP.trail.forEach(([i,j])=>{ const k=i+','+j; if(!seen.has(k)){ seen.add(k); o+=`<circle cx="${j*C+C/2}" cy="${i*C+C/2}" r="2.6" fill="${css('--muted')}" fill-opacity=".45"/>`; } });
  const [ai,aj]=SNAP.agent, r=SNAP.radius;
  o+=`<rect x="${(aj-r)*C}" y="${(ai-r)*C}" width="${(2*r+1)*C}" height="${(2*r+1)*C}" rx="6" fill="${css('--lo')}" fill-opacity=".07" stroke="${css('--lo')}" stroke-width="2.2" stroke-dasharray="6 3"/>`;
  const [wi,wj]=SNAP.workshop;
  o+=`<rect x="${wj*C+2}" y="${wi*C+2}" width="${C-4}" height="${C-4}" rx="6" fill="${css('--route-soft')}" stroke="${css('--route')}" stroke-width="1.6"/><image href="${url('workshop')}" x="${wj*C+3}" y="${wi*C+3}" width="${C-6}" height="${C-6}"/>`;
  const pts=SNAP.route.map(([i,j])=>`${j*C+C/2},${i*C+C/2}`).join(' ');
  o+=`<polyline points="${pts}" fill="none" stroke="${css('--route')}" stroke-width="3.2" stroke-dasharray="7 5" stroke-linejoin="round" stroke-linecap="round"/>`;
  SNAP.points.forEach(p=>{ const [i,j]=p.pos, k=p.content==='?'?'fogpt':(p.content===null?'empty':p.content);
    o+=`<circle cx="${j*C+C/2}" cy="${i*C+C/2}" r="14.5" fill="#fff" stroke="${css('--line')}" stroke-width="1.2"/><image href="${url(k)}" x="${j*C+1}" y="${i*C+1}" width="${C-2}" height="${C-2}"/>`; });
  o+=`<rect x="2" y="2" width="${C-4}" height="${C-4}" rx="5" fill="#fff" stroke="${css('--muted')}" stroke-width="1.4"/><text x="${C/2}" y="${C/2+5}" font-size="13" font-weight="700" fill="${css('--muted')}" text-anchor="middle">S</text>`;
  o+=`<image href="${url('agent')}" x="${aj*C+1}" y="${ai*C+1}" width="${C-2}" height="${C-2}"/>`;
  o+=`<rect x="0.5" y="0.5" width="${n*C-1}" height="${n*C-1}" fill="none" stroke="${css('--line')}" stroke-width="1.5"/>`;
  s.innerHTML=o;
})();

// ---- (c) recipe book
(function(){
  const s=document.getElementById('book'); let o='';
  const I=(k,x,y,z=26)=>`<image href="${url(k)}" x="${x-z/2}" y="${y-z/2}" width="${z}" height="${z}"/>`;
  const chip=(x,y,w)=>`<rect x="${x}" y="${y-17}" width="${w}" height="34" rx="9" fill="${css('--soft')}" stroke="${css('--line')}" stroke-width="1"/>`;
  const arrow=(x,y)=>`<path d="M${x},${y} h14" stroke="${css('--muted')}" stroke-width="2"/><path d="M${x+14},${y} l-5,-4 v8 z" fill="${css('--muted')}"/>`;
  o+=`<text x="4" y="14" font-size="12.5" font-weight="600" fill="${css('--muted')}">intermediates</text>`;
  [['wood','plank'],['fiber','rope'],['iron','ingot']].forEach(([a,b],k)=>{ const x=6+k*108, y=42;
    o+=chip(x,y,92)+I(a,x+22,y)+arrow(x+38,y)+I(b,x+72,y); });
  o+=`<text x="4" y="84" font-size="12.5" font-weight="600" fill="${css('--muted')}">goal items (any one recipe)</text>`;
  const rows=[['ladder',[['plank','plank'],['rope','rope'],['plank','rope']]],['stone_pickaxe',[['stone','plank'],['stone','rope']]],
              ['iron_pickaxe',[['ingot','plank'],['ingot','rope']]],['furnace',[['stone','stone'],['ingot','ingot']]],['lantern',[['ingot','rope'],['stone','rope']]]];
  rows.forEach(([gk,alts],r)=>{ const y=112+r*44;
    o+=`<circle cx="24" cy="${y}" r="18" fill="#fff" stroke="${css('--accent')}" stroke-width="2.2"/>`+I(gk,24,y,28);
    o+=`<text x="54" y="${y+5}" font-size="15" fill="${css('--muted')}" text-anchor="middle">=</text>`;
    alts.forEach((pair,k)=>{ const x=66+k*88;
      if(k) o+=`<text x="${x-10}" y="${y+4}" font-size="10.5" font-weight="600" fill="${css('--muted')}" text-anchor="middle">or</text>`;
      o+=chip(x,y,70)+I(pair[0],x+19,y,24)+`<text x="${x+35}" y="${y+4.5}" font-size="13" fill="${css('--muted')}" text-anchor="middle">+</text>`+I(pair[1],x+51,y,24); });
  });
  s.innerHTML=o;
})();

// ---- legend
const L=document.getElementById('legend');
const add=(draw,label)=>{ const s=document.createElement('span'); const c=document.createElement('canvas'); c.width=c.height=78; const x=c.getContext('2d'); draw(x); s.appendChild(c); s.append(label); L.appendChild(s); };
const ic=k=>x=>ICON[k](x,39,41,66);
['wood','stone','iron','fiber','plank','rope','ingot','ladder','stone_pickaxe','iron_pickaxe','furnace','lantern'].forEach(k=>add(ic(k),NAMES[k]));
const br=document.createElement('div'); br.className='sep'; L.appendChild(br);
add(ic('empty'),'empty source');
add(ic('fogpt'),'content not seen yet');
add(x=>{ x.fillStyle=css('--route-soft'); rr(x,4,4,70,70,12); x.fill(); ICON.workshop(x,39,44,60); },'workbench');
add(ic('agent'),'agent');
add(x=>{ x.fillStyle=css('--muted'); x.globalAlpha=.5; x.beginPath(); x.arc(39,39,9,0,7); x.fill(); },'cells walked so far');
add(x=>{ x.strokeStyle=css('--muted'); x.lineWidth=5; rr(x,8,8,62,62,10); x.stroke(); x.fillStyle=css('--muted'); x.font='bold 44px Inter'; x.textAlign='center'; x.fillText('S',39,55); },'start');
add(x=>{ x.fillStyle=css('--lo'); x.globalAlpha=.1; rr(x,5,5,68,68,10); x.fill(); x.globalAlpha=1; x.strokeStyle=css('--lo'); x.lineWidth=6; x.setLineDash([10,5]); x.stroke(); },'field of view');
add(x=>{ x.strokeStyle=css('--route'); x.lineWidth=8; x.setLineDash([12,9]); x.beginPath(); x.moveTo(6,58); x.lineTo(39,58); x.lineTo(39,20); x.lineTo(72,20); x.stroke(); },'planned route');
document.body.dataset.ready='1';
</script></body></html>'''
open(os.path.join(HERE, "forja_fig.html"), "w").write(html)
print("ok", snap["seed"], snap["goal"], "steps", snap["steps"])
