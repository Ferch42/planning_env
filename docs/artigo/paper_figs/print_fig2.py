"""Full-width paper figure: (a) Forja knowledge map, (b) the two levels, (c) build paths, plus an icon legend.
Writes print_fig2.html; render with print_fig2.js (PDF + 600 dpi PNG)."""
import base64
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'
T = '/home/user/planning_env/forja/base/viz/template.html'
tpl = open(T).read()
root = tpl[tpl.index(':root{') + 6: tpl.index('}', tpl.index(':root{'))]
icons = tpl[tpl.index('const ICON = {'): tpl.index('\n};\nfunction drawCell') + 4]

# panel (b): reuse the two-level drawing, without its callout column
src = open(S + 'forja_illus2.py').read()
body = src.split("svg = ''.join(o)")[0].split('# callouts')[0] + "A('</svg>')\n"
body = body.replace('viewBox="0 0 1000 560"', 'viewBox="40 34 740 516"')
body = body.replace('<circle cx="{x}" cy="{y}" r="11" fill="var(--fg)"/><text x="{x}" y="{y+4}" class="bn">{n}</text>',
                    '<circle cx="{x}" cy="{y}" r="15" fill="var(--fg)"/><text x="{x}" y="{y+6.5}" class="bn">{n}</text>')
g = {}
exec(body, g)
svg_b = ''.join(g['o'])
png = base64.b64encode(open(S + 'map_hi.png', 'rb').read()).decode()

html = r'''<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@700&display=swap">
<style>
:root{''' + root + r''';
 --surface:#fff; --fg:#17202b; --muted:#5d6877; --line:#c9d0d9; --soft:#eef1f5; --hi:#2a5bd7; --hi-soft:#eef3fd; --lo:#0f8a8c; --obs:#7a55c9;
 --route:#d27a1f; --route-soft:#fbe6d2; --bad:#b4372b; --fogc:#cdd3da; --groundc:#eef5e6; --gridc:#dde8d2; --rockc:#98a1ab; --crate-dk:#9a6b37;
 --clay:#b8643c; --fiber:#b39a22; --clayhi:#de9a74; --reed:#7f8f2a; --wood:#4c8a3f; --stone:#98a1ab; --iron:#4d76a6; --coal-c:#2a2c31}
@page{size:7in 2.46in;margin:0}
html,body{margin:0;background:#fff}
body{width:7in;height:2.46in;font-family:Inter,Helvetica,Arial,sans-serif;color:#17202b;overflow:hidden}
.row{display:flex;gap:.12in;align-items:flex-start;justify-content:center;padding:.03in 0 0}
.panel{position:relative;padding-top:.12in}
.tagp{position:absolute;left:0;top:0;font:700 7pt Inter,sans-serif;line-height:1}
.a img{height:1.9in;width:1.9in;display:block;outline:1px solid #c9d0d9;outline-offset:-1px}
.b svg{height:1.9in;width:auto;display:block}
.c svg{height:1.9in;width:auto;display:block}
svg text{font-family:Inter,Helvetica,Arial,sans-serif}
.pl{font:700 24px 'JetBrains Mono',monospace;letter-spacing:.08em}
.qm{font:700 22px Inter,sans-serif;fill:var(--crate-dk);text-anchor:middle}
.bn{font:700 18px Inter,sans-serif;fill:var(--surface);text-anchor:middle}
.hd{font:600 17px Inter,sans-serif;fill:var(--muted);text-anchor:middle}
.x2{font:700 15px Inter,sans-serif}
.legend{display:flex;flex-wrap:wrap;justify-content:center;gap:3px 7px;margin:.06in .05in 0;font-size:5.9pt;line-height:1}
.legend span{display:inline-flex;align-items:center;gap:2px;white-space:nowrap}
.legend canvas{width:11px;height:11px}
.legend .sep{width:100%;height:2px}
</style></head><body>
<div class="row">
 <div class="panel a"><div class="tagp">(a)</div><img src="data:image/png;base64,''' + png + r'''" alt=""></div>
 <div class="panel b"><div class="tagp">(b)</div>''' + svg_b + r'''</div>
 <div class="panel c"><div class="tagp">(c)</div><svg id="bp" viewBox="0 0 400 420"></svg></div>
</div>
<div class="legend" id="legend"></div>
<script>
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function rr(ctx,x,y,w,h,r){ ctx.beginPath(); ctx.roundRect(x,y,w,h,r); }
''' + icons + r'''
const NAMES={wood:'wood',stone:'stone',iron:'iron',coal:'coal',clay:'clay',fiber:'fiber',plank:'plank',rope:'rope',brick:'brick',ingot:'ingot',
 stone_pickaxe:'stone pickaxe',iron_pickaxe:'iron pickaxe',furnace:'furnace',ladder:'ladder',lantern:'lantern'};
const url=k=>{ const c=document.createElement('canvas'); c.width=c.height=192; const x=c.getContext('2d'); ICON[k](x,96,100,168); return c.toDataURL(); };
// ---- (c) build paths, icons only
const NS='http://www.w3.org/2000/svg', sv=document.getElementById('bp');
const RAWS=['fiber','wood','stone','clay','coal','iron'], INTS=['rope','plank','brick','ingot'], GOALS=['ladder','stone_pickaxe','furnace','iron_pickaxe','lantern'];
const RECS=[['plank',[['wood',1]]],['rope',[['fiber',1]]],['brick',[['clay',1],['coal',1]]],['brick',[['clay',1],['wood',1]]],['ingot',[['iron',1],['coal',1]]],['ingot',[['iron',1],['wood',2]]],
 ['ladder',[['plank',2]]],['ladder',[['plank',1],['rope',1]]],['ladder',[['rope',2]]],['stone_pickaxe',[['stone',1],['plank',1]]],['stone_pickaxe',[['stone',1],['rope',1]]],
 ['furnace',[['stone',2]]],['furnace',[['stone',1],['brick',1]]],['furnace',[['brick',2]]],['iron_pickaxe',[['ingot',1],['plank',1]]],['iron_pickaxe',[['ingot',1],['rope',1]]],
 ['lantern',[['ingot',1],['rope',1]]],['lantern',[['ingot',1],['coal',1]]]];
const X={raw:38,int:200,goal:362}, Y={fiber:58,wood:126,stone:194,clay:262,coal:330,iron:398, rope:66,plank:146,brick:262,ingot:350,
 ladder:58,stone_pickaxe:144,furnace:230,iron_pickaxe:316,lantern:398};
const pos=k=>[RAWS.includes(k)?X.raw:INTS.includes(k)?X.int:X.goal, Y[k]];
const col=k=>RAWS.includes(k)?css('--'+k):css('--hi');
let edges='', dots='', nodes='';
const by={}; RECS.forEach((r,i)=>{ (by[r[0]]=by[r[0]]||[]).push(i); });
RECS.forEach((r,i)=>{ const [ox,oy]=pos(r[0]), alts=by[r[0]], k=alts.indexOf(i), dx=INTS.includes(r[0])?124:286, dy=oy+(k-(alts.length-1)/2)*19;
  r[1].forEach(([inp,q])=>{ const [ix,iy]=pos(inp), sx=ix+21, mx=(sx+dx)/2;
    edges+=`<path d="M${sx},${iy} C${mx},${iy} ${mx},${dy} ${dx-5},${dy}" fill="none" stroke="${col(inp)}" stroke-width="2.6" stroke-opacity=".9"/>`;
    if(q>1) dots+=`<text x="${dx-9}" y="${dy-6}" text-anchor="end" class="x2" fill="${col(inp)}" stroke="#fff" stroke-width="4" paint-order="stroke">×2</text>`; });
  const ex=ox-23, m2=(dx+ex)/2;
  edges+=`<path d="M${dx+5},${dy} C${m2},${dy} ${m2},${oy} ${ex},${oy}" fill="none" stroke="${css('--fg')}" stroke-opacity=".45" stroke-width="1.6"/>`;
  dots+=`<circle cx="${dx}" cy="${dy}" r="5.5" fill="${css('--fg')}" stroke="#fff" stroke-width="2"/>`; });
[...RAWS,...INTS,...GOALS].forEach(k=>{ const [x,y]=pos(k), goal=GOALS.includes(k), it=INTS.includes(k);
  const st=goal?'stroke="'+css('--accent')+'" stroke-width="2.4"':it?'stroke="'+css('--hi')+'" stroke-width="2"':'stroke="'+css('--line')+'" stroke-width="1.6"';
  nodes+=`<circle cx="${x}" cy="${y}" r="22" fill="#fff" ${st}/><image href="${url(k)}" x="${x-17}" y="${y-17}" width="34" height="34"/>`; });
sv.innerHTML=`<text x="12" y="18" class="hd" text-anchor="start" style="text-anchor:start">resources</text><text x="${X.int}" y="18" class="hd">intermediates</text><text x="388" y="18" class="hd" style="text-anchor:end">goals</text>`+edges+dots+nodes;
// ---- legend
const L=document.getElementById('legend');
const add=(draw,label)=>{ const s=document.createElement('span'); const c=document.createElement('canvas'); c.width=c.height=78; const x=c.getContext('2d'); draw(x); s.appendChild(c); s.append(label); L.appendChild(s); };
const ic=k=>x=>ICON[k](x,39,41,66);
['wood','stone','iron','coal','clay','fiber','plank','rope','brick','ingot','stone_pickaxe','iron_pickaxe','furnace','ladder','lantern'].forEach(k=>add(ic(k),NAMES[k]));
const br=document.createElement('div'); br.className='sep'; L.appendChild(br);
add(ic('empty'),'empty point');
add(ic('fogpt'),'not seen yet');
add(x=>{ x.fillStyle=css('--fog'); x.fillRect(4,4,70,70); },'cell never walked');
add(x=>{ x.fillStyle=css('--accent-soft'); rr(x,4,4,70,70,12); x.fill(); ICON.workshop(x,39,44,60); },'workshop');
add(ic('agent'),'agent');
add(x=>{ x.fillStyle=css('--view'); x.globalAlpha=.8; rr(x,5,5,68,68,10); x.fill(); x.globalAlpha=1; x.strokeStyle=css('--viewline'); x.lineWidth=6; x.stroke(); },'current view');
add(x=>{ x.strokeStyle=css('--robot'); x.lineWidth=8; x.setLineDash([12,9]); x.beginPath(); x.moveTo(6,58); x.lineTo(39,58); x.lineTo(39,20); x.lineTo(72,20); x.stroke(); },'route');
add(x=>{ x.fillStyle=css('--fg'); x.beginPath(); x.arc(39,39,14,0,7); x.fill(); },'recipe (all inputs needed)');

document.body.dataset.ready='1';
</script></body></html>'''
open(S + 'print_fig2.html', 'w').write(html)
print('ok', len(html))
