"""Pure two-level DBN: nodes and edges only (explanations go in the caption).
Builds it from general.py by dropping every annotation, swaps it into argumento.html,
and writes dbn_pure.html (standalone, for the paper export)."""
import re
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'
src = open(S + 'general.py').read().split("svg = ''.join(o)")[0]
src = src.split('# legend under the bands')[0]
src = src.split('# left lane labels')[0] + '# ---- c row' + src.split('# ---- c row', 1)[1]
drop = ('class="elab', 'class="num"')
src = '\n'.join(l for l in src.splitlines() if not any(d in l for d in drop))
src = src.replace('viewBox="0 0 1190 580"', 'viewBox="160 4 780 522"')
src = re.sub(r"A\('<text x=\"188\" y=\"62\".*?\)\n", "A('<text x=\"188\" y=\"62\" class=\"band\" fill=\"var(--hi)\">SYMBOLIC LEVEL</text>')\n", src)
src = re.sub(r"A\('<text x=\"188\" y=\"360\".*?\)\n", "A('<text x=\"918\" y=\"502\" class=\"band\" fill=\"var(--lo)\" text-anchor=\"end\">NAVIGATIONAL LEVEL</text>')\n", src)
src = src.replace('{YA-15}', '{YA-22}').replace('M{x+13} {YA-6}', 'M{x+17} {YA-10}').replace('M{AX[1]+10} {YA-11}', 'M{AX[1]+12} {YA-16}')
# update rules R: static and known, shared by every slice; each Π update reads them
src = src.replace('# ---- x row', '''# ---- R (update rules)
for i, x in enumerate(KX):
    rx = x + 34
    A(f'<path d="M{rx-2} {YPSI+19}L{x+26} {YPI-22}" stroke="var(--muted)" stroke-width="1.4" marker-end="url(#m-muted)"/>')
    A(f'<circle cx="{rx}" cy="{YPSI}" r="18" fill="var(--soft)" stroke="var(--muted)" stroke-width="1.6"/>')
    A(f'<circle cx="{rx}" cy="{YPSI}" r="14" fill="none" stroke="var(--muted)" stroke-width="1"/>')
    A(f'<text x="{rx}" y="{YPSI+6}" class="node sm">R</text>')
# ---- x row''', 1)
src += "A('</svg>')\n"
g = {}
exec(src, g)
svg = ''.join(g['o'])
for u, t in (('ₜ₊₁', 't+1'), ('ₜ₊₂', 't+2'), ('ₜ', 't')):
    svg = svg.replace(u, f'<tspan class="sb" dy="5">{t}</tspan>')
svg = svg.replace('r="14" fill="var(--surface)"', 'r="20" fill="var(--surface)"')
assert 'elab' not in svg and 'Why two' not in svg and 'LOW LEVEL' not in svg

# page
p = S + 'argumento.html'
s = open(p).read()
i = s.index('<svg class="levels"'); j = s.index('</svg>', i) + 6
s = s[:i] + svg + s[j:]
open(p, 'w').write(s)

# standalone, for the paper (light theme, print fonts)
css = '''
:root{--surface:#fff;--fg:#152030;--muted:#5b6676;--hi:#2a5bd7;--hi-soft:#eef3fd;--lo:#0f8a8c;--lo-soft:#e8f5f4;--soft:#eef1f5;--obs:#7a55c9;--route:#d27a1f;
--display:"Inter",Helvetica,Arial,sans-serif;--body:"Inter",Helvetica,Arial,sans-serif;--mono:"JetBrains Mono",monospace}
@page{size:3.3in 2.2in;margin:0}
html,body{margin:0;background:#fff}
body{width:3.3in;height:2.2in}
.levels{display:block;width:3.3in;height:auto}
.levels .time{font:600 15px var(--mono);fill:var(--muted);text-anchor:middle}
.levels .band{font:700 15px var(--mono);letter-spacing:.1em}
.levels .node{font:600 19px var(--display);fill:var(--fg);text-anchor:middle}
.levels .node.sm{font-size:16px}
.levels .sb{font-size:12px}
'''
html = ('<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@600&family=JetBrains+Mono:wght@600;700&display=swap">'
        f'<style>{css}</style></head><body>{svg}</body></html>')
open(S + 'dbn_pure.html', 'w').write(html)
print('ok', len(svg))
