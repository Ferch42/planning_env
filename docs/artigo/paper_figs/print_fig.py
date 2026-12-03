"""Builds a single full-width figure for a two-column paper: (a) Forja knowledge map, (b) the two levels.
Writes print_fig.html; render it with print_fig.js to PDF and PNG."""
import base64
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'
src = open(S + 'forja_illus2.py').read()
body = src.split("svg = ''.join(o)")[0]
# drop the callout column (explained in the caption instead)
body = body.split('# callouts')[0] + "A('</svg>')\n"
body = body.replace('viewBox="0 0 1000 560"', 'viewBox="40 30 740 520"')
body = body.replace('<circle cx="{x}" cy="{y}" r="11" fill="var(--fg)"/><text x="{x}" y="{y+4}" class="bn">{n}</text>',
                    '<circle cx="{x}" cy="{y}" r="15" fill="var(--fg)"/><text x="{x}" y="{y+6.5}" class="bn">{n}</text>')
body = body.replace('<text x="180" y="58" class="pl" fill="var(--hi)">SYMBOLIC LEVEL</text>', '<text x="180" y="60" class="pl" fill="var(--hi)">SYMBOLIC LEVEL</text>')
body = body.replace('<text x="60" y="534" class="pl" fill="var(--lo)">GEOMETRIC LEVEL</text>', '<text x="60" y="538" class="pl" fill="var(--lo)">NAVIGATIONAL LEVEL</text>')
g = {}
exec(body, g)
svg = ''.join(g['o'])
png = base64.b64encode(open(S + 'map_hi.png', 'rb').read()).decode()

html = f'''<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@700&display=swap">
<style>
:root{{--surface:#fff;--fg:#17202b;--muted:#5d6877;--line:#c9d0d9;--soft:#eef1f5;--hi:#2a5bd7;--hi-soft:#eef3fd;--lo:#0f8a8c;--obs:#7a55c9;--route:#d27a1f;--route-soft:#fbe6d2;
--bad:#b4372b;--trunk:#7a5230;--leaf:#4c8a3f;--leaf2:#6aab55;--ore:#59636f;--orespec:#9cc8f2;--fogc:#cdd3da;--anvil:#3a3f47;--spark:#f08a2c;--groundc:#eef5e6;--gridc:#dde8d2;--robot:#e07a2a;--rockc:#98a1ab;--crate-dk:#9a6b37}}
@page{{size:7in 2.95in;margin:0}}
html,body{{margin:0;background:#fff}}
body{{width:7in;height:2.95in;font-family:Inter,Helvetica,Arial,sans-serif;color:#17202b}}
.row{{display:flex;gap:.18in;align-items:flex-start;justify-content:center;padding-top:.04in}}
figure{{margin:0;display:flex;flex-direction:column;align-items:center}}
.a img{{height:2.45in;width:2.45in;display:block;border:1px solid #c9d0d9}}
.b svg{{height:2.45in;width:auto;display:block}}
figcaption{{font-size:7.6pt;line-height:1.25;margin-top:.05in;text-align:center}}
.a figcaption{{width:2.45in}} .b figcaption{{width:3.5in}}
svg text{{font-family:Inter,Helvetica,Arial,sans-serif}}
.pl{{font:700 24px 'JetBrains Mono',monospace;letter-spacing:.08em}}
.qm{{font:700 22px Inter,sans-serif;fill:var(--crate-dk);text-anchor:middle}}
.bn{{font:700 18px Inter,sans-serif;fill:var(--surface);text-anchor:middle}}
</style></head><body>
<div class="row">
<figure class="a"><img src="data:image/png;base64,{png}" alt="Forja map">
<figcaption><b>(a)</b> Forja after 294 steps. Shaded: still unknown to the agent. Teal: current view. Orange: the plan.</figcaption></figure>
<figure class="b">{svg}
<figcaption><b>(b)</b> The two levels. <b>1</b>&nbsp;The agent sees only nearby points. <b>2</b>&nbsp;Contents never affect movement. <b>3</b>&nbsp;It acts on contents only at the point.</figcaption></figure>
</div></body></html>'''
open(S + 'print_fig.html', 'w').write(html)
print('ok', len(html))
