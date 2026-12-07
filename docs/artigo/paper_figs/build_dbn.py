"""Two-level DBN for the paper (notation of the framework section).

Nodes per time slice t: sigma_t (symbolic factor, hidden), w_t (observation), Gamma_t (knowledge
base Pi_t), mu_t (navigational factor), a_t (action, an input). One rule base R, shared by every
slice (the rules do not change over time). Edges:
  sigma_t -> sigma_{t+1}, mu_t -> mu_{t+1}, a_t -> mu_{t+1}            (dynamics; T ignores sigma: A1)
  mu_t, a_t -> sigma_{t+1} for every step; sigma changes only at a contact (orange)  (A2)
  sigma_t, mu_t -> w_t                                                  (observation)
  Pi_{t-1}, w_t, R -> Pi_t                                             (update rules)
No edge from the knowledge base to the action: the network models the environment, the action is an input.

Usage: python docs/artigo/paper_figs/build_dbn.py && node docs/artigo/paper_figs/render_dbn.js
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CX = [250, 560, 870]                    # slice centres
Y = dict(time=26, sig=100, w=178, gam=258, pi=332, mu=420, a=496)
BUS = 300                               # line that carries R to every knowledge base
BW, BH = 116, 46                        # box size
o = []
A = o.append

A('<svg class="dbn" viewBox="150 4 930 530" xmlns="http://www.w3.org/2000/svg">')
A('<defs>' + ''.join(
    f'<marker id="m-{n}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--{n})"/></marker>'
    for n in ("hi", "lo", "obs", "route", "muted")) +
  '<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
  '<rect width="7" height="7" fill="var(--surface)"/><line x1="0" y1="0" x2="0" y2="7" stroke="var(--hi)" '
  'stroke-opacity="0.28" stroke-width="3"/></pattern></defs>')

# bands
A('<rect x="160" y="44" width="910" height="272" rx="14" fill="var(--hi-soft)" stroke="var(--hi)" stroke-width="1.2"/>')
A('<text x="178" y="66" class="band" fill="var(--hi)">SYMBOLIC LEVEL</text>')
A('<rect x="160" y="372" width="910" height="156" rx="14" fill="var(--lo-soft)" stroke="var(--lo)" stroke-width="1.2"/>')
A('<text x="1058" y="518" class="band" fill="var(--lo)" text-anchor="end">NAVIGATIONAL LEVEL</text>')

sub = lambda base, k: f'{base}<tspan class="sb" dy="5">{["t", "t+1", "t+2"][k]}</tspan>'
for k, x in enumerate(CX):
    A(f'<text x="{x}" y="{Y["time"]}" class="time">{["t", "t + 1", "t + 2"][k]}</text>')
A(f'<text x="1040" y="{Y["time"]}" class="time">…</text>')


def box(x, y, label, fill, stroke, dash=False, w=BW, h=BH):
    d = ' stroke-dasharray="5 3"' if dash else ''
    A(f'<rect x="{x - w / 2}" y="{y - h / 2}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.8"{d}/>')
    A(f'<text x="{x}" y="{y + 7}" class="node">{label}</text>')


def arrow(d, col, dash=False, w=1.6):
    s = ' stroke-dasharray="3 3"' if dash else ''
    A(f'<path d="{d}" fill="none" stroke="var(--{col})" stroke-width="{w}"{s} marker-end="url(#m-{col})"/>')


GX = [x + 120 for x in CX]              # knowledge-base column, right of each slice
WX = [x + 40 for x in CX]               # observation column

# ---- edges first (under the nodes)
for k, x in enumerate(CX):
    # observation: sigma_t -> w_t and mu_t -> w_t
    arrow(f'M{WX[k]} {Y["sig"] + BH / 2} V{Y["w"] - 17}', "obs", dash=True, w=1.4)
    arrow(f'M{WX[k]} {Y["mu"] - BH / 2} V{Y["w"] + 17}', "obs", dash=True, w=1.4)
    # update: w_t -> Gamma_t
    arrow(f'M{WX[k] + 30} {Y["w"] + 10} L{GX[k] - 34} {Y["gam"] - 20}', "obs", w=1.4)
    # rule base R -> Pi_t, through a bus under the knowledge-base row
    arrow(f'M{GX[k]} {BUS} V{Y["gam"] + 22}', "muted", w=1.4)
    if k < 2:
        nx = CX[k + 1]
        contact = k == 1                                 # the second step is a contact
        arrow(f'M{x + BW / 2 + 2} {Y["sig"]} H{nx - BW / 2 - 4}', "route" if contact else "hi", w=2 if contact else 1.6)
        arrow(f'M{x + BW / 2 + 2} {Y["mu"]} H{nx - BW / 2 - 4}', "lo")
        arrow(f'M{GX[k] + 50} {Y["gam"]} H{GX[k + 1] - 54}', "hi")
        ax = x + 150
        col = "route" if contact else "muted"
        arrow(f'M{ax + 17} {Y["a"] - 10} L{nx - BW / 2 + 12} {Y["mu"] + BH / 2 + 2}', col, w=1.6)
        # mu_t -> sigma_{t+1}: T_sigma reads the navigational state (where the contact happens)
        arrow(f'M{x + BW / 2 - 4} {Y["mu"] - BH / 2} C{x + 150} {Y["mu"] - 70} {nx - 110} {Y["sig"] + 150} {nx - 48} {Y["sig"] + BH / 2 + 4}', col, w=1.4 if not contact else 1.8)
        if not contact:                                  # a_t -> sigma_{t+1}: input of T_sigma, no change here
            arrow(f'M{ax + 8} {Y["a"] - 18} C{ax + 75} {Y["a"] - 120} {ax + 70} {Y["sig"] + 110} {nx - 36} {Y["sig"] + BH / 2 + 4}', "muted", w=1.4)
        if contact:                                      # a_{t+1} -> sigma_{t+2}
            arrow(f'M{ax + 6} {Y["a"] - 19} C{ax + 40} {Y["a"] - 160} {nx - 120} {Y["sig"] + 120} {nx - 34} {Y["sig"] + BH / 2 + 4}', "route", w=2)
A(f'<path d="M{CX[2] + BW / 2 + 2} {Y["sig"]} H1010" stroke="var(--hi)" stroke-width="1.6" stroke-dasharray="3 3"/>')
A(f'<path d="M{CX[2] + BW / 2 + 2} {Y["mu"]} H1010" stroke="var(--lo)" stroke-width="1.6" stroke-dasharray="3 3"/>')

# ---- nodes
for k, x in enumerate(CX):
    box(x, Y["sig"], sub("σ", k), "url(#hatch)", "var(--hi)", dash=True)
    A(f'<rect x="{WX[k] - 30}" y="{Y["w"] - 17}" width="60" height="34" rx="17" fill="var(--surface)" stroke="var(--obs)" stroke-width="1.6"/>')
    A(f'<text x="{WX[k]}" y="{Y["w"] + 6}" class="node sm">{sub("w", k)}</text>')
    box(GX[k], Y["gam"], sub("Π", k), "var(--surface)", "var(--hi)", w=96, h=40)
    box(x, Y["mu"], sub("μ", k), "color-mix(in srgb, var(--lo) 16%, transparent)", "var(--lo)")
    if k < 2:
        ax = x + 150
        col = "route" if k == 1 else "muted"
        A(f'<circle cx="{ax}" cy="{Y["a"]}" r="20" fill="var(--surface)" stroke="var(--{col})" stroke-width="{2.2 if k == 1 else 1.6}"/>')
        A(f'<text x="{ax}" y="{Y["a"] + 6}" class="node sm">{sub("a", k)}</text>')
# the single rule base, at the left of the knowledge-base row
px, py = 212, Y["gam"]
A(f'<path d="M{px} {py + 20} V{BUS} H{GX[-1]}" fill="none" stroke="var(--muted)" stroke-width="1.4"/>')
A(f'<circle cx="{px}" cy="{py}" r="20" fill="var(--soft)" stroke="var(--muted)" stroke-width="1.6"/>')
A(f'<circle cx="{px}" cy="{py}" r="15.5" fill="none" stroke="var(--muted)" stroke-width="1"/>')
A(f'<text x="{px}" y="{py + 6}" class="node sm">R</text>')

A('</svg>')
svg = "".join(o)

css = '''
:root{--surface:#fff;--fg:#152030;--muted:#5b6676;--hi:#2a5bd7;--hi-soft:#eef3fd;--lo:#0f8a8c;--lo-soft:#e8f5f4;
--soft:#eef1f5;--obs:#7a55c9;--route:#d27a1f}
@page{size:3.3in 2in;margin:0}
html,body{margin:0;background:#fff}
body{width:3.3in}
.dbn{display:block;width:3.3in;height:auto}
.dbn .bt{font-weight:700;font-size:19px}
.dbn .bl{font-weight:500;font-size:16.5px;fill:var(--fg)}
.dbn .sub{font-size:12px}
.dbn text{font-family:Inter,Helvetica,Arial,sans-serif}
.dbn .time{font:600 15px "JetBrains Mono",monospace;fill:var(--muted);text-anchor:middle}
.dbn .band{font:700 15px "JetBrains Mono",monospace;letter-spacing:.1em}
.dbn .node{font-weight:600;font-size:19px;fill:var(--fg);text-anchor:middle}
.dbn .node.sm{font-size:16px}
.dbn .sb{font-size:12px}
'''
html = ('<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" '
        'href="https://fonts.googleapis.com/css2?family=Inter:wght@600&family=JetBrains+Mono:wght@600;700&display=swap">'
        f'<style>{css}</style></head><body>{svg}</body></html>')
open(os.path.join(HERE, "dbn.html"), "w").write(html)
print("ok")
