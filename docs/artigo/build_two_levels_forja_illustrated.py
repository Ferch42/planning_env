"""Forja illustration v2: two stacked planes in perspective (symbolic above, geometric below), callouts on the right."""
import re
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'
exec(open(S + 'forja_illus.py').read().split("A('<svg class=\"illus\"")[0].split('o = []')[1].replace('A = o.append', ''), globals()) if False else None

TOP = dict(x0=60, y0=74, w=560, h=150, sk=120)
BOT = dict(x0=60, y0=334, w=560, h=170, sk=120)


def P(pl, u, v):
    return pl['x0'] + u * pl['w'] + (1 - v) * pl['sk'], pl['y0'] + v * pl['h']


def poly(pl, pts):
    return ' '.join(f'{x:.1f},{y:.1f}' for x, y in (P(pl, u, v) for u, v in pts))


def tree(x, y, s=1.0):
    return (f'<g transform="translate({x:.1f} {y:.1f}) scale({s})"><rect x="-5" y="2" width="10" height="22" rx="3" fill="var(--trunk)"/>'
            '<circle cx="0" cy="-10" r="15" fill="var(--leaf)"/><circle cx="-12" cy="0" r="11" fill="var(--leaf)"/><circle cx="12" cy="0" r="11" fill="var(--leaf)"/>'
            '<circle cx="-3" cy="-15" r="6.5" fill="var(--leaf2)"/></g>')


def ore(x, y, s=1.0):
    sp = ''.join(f'<path d="M{dx} {dy-4.5}L{dx+4.5} {dy}L{dx} {dy+4.5}L{dx-4.5} {dy}Z" fill="var(--orespec)"/>' for dx, dy in ((-9, -3), (7, -8), (3, 7), (-12, 10)))
    return f'<g transform="translate({x:.1f} {y:.1f}) scale({s})"><path d="M-23 18L-20 -5L-4 -19L17 -12L24 6L19 18Z" fill="var(--ore)"/>{sp}</g>'


def fog(x, y, s=1.0):
    return (f'<g transform="translate({x:.1f} {y:.1f}) scale({s})"><g fill="var(--fogc)"><circle cx="-12" cy="4" r="13"/><circle cx="11" cy="4" r="13"/><circle cx="0" cy="-6" r="15"/><circle cx="0" cy="10" r="11"/></g>'
            '<text x="0" y="9" class="qm">?</text></g>')


def anvil(x, y, s=1.0):
    return (f'<g transform="translate({x:.1f} {y:.1f}) scale({s})"><path d="M-26 -10H22Q28 -3 14 0L7 2L8 12L17 20H-17L-8 12L-7 2L-16 0Z" fill="var(--anvil)"/>'
            '<path d="M-8 -16L-15 -26M0 -16V-28M8 -16L15 -26" stroke="var(--spark)" stroke-width="2.4" stroke-linecap="round"/></g>')


def robot(x, y, s=1.0):
    return (f'<g transform="translate({x:.1f} {y:.1f}) scale({s})">'
            '<line x1="0" y1="-30" x2="0" y2="-38" stroke="var(--robot)" stroke-width="3"/><circle cx="0" cy="-40" r="3.5" fill="var(--robot)"/>'
            '<rect x="-18" y="-30" width="36" height="26" rx="8" fill="var(--robot)"/><rect x="-12" y="-24" width="24" height="13" rx="4" fill="var(--surface)"/>'
            '<circle cx="-5" cy="-17.5" r="2.6" fill="var(--robot)"/><circle cx="5" cy="-17.5" r="2.6" fill="var(--robot)"/>'
            '<rect x="-14" y="-1" width="28" height="15" rx="4" fill="var(--robot)"/></g>')


def eye(x, y, c='var(--obs)'):
    return (f'<path d="M{x-15} {y}Q{x} {y-12} {x+15} {y}Q{x} {y+12} {x-15} {y}Z" fill="var(--surface)" stroke="{c}" stroke-width="2"/>'
            f'<circle cx="{x}" cy="{y}" r="5" fill="{c}"/><circle cx="{x+1.6}" cy="{y-1.6}" r="1.5" fill="var(--surface)"/>')


def hand(x, y):
    f = ''.join(f'<rect x="{x-10+i*6.4}" y="{y-16+(abs(i-1.5)*3)}" width="5.4" height="16" rx="2.7"/>' for i in range(4))
    return (f'<g fill="var(--route-soft)" stroke="var(--route)" stroke-width="1.6">{f}'
            f'<rect x="{x-11}" y="{y-4}" width="27" height="20" rx="7"/><rect x="{x-19}" y="{y}" width="12" height="6" rx="3" transform="rotate(-35 {x-13} {y+3})"/></g>')


def nomove(x, y):
    return (f'<path d="M{x} {y-14}V{y+12}" stroke="var(--muted)" stroke-width="2.2" stroke-dasharray="4 3"/>'
            f'<path d="M{x-6} {y+6}L{x} {y+14}L{x+6} {y+6}" fill="none" stroke="var(--muted)" stroke-width="2.2"/>'
            f'<circle cx="{x}" cy="{y}" r="9" fill="var(--surface)" stroke="var(--bad)" stroke-width="2.2"/>'
            f'<path d="M{x-4.5} {y-4.5}L{x+4.5} {y+4.5}M{x+4.5} {y-4.5}L{x-4.5} {y+4.5}" stroke="var(--bad)" stroke-width="2.2"/>')


def badge(x, y, n):
    return f'<circle cx="{x}" cy="{y}" r="11" fill="var(--fg)"/><text x="{x}" y="{y+4}" class="bn">{n}</text>'


o = []
A = o.append
U = [0.12, 0.34, 0.56, 0.78]
A('<svg class="illus" viewBox="0 0 1000 560" role="img" aria-label="Forja on two levels: the robot always sees where it is; it knows what a point holds only after seeing it; contents never change how it moves; it collects only at the point">')
A('<defs><marker id="g-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--route)"/></marker>'
  '<filter id="g-sh" x="-20%" y="-20%" width="140%" height="160%"><feDropShadow dx="0" dy="3" stdDeviation="3" flood-color="#000" flood-opacity=".12"/></filter></defs>')

# planes
A(f'<polygon points="{poly(BOT, [(0,0),(1,0),(1,1),(0,1)])}" fill="var(--groundc)" stroke="var(--lo)" stroke-width="1.6" filter="url(#g-sh)"/>')
for k in range(1, 26):
    A(f'<line x1="{P(BOT,k/26,0)[0]:.1f}" y1="{P(BOT,k/26,0)[1]:.1f}" x2="{P(BOT,k/26,1)[0]:.1f}" y2="{P(BOT,k/26,1)[1]:.1f}" stroke="var(--gridc)" stroke-width="1"/>')
for k in range(1, 8):
    A(f'<line x1="{P(BOT,0,k/8)[0]:.1f}" y1="{P(BOT,0,k/8)[1]:.1f}" x2="{P(BOT,1,k/8)[0]:.1f}" y2="{P(BOT,1,k/8)[1]:.1f}" stroke="var(--gridc)" stroke-width="1"/>')
A(f'<polygon points="{poly(TOP, [(0,0),(1,0),(1,1),(0,1)])}" fill="var(--hi-soft)" stroke="var(--hi)" stroke-width="1.6" filter="url(#g-sh)"/>')

A('<text x="180" y="58" class="pl" fill="var(--hi)">SYMBOLIC LEVEL</text><text x="318" y="58" class="pls">what each point holds · seen only up close</text>')
A('<text x="60" y="534" class="pl" fill="var(--lo)">GEOMETRIC LEVEL</text><text x="206" y="534" class="pls">where the robot is · always seen</text>')

# robot, view, route on the floor
ru, rv = 0.44, 0.62
rx, ry = P(BOT, ru, rv)
A(f'<ellipse cx="{rx:.1f}" cy="{ry:.1f}" rx="78" ry="34" fill="var(--obs)" fill-opacity=".12" stroke="var(--obs)" stroke-opacity=".55" stroke-dasharray="4 3"/>')
route = [(ru, 0.74), (0.12, 0.74), (0.12, 0.58)]
d = 'M' + ' L'.join(f'{P(BOT,u,v)[0]:.1f} {P(BOT,u,v)[1]:.1f}' for u, v in [(ru, rv)] + route)
A(f'<path d="{d}" fill="none" stroke="var(--route)" stroke-width="3" stroke-dasharray="7 5" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#g-r)"/>')
wx, wy = P(BOT, 0.66, 0.84)
A(f'<ellipse cx="{wx:.1f}" cy="{wy+10:.1f}" rx="24" ry="8" fill="var(--anvil)" opacity=".15"/>' + anvil(wx, wy - 2, 0.62))
A(f'<text x="{wx+28:.1f}" y="{wy+6:.1f}" class="lab">workshop</text>')

# connectors and points
for i, u in enumerate(U):
    bx, by = P(BOT, u, 0.5)
    tx, ty = P(TOP, u, 0.5)
    col = 'var(--route)' if i == 0 else ('var(--obs)' if i == 1 else 'var(--line)')
    w = 2.4 if i in (0, 1) else 1.4
    dash = '' if i in (0, 1) else ' stroke-dasharray="2 5"'
    A(f'<line x1="{bx:.1f}" y1="{by-8:.1f}" x2="{tx:.1f}" y2="{ty+26:.1f}" stroke="{col}" stroke-width="{w}"{dash}' + (' marker-end="url(#g-r)"' if i == 0 else '') + '/>')
    A(f'<ellipse cx="{bx:.1f}" cy="{by:.1f}" rx="13" ry="6" fill="var(--surface)" stroke="{"var(--route)" if i == 0 else "var(--muted)"}" stroke-width="2.2"/>')
A(robot(rx, ry + 6, 0.9))

# tokens on the symbolic plane
for i, (u, f, lab) in enumerate(zip(U, [tree, ore, fog, fog], ['wood', 'iron', 'not seen', 'not seen'])):
    x, y = P(TOP, u, 0.5)
    A(f'<ellipse cx="{x:.1f}" cy="{y+22:.1f}" rx="22" ry="6" fill="var(--fg)" opacity=".10"/>' + f(x, y - 2, 1.0))
    A(f'<text x="{x+30:.1f}" y="{y+8:.1f}" class="lab">{lab}</text>')

# markers on the figure
x1, _ = P(TOP, U[1], 0.5)
A(badge(x1 + 18, 276, 1) + eye(x1 - 20, 276))
x0, _ = P(TOP, U[0], 0.5)
A(hand(x0 + 32, 280) + badge(x0 - 18, 276, 3))
nx = 604
A(f'<path d="M{nx} 232V326" stroke="var(--muted)" stroke-width="2.2" stroke-dasharray="5 4"/><path d="M{nx-6} 318L{nx} 328L{nx+6} 318" fill="none" stroke="var(--muted)" stroke-width="2.2"/>')
A(f'<circle cx="{nx}" cy="278" r="11" fill="var(--surface)" stroke="var(--bad)" stroke-width="2.4"/><path d="M{nx-5.5} 272.5L{nx+5.5} 283.5M{nx+5.5} 272.5L{nx-5.5} 283.5" stroke="var(--bad)" stroke-width="2.4"/>' + badge(nx + 28, 278, 2))

# callouts
CX = 712
A(f'<line x1="{CX-22}" y1="70" x2="{CX-22}" y2="500" stroke="var(--line)"/>')
items = [('1', 'eye', 'Sees only nearby points', ['Within 2 cells. Everything else', 'must be remembered: the robot', 'keeps what it knows of each point.']),
         ('2', 'no', 'Contents never affect moves', ['What a point holds does not', 'block or alter any move.']),
         ('3', 'hand', 'Acts on contents at the point', ['Collecting (or crafting at the', 'workshop) is the only contact', 'between the two levels.'])]
y = 104
for n, ic, t, lines in items:
    A(badge(CX, y - 5, n))
    if ic == 'eye':
        A(eye(CX + 34, y - 5))
    elif ic == 'no':
        A(nomove(CX + 34, y - 5))
    else:
        A(hand(CX + 32, y - 6))
    A(f'<text x="{CX+60}" y="{y}" class="ct">{t}</text>')
    for k, l in enumerate(lines):
        A(f'<text x="{CX+60}" y="{y+20+k*17}" class="cs">{l}</text>')
    y += 20 + len(lines) * 17 + 40
A(f'<rect x="{CX-8}" y="{y-14}" width="276" height="92" rx="10" fill="var(--hi-soft)" stroke="var(--hi)"/>')
for k, l in enumerate(['So the robot can plan in two levels:', 'on top, with what it knows;', 'below, routes on the grid;', 'they meet only at the point.']):
    A(f'<text x="{CX+6}" y="{y+8+k*18}" class="so">{l}</text>')
A('</svg>')
svg = ''.join(o)

css = '''
.illus .pl{font:700 12.5px var(--mono);letter-spacing:.12em}
.illus .pls{font-size:12px;fill:var(--muted)}
.illus .lab{font-size:11.5px;fill:var(--muted)}
.illus .lab.c{text-anchor:middle}
.illus .ct{font-size:13.5px;font-weight:600;fill:var(--fg)}
.illus .cs{font-size:12px;fill:var(--muted)}
.illus .so{font-size:12.5px;font-weight:600;fill:var(--hi)}
'''
p = S + 'argumento.html'
s = open(p).read()
i = s.index('<svg class="illus"')
j = s.index('</svg>', i) + len('</svg>')
s = s[:i] + svg + s[j:]
if '.illus .pl{' not in s:
    s = s.replace('\n.illus .tag{', css + '\n.illus .tag{', 1)
s = re.sub(r'<p class="sub">Na ilustração:.*?</p>',
           '<p class="sub">Na ilustração, os dois níveis são dois planos sobrepostos. Embaixo, o chão da grade, sempre visto, com o robô, a oficina e os pontos de coleta. Em cima, o que o robô sabe de cada ponto: árvore e minério já vistos, névoa com "?" onde ainda não olhou. Cada linha vertical liga o mesmo ponto nos dois níveis. A roxa é o ponto que o robô vê agora; a laranja é onde ele vai coletar.</p>', s, flags=re.S)
open(p, 'w').write(s)
print('ok')
