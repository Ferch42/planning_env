"""Illustrated two-level figure in the Forja setting, placed side by side with the formal DBN."""
import re
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'
o = []
A = o.append
XS = [210, 410, 610, 810]
YC, YP = 150, 392


def disc(x, y):
    return f'<circle cx="{x}" cy="{y}" r="40" fill="var(--surface)" stroke="var(--line)" stroke-width="2"/>'


def tree(x, y, s=1.0):
    return (f'<g transform="translate({x} {y}) scale({s})"><rect x="-6" y="4" width="12" height="26" rx="3" fill="var(--trunk)"/>'
            '<circle cx="0" cy="-10" r="18" fill="var(--leaf)"/><circle cx="-14" cy="2" r="13" fill="var(--leaf)"/><circle cx="14" cy="2" r="13" fill="var(--leaf)"/>'
            '<circle cx="-4" cy="-16" r="8" fill="var(--leaf2)"/></g>')


def ore(x, y, s=1.0):
    sp = ''.join(f'<path d="M{dx} {dy-5}L{dx+5} {dy}L{dx} {dy+5}L{dx-5} {dy}Z" fill="var(--orespec)"/>' for dx, dy in ((-10, -4), (8, -9), (3, 8), (-14, 12)))
    return (f'<g transform="translate({x} {y}) scale({s})"><path d="M-27 20L-23 -6L-5 -22L19 -14L28 6L22 20Z" fill="var(--ore)"/>{sp}</g>')


def fog(x, y, s=1.0):
    return (f'<g transform="translate({x} {y}) scale({s})"><g fill="var(--fogc)"><circle cx="-14" cy="5" r="15"/><circle cx="13" cy="5" r="15"/><circle cx="0" cy="-6" r="18"/><circle cx="0" cy="11" r="13"/></g>'
            '<text x="0" y="10" class="qm">?</text></g>')


def anvil(x, y, s=1.0):
    return (f'<g transform="translate({x} {y}) scale({s})"><path d="M-26 -10H22Q28 -3 14 0L7 2L8 12L17 20H-17L-8 12L-7 2L-16 0Z" fill="var(--anvil)"/>'
            '<path d="M-8 -16L-15 -26M0 -16V-28M8 -16L15 -26" stroke="var(--spark)" stroke-width="2.4" stroke-linecap="round"/></g>')


def robot(x, y, s=1.0):
    return (f'<g transform="translate({x} {y}) scale({s})">'
            '<line x1="0" y1="-30" x2="0" y2="-38" stroke="var(--robot)" stroke-width="3"/><circle cx="0" cy="-40" r="3.5" fill="var(--robot)"/>'
            '<rect x="-18" y="-30" width="36" height="26" rx="8" fill="var(--robot)"/><rect x="-12" y="-24" width="24" height="13" rx="4" fill="var(--surface)"/>'
            '<circle cx="-5" cy="-17.5" r="2.6" fill="var(--robot)"/><circle cx="5" cy="-17.5" r="2.6" fill="var(--robot)"/>'
            '<rect x="-14" y="-1" width="28" height="15" rx="4" fill="var(--robot)"/></g>')


def eye(x, y):
    return (f'<path d="M{x-17} {y}Q{x} {y-14} {x+17} {y}Q{x} {y+14} {x-17} {y}Z" fill="var(--surface)" stroke="var(--obs)" stroke-width="2"/>'
            f'<circle cx="{x}" cy="{y}" r="5.5" fill="var(--obs)"/><circle cx="{x+1.8}" cy="{y-1.8}" r="1.6" fill="var(--surface)"/>')


def hand(x, y):
    f = ''.join(f'<rect x="{x-10+i*6.4}" y="{y-16+(abs(i-1.5)*3)}" width="5.4" height="16" rx="2.7"/>' for i in range(4))
    return (f'<g fill="var(--route-soft)" stroke="var(--route)" stroke-width="1.6">{f}'
            f'<rect x="{x-11}" y="{y-4}" width="27" height="20" rx="7"/><rect x="{x-19}" y="{y}" width="12" height="6" rx="3" transform="rotate(-35 {x-13} {y+3})"/></g>')


def badge(x, y, n):
    return f'<circle cx="{x}" cy="{y}" r="11" fill="var(--fg)"/><text x="{x}" y="{y+4}" class="bn">{n}</text>'


A('<svg class="illus" viewBox="0 0 1000 500" role="img" aria-label="Forja: the robot always sees where it is, but knows what each collection point holds only after looking; contents never change how it moves; it collects only at the point">')
A('<defs><marker id="f-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--route)"/></marker>'
  '<marker id="f-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--muted)"/></marker></defs>')
A('<rect x="120" y="22" width="860" height="206" rx="16" fill="var(--hi-soft)"/>')
A('<text x="144" y="50" class="bt" fill="var(--hi)">WHAT EACH POINT HOLDS</text><text x="144" y="70" class="bs">known only where the robot has looked</text>')
A('<rect x="120" y="282" width="860" height="200" rx="16" fill="var(--lo-soft)"/>')
A('<text x="144" y="310" class="bt" fill="var(--lo)">WHERE THE ROBOT IS</text><text x="144" y="330" class="bs">always seen</text>')

for x in XS:
    A(f'<path d="M{x} {YC+42}V{YP-14}" stroke="var(--line)" stroke-width="1.5" stroke-dasharray="2 5"/>')

# top: what each point holds (the robot's knowledge)
A(disc(XS[0], YC) + tree(XS[0], YC - 2, 1.0))
A(disc(XS[1], YC) + ore(XS[1], YC, 1.0))
A(disc(XS[2], YC) + fog(XS[2], YC, 1.0))
A(disc(XS[3], YC) + fog(XS[3], YC, 1.0))
for x, t in zip(XS, ['wood', 'iron', 'not seen', 'not seen']):
    A(f'<text x="{x+50}" y="{YC-26}" class="tag">{t}</text>')

# bottom: the Forja floor (grid of cells) with the workshop
FX0, FY0, FW, FH, CS = 150, 346, 820, 112, 16
A(f'<rect x="{FX0}" y="{FY0}" width="{FW}" height="{FH}" rx="10" fill="var(--groundc)" stroke="var(--wall)" stroke-width="2"/>')
for k in range(1, FW // CS + 1):
    A(f'<path d="M{FX0+k*CS} {FY0}V{FY0+FH}" stroke="var(--gridc)" stroke-width="1"/>')
for k in range(1, FH // CS + 1):
    A(f'<path d="M{FX0} {FY0+k*CS}H{FX0+FW}" stroke="var(--gridc)" stroke-width="1"/>')
for i, x in enumerate(XS):
    A(f'<circle cx="{x}" cy="{YP}" r="9" fill="var(--surface)" stroke="{"var(--route)" if i == 0 else "var(--muted)"}" stroke-width="2.4"/>')
A('<rect x="491" y="408" width="38" height="38" rx="8" fill="var(--accent-soft)" stroke="var(--accent2)" stroke-width="2"/>' + anvil(510, 430, 0.62))
A('<text x="510" y="472" class="tag c">workshop</text>')

# robot and route to point 0 (wood)
A('<path d="M372 430H240Q222 430 222 414V404" fill="none" stroke="var(--route)" stroke-width="3" stroke-dasharray="7 6" stroke-linecap="round" marker-end="url(#f-r)"/>')
A(robot(392, 446, 1.0))

# 1: sees only within 2 cells
A(f'<path d="M382 406L{XS[1]-40} {YC+40}H{XS[1]+40}L402 406Z" fill="var(--obs)" fill-opacity=".10" stroke="var(--obs)" stroke-opacity=".5" stroke-dasharray="3 3"/>')
A(eye(XS[1] + 6, 254) + badge(XS[1] - 34, 254, 1))
A(f'<text x="{XS[1]+32}" y="250" class="cap" fill="var(--obs)">sees only</text><text x="{XS[1]+32}" y="265" class="cap" fill="var(--obs)">within 2 cells</text>')

# 3: collects only at the point
A(f'<path d="M{XS[0]} {YP-14}V{YC+46}" stroke="var(--route)" stroke-width="2.4" marker-end="url(#f-r)"/>')
A(hand(XS[0] + 40, 256) + badge(XS[0] - 30, 254, 3))
A(f'<text x="{XS[0]+66}" y="250" class="cap" fill="var(--route)">collects only</text><text x="{XS[0]+66}" y="265" class="cap" fill="var(--route)">at the point</text>')

# 2: contents never change how it moves
A(fog(58, 128, 0.7))
A('<path d="M58 160V330" stroke="var(--muted)" stroke-width="2" stroke-dasharray="5 5" marker-end="url(#f-m)"/>')
A('<circle cx="58" cy="250" r="13" fill="var(--surface)" stroke="var(--bad)" stroke-width="2.4"/><path d="M51 243L65 257M65 243L51 257" stroke="var(--bad)" stroke-width="2.4"/>')
A('<g fill="var(--muted)"><ellipse cx="50" cy="368" rx="6" ry="10"/><ellipse cx="66" cy="380" rx="6" ry="10"/><ellipse cx="50" cy="398" rx="6" ry="10"/></g>')
A(badge(30, 212, 2))
A('<text x="58" y="434" class="cap c" fill="var(--fg)">contents never</text><text x="58" y="449" class="cap c" fill="var(--fg)">change how</text><text x="58" y="464" class="cap c" fill="var(--fg)">it moves</text>')
A('</svg>')
svg = ''.join(o)

css = '''
.illus .tag{font-size:11.5px;fill:var(--muted)}
.illus .tag.c{text-anchor:middle}
.pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.12fr);gap:16px;margin-top:1rem;width:min(1560px, calc(100vw - 32px));margin-left:calc(50% - min(780px, 50vw - 16px))}
.pair .diag{margin-top:0;display:flex;flex-direction:column;gap:8px}
.pair .diag .cap2{font:600 .72rem var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.pair .illus,.pair .levels{min-width:0}
@media (max-width:1180px){.pair{grid-template-columns:minmax(0,1fr);width:auto;margin-left:0}.pair .illus{min-width:700px}.pair .levels{min-width:780px}}
'''
tl = '--trunk:#7a5230; --leaf:#4c8a3f; --leaf2:#6aab55; --ore:#59636f; --orespec:#9cc8f2; --fogc:#cdd3da; --anvil:#3a3f47; --spark:#f08a2c; --groundc:#eef5e6; --gridc:#dde8d2; --accent2:#c4621c;'
td = '--trunk:#9a6b42; --leaf:#5fa34d; --leaf2:#7cc067; --ore:#4a535e; --orespec:#a8d4ff; --fogc:#3a4552; --anvil:#c9ced6; --spark:#ffa24d; --groundc:#1c2a1a; --gridc:#263524; --accent2:#ec8a44;'

p = S + 'argumento.html'
s = open(p).read()
i = s.index('<div class="diag">')
j = s.index('</details>', i) + len('</details>')
block = s[i:j]
dbn = block[block.index('<details class="formal">'):]
dbn_svg = dbn[dbn.index('<div class="diag">') + len('<div class="diag">'):dbn.rindex('</div>')]
new = ('<div class="pair">'
       '<div class="diag"><div class="cap2">Illustration · Forja</div>' + svg + '</div>'
       '<div class="diag"><div class="cap2">Formal model · dynamic Bayesian network</div>' + dbn_svg + '</div>'
       '</div>')
s = s[:i] + new + s[j:]
s = s.replace('\n.levels{', css + '\n.levels{', 1)
if '--trunk:' not in s:
    s = s.replace('--lo:#0f8a8c;', '--lo:#0f8a8c; ' + tl, 1)
    s = s.replace('--lo:#45c4c6;', '--lo:#45c4c6; ' + td)
s = re.sub(r'<p>O desenho abaixo é o modelo geral.*?</p>',
           '<p>Abaixo, lado a lado: à esquerda, a ideia ilustrada no Forja; à direita, o mesmo modelo como rede bayesiana dinâmica, sem as premissas do Forja. Os números 1, 2 e 3 marcam as mesmas três propriedades nos dois desenhos.</p>', s, flags=re.S)
s = re.sub(r'<p class="sub">Caixas abertas:.*?</p>',
           '<p class="sub">Na ilustração: em cima, o que o robô sabe de cada ponto de coleta (árvore e minério já vistos; névoa com "?" onde ainda não olhou); embaixo, o chão da grade, sempre visto, com a oficina no centro. Cada ponto em cima e o círculo embaixo dele são o mesmo lugar nos dois níveis. (1) Ele só vê o que está a até 2 células, então precisa guardar o que sabe do nível de cima. (2) O conteúdo dos pontos nunca muda como ele se move. (3) Ele só coleta estando no ponto.</p>', s, flags=re.S)
open(p, 'w').write(s)
print('ok')
