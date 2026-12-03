"""Illustrated, low-text version of the two-level model; the formal DBN version goes into a <details> below it."""
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'
o = []
A = o.append
XS = [210, 410, 610, 810]      # the four places
YC, YP = 156, 392              # crate row, floor pin row


def crate(x, y, open_, content=None):
    g = []
    g.append(f'<rect x="{x-42}" y="{y-18}" width="84" height="52" rx="7" fill="var(--crate)" stroke="var(--crate-dk)" stroke-width="2"/>')
    g.append(f'<path d="M{x-42} {y+2}H{x+42}M{x-42} {y+18}H{x+42}" stroke="var(--crate-dk)" stroke-width="1.2" opacity=".55"/>')
    if open_:
        g.append(f'<rect x="{x-46}" y="{y-44}" width="88" height="12" rx="4" fill="var(--crate)" stroke="var(--crate-dk)" stroke-width="2" transform="rotate(-18 {x-46} {y-32})"/>')
        g.append(content(x, y - 26))
    else:
        g.append(f'<rect x="{x-46}" y="{y-26}" width="92" height="12" rx="4" fill="var(--crate)" stroke="var(--crate-dk)" stroke-width="2"/>')
        g.append(f'<text x="{x}" y="{y+16}" class="qm">?</text>')
    return ''.join(g)


def key(x, y):
    return (f'<g fill="var(--gold)" stroke="var(--gold-dk)" stroke-width="1.5"><circle cx="{x-12}" cy="{y}" r="9"/>'
            f'<rect x="{x-4}" y="{y-3}" width="26" height="6" rx="2"/><rect x="{x+12}" y="{y+2}" width="4" height="8"/><rect x="{x+18}" y="{y+2}" width="4" height="6"/></g>'
            f'<circle cx="{x-12}" cy="{y}" r="3.5" fill="var(--crate)"/>')


def gear(x, y):
    t = ''.join(f'<rect x="{x-3.5}" y="{y-15}" width="7" height="8" rx="1.5" transform="rotate({a} {x} {y})"/>' for a in range(0, 360, 45))
    return (f'<g fill="var(--steel)" stroke="var(--steel-dk)" stroke-width="1.2">{t}<circle cx="{x}" cy="{y}" r="10"/></g>'
            f'<circle cx="{x}" cy="{y}" r="4" fill="var(--crate)"/>')


def robot(x, y, s=1.0):
    return (f'<g transform="translate({x} {y}) scale({s})">'
            '<line x1="0" y1="-30" x2="0" y2="-38" stroke="var(--robot)" stroke-width="3"/><circle cx="0" cy="-40" r="3.5" fill="var(--robot)"/>'
            '<rect x="-18" y="-30" width="36" height="26" rx="8" fill="var(--robot)"/>'
            '<rect x="-12" y="-24" width="24" height="13" rx="4" fill="var(--surface)"/>'
            '<circle cx="-5" cy="-17.5" r="2.6" fill="var(--robot)"/><circle cx="5" cy="-17.5" r="2.6" fill="var(--robot)"/>'
            '<rect x="-14" y="-1" width="28" height="15" rx="4" fill="var(--robot)"/></g>')


def eye(x, y):
    return (f'<path d="M{x-17} {y}Q{x} {y-14} {x+17} {y}Q{x} {y+14} {x-17} {y}Z" fill="var(--surface)" stroke="var(--obs)" stroke-width="2"/>'
            f'<circle cx="{x}" cy="{y}" r="5.5" fill="var(--obs)"/><circle cx="{x+1.8}" cy="{y-1.8}" r="1.6" fill="var(--surface)"/>')


def hand(x, y):
    f = ''.join(f'<rect x="{x-10+i*6.4}" y="{y-16+(abs(i-1.5)*3)}" width="5.4" height="16" rx="2.7"/>' for i in range(4))
    return (f'<g fill="var(--route-soft)" stroke="var(--route)" stroke-width="1.6">{f}'
            f'<rect x="{x-11}" y="{y-4}" width="27" height="20" rx="7"/>'
            f'<rect x="{x-19}" y="{y}" width="12" height="6" rx="3" transform="rotate(-35 {x-13} {y+3})"/></g>')


def pin(x, y, col='var(--muted)'):
    return (f'<path d="M{x} {y+14}C{x-4} {y+6} {x-10} {y+2} {x-10} {y-5}A10 10 0 1 1 {x+10} {y-5}C{x+10} {y+2} {x+4} {y+6} {x} {y+14}Z" fill="{col}"/>'
            f'<circle cx="{x}" cy="{y-5}" r="3.6" fill="var(--surface)"/>')


def badge(x, y, n):
    return f'<circle cx="{x}" cy="{y}" r="11" fill="var(--fg)"/><text x="{x}" y="{y+4}" class="bn">{n}</text>'


A('<svg class="illus" viewBox="0 0 1000 500" role="img" aria-label="The agent sees where it is, but knows what is where only for places it has seen; contents never change how it moves; it acts on contents only at a place">')
A('<defs><marker id="i-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--route)"/></marker>'
  '<marker id="i-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--muted)"/></marker></defs>')

# bands
A('<rect x="120" y="22" width="860" height="200" rx="16" fill="var(--hi-soft)"/>')
A('<text x="144" y="50" class="bt" fill="var(--hi)">WHAT IS WHERE</text><text x="144" y="70" class="bs">known only where the agent has looked</text>')
A('<rect x="120" y="282" width="860" height="200" rx="16" fill="var(--lo-soft)"/>')
A('<text x="144" y="310" class="bt" fill="var(--lo)">WHERE THE AGENT IS</text><text x="144" y="330" class="bs">always seen</text>')

# same place, two descriptions
for x in XS:
    A(f'<path d="M{x} {YC+40}V{YP-22}" stroke="var(--line)" stroke-width="1.5" stroke-dasharray="2 5"/>')

# floor plan
A('<rect x="150" y="346" width="820" height="112" rx="10" fill="var(--surface)" stroke="var(--wall)" stroke-width="3"/>')
for wx in (310, 510, 710):
    A(f'<path d="M{wx} 346V378M{wx} 420V458" stroke="var(--wall)" stroke-width="3"/>')

# route from the robot (room 2) to place 4
A('<path d="M412 422H492Q510 422 510 406V400H780" fill="none" stroke="var(--route)" stroke-width="3" stroke-dasharray="7 6" stroke-linecap="round" marker-end="url(#i-r)"/>')
for i, x in enumerate(XS):
    A(pin(x, YP, 'var(--route)' if i == 3 else 'var(--muted)'))
A(robot(392, 440, 1.0))

# crates (the agent's knowledge)
A(crate(XS[0], YC, True, key))
A(crate(XS[1], YC, True, gear))
A(crate(XS[2], YC, False))
A(crate(XS[3], YC, False))

# 1: sees only what is near
A(f'<path d="M382 402L{XS[1]-46} {YC+40}H{XS[1]+46}L402 402Z" fill="var(--obs)" fill-opacity=".10" stroke="var(--obs)" stroke-opacity=".5" stroke-dasharray="3 3"/>')
A(eye(XS[1] - 22, 252))
A(badge(XS[1] - 62, 252, 1))
A(f'<text x="{XS[1]+4}" y="248" class="cap" fill="var(--obs)">sees only</text><text x="{XS[1]+4}" y="263" class="cap" fill="var(--obs)">what is near</text>')

# 3: acts on contents only at a place
A(f'<path d="M{XS[3]} {YP-26}V{YC+46}" stroke="var(--route)" stroke-width="2.4" marker-end="url(#i-r)"/>')
A(hand(XS[3] + 40, 256))
A(badge(XS[3] - 30, 252, 3))
A(f'<text x="{XS[3]+66}" y="248" class="cap" fill="var(--route)">acts on contents</text><text x="{XS[3]+66}" y="263" class="cap" fill="var(--route)">only at a place</text>')

# 2: contents never change how it moves (left column)
A('<g transform="translate(58 128) scale(.62)">' + crate(0, 0, False) + '</g>')
A('<path d="M58 168V330" stroke="var(--muted)" stroke-width="2" stroke-dasharray="5 5" marker-end="url(#i-m)"/>')
A('<circle cx="58" cy="250" r="13" fill="var(--surface)" stroke="var(--bad)" stroke-width="2.4"/><path d="M51 243L65 257M65 243L51 257" stroke="var(--bad)" stroke-width="2.4"/>')
A('<g fill="var(--muted)"><ellipse cx="50" cy="368" rx="6" ry="10"/><ellipse cx="66" cy="380" rx="6" ry="10"/><ellipse cx="50" cy="398" rx="6" ry="10"/></g>')
A(badge(30, 212, 2))
A('<text x="58" y="434" class="cap c" fill="var(--fg)">contents never</text><text x="58" y="449" class="cap c" fill="var(--fg)">change how</text><text x="58" y="464" class="cap c" fill="var(--fg)">it moves</text>')
A('</svg>')
svg = ''.join(o)

css = '''
.illus{display:block;width:100%;min-width:700px;height:auto}
.illus text{font-family:var(--body)}
.illus .bt{font:700 13px var(--mono);letter-spacing:.12em}
.illus .bs{font-size:12.5px;fill:var(--muted)}
.illus .qm{font:700 26px var(--display);fill:var(--crate-dk);text-anchor:middle}
.illus .cap{font-size:13px;font-weight:600}
.illus .cap.c{text-anchor:middle}
.illus .bn{font:700 12px var(--display);fill:var(--surface);text-anchor:middle}
.formal{margin-top:.8rem}
.formal summary{cursor:pointer;font-weight:600;color:var(--accent)}
.formal summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
'''
tl = '--crate:#e6c79b; --crate-dk:#9a6b37; --gold:#e3b21c; --gold-dk:#a67c00; --steel:#9aa6b4; --steel-dk:#5d6877; --robot:#e07a2a; --route-soft:#fbe6d2; --wall:#7b8696;'
td = '--crate:#8f6a42; --crate-dk:#e0bb8a; --gold:#e8bd3a; --gold-dk:#f5d77a; --steel:#8a97a6; --steel-dk:#c2ccd7; --robot:#f08a3c; --route-soft:#3a2716; --wall:#8c97a6;'

p = S + 'argumento.html'
s = open(p).read()
i = s.index('<div class="diag">')
j = s.index('</div>', s.index('</svg>', i)) + len('</div>')
formal = s[i:j]
new = ('<div class="diag">' + svg + '</div>'
       '<details class="formal"><summary>Versão formal (rede bayesiana dinâmica)</summary>' + formal + '</details>')
s = s[:i] + new + s[j:]
s = s.replace('.formal{', '.formal{', 1)
s = s.replace('\n.levels{', css + '\n.levels{', 1)
if '--crate:' not in s:
    s = s.replace('--lo:#0f8a8c;', '--lo:#0f8a8c; ' + tl, 1)
    s = s.replace('--lo:#45c4c6;', '--lo:#45c4c6; ' + td)
import re
s = re.sub(r'<p>O diagrama abaixo não depende do Forja:.*?</p>',
           '<p>O desenho abaixo é o modelo geral, sem as premissas do Forja: as caixas são o nível de cima (o que há em cada lugar), a planta é o nível de baixo (onde o agente está).</p>', s, flags=re.S)
s = re.sub(r'<p class="sub">Leitura: cada coluna é um instante\..*?</p>',
           '<p class="sub">Caixas abertas: o agente já viu o conteúdo. Fechadas com "?": ainda não. Cada caixa e o alfinete embaixo dela são o mesmo lugar descrito nos dois níveis. As três marcas são o que justifica planejar em dois níveis: (1) ele só vê o que está perto, então precisa guardar o que sabe do nível de cima; (2) o conteúdo das caixas nunca muda como ele se move; (3) ele só mexe no conteúdo estando no lugar.</p>', s, flags=re.S)
open(p, 'w').write(s)
print('ok')
