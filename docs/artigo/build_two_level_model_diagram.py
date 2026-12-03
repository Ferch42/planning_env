"""General two-level model diagram (not tied to Forja): time slices, hidden symbolic level with a knowledge state,
observed geometric level, and the three facts that justify the separation."""
import re
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'
COL = [270, 510, 750]          # time slices t, t+1, t+2
SUB = ['ₜ', 'ₜ₊₁', 'ₜ₊₂']
YC, YPSI, YPI, YX, YA = 98, 172, 246, 404, 478
o = []
A = o.append
A('<svg class="levels" viewBox="0 0 1190 580" role="img" aria-label="Two-level model: a hidden symbolic level known only through partial observations and an observed navigational level that never depends on it, linked by a few contact actions">')
A('<defs>'
  '<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" fill="var(--surface)"/><line x1="0" y1="0" x2="0" y2="7" stroke="var(--hi)" stroke-opacity="0.28" stroke-width="3"/></pattern>'
  + ''.join(f'<marker id="m-{n}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--{n})"/></marker>'
            for n in ('hi', 'lo', 'obs', 'route', 'muted'))
  + '</defs>')

# time axis
for i, x in enumerate(COL):
    A(f'<text x="{x}" y="24" class="time">t{"" if i == 0 else f" + {i}"}</text>')
A('<text x="880" y="24" class="time">…</text>')

# bands
A('<rect x="170" y="40" width="760" height="262" rx="14" fill="var(--hi-soft)" stroke="var(--hi)" stroke-width="1.2"/>')
A('<text x="188" y="62" class="band" fill="var(--hi)">HIGH LEVEL</text><text x="290" y="62" class="bandsub">symbolic: what is where, the state of objects</text>')
A('<rect x="170" y="338" width="760" height="176" rx="14" fill="var(--lo-soft)" stroke="var(--lo)" stroke-width="1.2"/>')
A('<text x="188" y="360" class="band" fill="var(--lo)">LOW LEVEL</text><text x="918" y="502" class="bandsub" text-anchor="end">navigational: position, moves, the map</text>')

# left lane labels + the missing arrow
A('<text x="24" y="92" class="lane">σ</text><text x="24" y="112" class="lanesub">symbolic state</text><text x="24" y="127" class="lanesub">hidden</text>')
A('<text x="24" y="398" class="lane">x</text><text x="24" y="418" class="lanesub">navigational state</text><text x="24" y="433" class="lanesub">observed</text>')
A('<text x="24" y="256" class="lane small">𝒦</text><text x="24" y="274" class="lanesub">what the agent</text><text x="24" y="289" class="lanesub">knows of σ</text>')
A('<path d="M132 120V372" stroke="var(--muted)" stroke-width="1.4" stroke-dasharray="4 4" marker-end="url(#m-muted)"/>')
A('<g><circle cx="132" cy="190" r="11" fill="var(--surface)" stroke="var(--bad)" stroke-width="2"/><path d="M127 185L137 195M137 185L127 195" stroke="var(--bad)" stroke-width="2"/></g>')
A('<circle cx="152" cy="168" r="10" fill="var(--fg)"/><text x="152" y="172" class="num">2</text>')

# ---- c row (hidden)
for i, x in enumerate(COL):
    A(f'<rect x="{x-55}" y="{YC-22}" width="110" height="44" rx="10" fill="url(#hatch)" stroke="var(--hi)" stroke-width="1.6" stroke-dasharray="5 3"/>')
    A(f'<text x="{x}" y="{YC+6}" class="node">σ{SUB[i]}</text>')
A(f'<path d="M{COL[0]+57} {YC}H{COL[1]-59}" stroke="var(--hi)" stroke-width="1.6" marker-end="url(#m-hi)"/>')
A(f'<text x="{(COL[0]+COL[1])/2}" y="{YC-8}" class="elab">unchanged</text>')
A(f'<path d="M{COL[1]+57} {YC}H{COL[2]-59}" stroke="var(--route)" stroke-width="2" marker-end="url(#m-route)"/>')
A(f'<text x="{(COL[1]+COL[2])/2}" y="{YC-8}" class="elab" fill="var(--route)">changed</text>')
A(f'<path d="M{COL[2]+57} {YC}H{COL[2]+120}" stroke="var(--hi)" stroke-width="1.6" stroke-dasharray="3 3"/>')

# ---- ψ (partial glimpses)
PX = [x + 40 for x in COL]
for i, x in enumerate(PX):
    A(f'<path d="M{x} {YC+23}V{YPSI-17}" stroke="var(--obs)" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#m-obs)"/>')
    A(f'<path d="M{x} {YX-23}V{YPSI+17}" stroke="var(--obs)" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#m-obs)"/>')
    A(f'<rect x="{x-32}" y="{YPSI-16}" width="64" height="32" rx="16" fill="var(--surface)" stroke="var(--obs)" stroke-width="1.6"/>')
    A(f'<text x="{x}" y="{YPSI+5}" class="node sm">o{SUB[i]}</text>')
A(f'<text x="{PX[0]-8}" y="{YPI+68}" class="elab right" fill="var(--obs)">what you glimpse depends</text>')
A(f'<text x="{PX[0]-8}" y="{YPI+82}" class="elab right" fill="var(--obs)">on where you are</text>')
A(f'<circle cx="{PX[0]-48}" cy="{YPSI}" r="10" fill="var(--fg)"/><text x="{PX[0]-48}" y="{YPSI+4}" class="num">1</text>')

# ---- Π (knowledge), shifted after each glimpse
KX = [x + 110 for x in COL]
for i, x in enumerate(KX):
    A(f'<path d="M{PX[i]+30} {YPSI+10}L{x-40} {YPI-20}" stroke="var(--obs)" stroke-width="1.4" marker-end="url(#m-obs)"/>')
    A(f'<rect x="{x-48}" y="{YPI-20}" width="96" height="40" rx="10" fill="var(--surface)" stroke="var(--hi)" stroke-width="1.8"/>')
    A(f'<text x="{x}" y="{YPI+6}" class="node">𝒦{SUB[i]}</text>')
for i in range(2):
    A(f'<path d="M{KX[i]+50} {YPI}H{KX[i+1]-52}" stroke="var(--hi)" stroke-width="1.6" marker-end="url(#m-hi)"/>')

# ---- x row (observed)
for i, x in enumerate(COL):
    A(f'<rect x="{x-55}" y="{YX-22}" width="110" height="44" rx="10" fill="var(--lo)" fill-opacity="0.16" stroke="var(--lo)" stroke-width="1.8"/>')
    A(f'<text x="{x}" y="{YX+6}" class="node">x{SUB[i]}</text>')
for i in range(2):
    A(f'<path d="M{COL[i]+57} {YX}H{COL[i+1]-59}" stroke="var(--lo)" stroke-width="1.6" marker-end="url(#m-lo)"/>')
A(f'<path d="M{COL[2]+57} {YX}H{COL[2]+120}" stroke="var(--lo)" stroke-width="1.6" stroke-dasharray="3 3"/>')

# ---- actions
AX = [COL[0] + 120, COL[1] + 120]
for i, x in enumerate(AX):
    contact = i == 1
    col = 'route' if contact else 'muted'
    A(f'<path d="M{KX[i]} {YPI+21}L{x} {YA-15}" stroke="var(--hi)" stroke-width="1.3" marker-end="url(#m-hi)"/>')
    A(f'<path d="M{x+13} {YA-6}L{COL[i+1]-40} {YX+23}" stroke="var(--{col})" stroke-width="1.6" marker-end="url(#m-{col})"/>')
    A(f'<circle cx="{x}" cy="{YA}" r="14" fill="var(--surface)" stroke="var(--{col})" stroke-width="{2.2 if contact else 1.6}"/>')
    A(f'<text x="{x}" y="{YA+5}" class="node sm">a{SUB[i]}</text>')
A(f'<text x="{AX[0]}" y="{YA+34}" class="elab">a move</text>')
A(f'<text x="{AX[1]}" y="{YA+34}" class="elab" fill="var(--route)">a contact action</text>')
A(f'<text x="{AX[1]}" y="{YA+48}" class="elab" fill="var(--route)">(pick up, open, use)</text>')
# contact arrow up to c
A(f'<path d="M{AX[1]+10} {YA-11}C{AX[1]+60} {YA-120} {COL[2]-60} {YC+120} {COL[2]-30} {YC+24}" fill="none" stroke="var(--route)" stroke-width="2" marker-end="url(#m-route)"/>')
A(f'<circle cx="{AX[1]+58}" cy="{YPI+48}" r="10" fill="var(--fg)"/><text x="{AX[1]+58}" y="{YPI+52}" class="num">3</text>')
A(f'<text x="{KX[0]+10}" y="{YPI+68}" class="elab left" fill="var(--hi)">decides</text>')

# legend under the bands
ly = 548
A(f'<rect x="170" y="{ly-10}" width="22" height="14" rx="3" fill="url(#hatch)" stroke="var(--hi)" stroke-dasharray="3 2"/><text x="198" y="{ly+2}" class="leg">hidden</text>')
A(f'<rect x="258" y="{ly-10}" width="22" height="14" rx="3" fill="var(--lo)" fill-opacity="0.16" stroke="var(--lo)"/><text x="286" y="{ly+2}" class="leg">observed</text>')
A(f'<rect x="356" y="{ly-10}" width="22" height="14" rx="7" fill="var(--surface)" stroke="var(--obs)"/><text x="384" y="{ly+2}" class="leg">partial observation</text>')
A(f'<rect x="508" y="{ly-10}" width="22" height="14" rx="3" fill="var(--surface)" stroke="var(--hi)" stroke-width="1.6"/><text x="536" y="{ly+2}" class="leg">agent\'s knowledge</text>')
A(f'<path d="M660 {ly-3}H684" stroke="var(--route)" stroke-width="2"/><text x="690" y="{ly+2}" class="leg">contact: the only way x affects σ</text>')

# ---- right panel: why two levels
RX = 954
A(f'<text x="{RX}" y="62" class="ptitle">Why two levels</text>')
items = [
    ('1', 'Different observability', ['x is seen directly. σ is seen', 'only in glimpses, and what you', 'glimpse depends on where you', 'are. Only σ needs a knowledge', 'state 𝒦.']),
    ('2', 'One-way dependence', ['x evolves without looking at σ:', 'there is no arrow from σ to x.']),
    ('3', 'Few contact points', ['σ changes only through a few', 'actions, at specific places.']),
]
y = 96
for n, t, lines in items:
    A(f'<circle cx="{RX+10}" cy="{y-5}" r="10" fill="var(--fg)"/><text x="{RX+10}" y="{y-1}" class="num">{n}</text>')
    A(f'<text x="{RX+28}" y="{y}" class="ph">{t}</text>')
    for k, l in enumerate(lines):
        A(f'<text x="{RX+28}" y="{y+19+k*16}" class="pt">{l}</text>')
    y += 19 + len(lines) * 16 + 26
A(f'<rect x="{RX-8}" y="{y-6}" width="226" height="118" rx="10" fill="var(--hi-soft)" stroke="var(--hi)"/>')
for k, l in enumerate(['So the agent can plan in', 'two levels: routes on x,', 'directly; actions on σ, over', 'what it knows (𝒦); the two', 'meet only at contact actions.']):
    A(f'<text x="{RX+6}" y="{y+18+k*19}" class="pso">{l}</text>')
A('</svg>')
svg = ''.join(o)

css = '''
.levels{display:block;width:100%;min-width:780px;height:auto}
.levels text{font-family:var(--body)}
.levels .time{font:600 13px var(--mono);fill:var(--muted);text-anchor:middle}
.levels .band{font:700 12.5px var(--mono);letter-spacing:.12em}
.levels .bandsub{font-size:12px;fill:var(--muted)}
.levels .lane{font:700 26px var(--display);fill:var(--fg)}
.levels .lane.small{font-size:20px}
.levels .lanesub{font-size:11px;fill:var(--muted)}
.levels .node{font:600 16px var(--display);fill:var(--fg);text-anchor:middle}
.levels .node.sm{font-size:13.5px}
.levels .elab{font-size:11px;fill:var(--muted);text-anchor:middle}
.levels .elab.left{text-anchor:start}
.levels .elab.right{text-anchor:end}
.levels .num{font:700 11.5px var(--display);fill:var(--surface);text-anchor:middle}
.levels .leg{font-size:11px;fill:var(--muted)}
.levels .ptitle{font:700 15px var(--display);fill:var(--fg)}
.levels .ph{font-size:13px;font-weight:600;fill:var(--fg)}
.levels .pt{font-size:11.5px;fill:var(--muted)}
.levels .pso{font-size:12.5px;font-weight:600;fill:var(--hi)}
'''
p = S + 'argumento.html'
s = open(p).read()
i = s.index('<div class="diag">') + len('<div class="diag">')
j = s.index('</div>', s.index('</svg>', i))
s = s[:i] + svg + s[j:]
# css: replace the old .levels block
a = s.index('\n.levels{'); b = s.index('.diag{', a)
s = s[:a] + css + s[b:]
# tokens: observation colour
if '--obs:' not in s:
    s = s.replace('--lo:#0f8a8c;', '--lo:#0f8a8c; --obs:#7a55c9;', 1)
    s = s.replace('--lo:#45c4c6;', '--lo:#45c4c6; --obs:#b39af0;')
# text around the diagram
s = re.sub(r'<p>O diagrama abaixo mostra como o agente usa essa separação\..*?</p>',
           '<p>O diagrama abaixo não depende do Forja: é o modelo geral, com o tempo correndo da esquerda para a direita, e mostra por que a separação em dois níveis se justifica.</p>', s, flags=re.S)
s = re.sub(r'<p class="sub">Leitura:.*?</p>',
           '<p class="sub">Leitura: cada coluna é um instante. Embaixo, o estado geométrico x é visto por inteiro e evolui só com as ações do agente. Em cima, o estado simbólico c fica escondido: o agente só o vê em relances (ψ), que dependem de onde ele está, e por isso mantém um conhecimento Π sobre c. As marcas 1, 2 e 3 são as três propriedades que justificam planejar em dois níveis; quando alguma delas falha (por exemplo, uma porta cujo estado é oculto e que bloqueia o movimento), a separação deixa de ser exata.</p>', s, flags=re.S)
open(p, 'w').write(s)
print('ok', len(svg))
