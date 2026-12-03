"""Builds the two-level interaction diagram (SVG) and inserts the 'O cenário' section into the argument map."""
S = '/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/argumento/'

content = ['stone', 'clay', 'clay', 'stone', 'iron', 'clay', 'coal', 'fiber', 'clay', 'wood', 'clay', 'wood', 'empty', 'coal', 'iron', 'clay']
unknown = {13, 14, 15}
pts = [(1, 1), (1, 4), (4, 1), (4, 4), (1, 8), (1, 11), (4, 8), (4, 11), (8, 1), (8, 4), (11, 1), (11, 4), (8, 8), (8, 11), (11, 8), (11, 11)]
GX, GY, CS = 92, 356, 15.5
cx = lambda c: GX + c * CS + CS / 2
cy = lambda r: GY + r * CS + CS / 2

o = []
A = o.append
A('<svg class="levels" viewBox="0 0 1000 600" role="img" aria-label="An agent plans on two levels: a partially observable symbolic level and an observable geometric level, linked only by anchored actions">')
A('<defs>'
  '<marker id="ar-lo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--lo)"/></marker>'
  '<marker id="ar-hi" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--hi)"/></marker>'
  '<marker id="ar-ax" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--muted)"/></marker>'
  '</defs>')

# ---- bands
A('<rect x="16" y="20" width="690" height="228" rx="14" fill="var(--hi-soft)" stroke="var(--hi)" stroke-width="1.2"/>')
A('<text x="70" y="48" class="band" fill="var(--hi)">HIGH LEVEL</text><text x="174" y="48" class="bandsub">symbolic · partially observable · what is where</text>')
A('<rect x="16" y="302" width="690" height="278" rx="14" fill="var(--lo-soft)" stroke="var(--lo)" stroke-width="1.2"/>')
A('<text x="70" y="334" class="band" fill="var(--lo)">LOW LEVEL</text><text x="232" y="334" class="bandsub">geometric · observable · where the agent can go</text>')

# ---- high level: knowledge chips
A('<text x="70" y="80" class="lab">What the agent knows: the content of each collection point</text>')
x0 = 70
for p, c in enumerate(content):
    x = x0 + p * 30
    hl = p in (3, 9)
    if p in unknown:
        A(f'<rect x="{x}" y="92" width="24" height="24" rx="5" fill="var(--surface)" stroke="var(--muted)" stroke-dasharray="3 2"/><text x="{x+12}" y="109" class="q">?</text>')
    elif c == 'empty':
        A(f'<rect x="{x}" y="92" width="24" height="24" rx="5" fill="var(--surface)" stroke="var(--res-empty)" stroke-width="1.5"/><path d="M{x+7} {x and 99}" stroke="none"/>'.replace(f'<path d="M{x+7} {x and 99}" stroke="none"/>', f'<path d="M{x+8} 100L{x+16} 108M{x+16} 100L{x+8} 108" stroke="var(--res-empty)" stroke-width="1.5"/>'))
    else:
        A(f'<rect x="{x}" y="92" width="24" height="24" rx="5" fill="var(--res-{c})"/>')
    if hl:
        A(f'<rect x="{x-3}" y="89" width="30" height="30" rx="7" fill="none" stroke="var(--hi)" stroke-width="2"/>')
    A(f'<text x="{x+12}" y="132" class="num">{p}</text>')
# legend of resources
lx = 566
for i, (c, n) in enumerate([('wood', 'wood'), ('stone', 'stone'), ('iron', 'iron'), ('coal', 'coal'), ('clay', 'clay'), ('fiber', 'fiber')]):
    y = 76 + i * 15
    A(f'<rect x="{lx}" y="{y}" width="10" height="10" rx="2" fill="var(--res-{c})"/><text x="{lx+16}" y="{y+9}" class="tiny">{n}</text>')
A(f'<rect x="{lx+62}" y="76" width="10" height="10" rx="2" fill="var(--surface)" stroke="var(--muted)" stroke-dasharray="2 2"/><text x="{lx+78}" y="85" class="tiny">not seen</text>')
A(f'<rect x="{lx+62}" y="91" width="10" height="10" rx="2" fill="var(--surface)" stroke="var(--res-empty)"/><text x="{lx+78}" y="100" class="tiny">empty</text>')

# ---- high level: plan chain
A('<text x="70" y="160" class="lab">Plan on what it knows (goal: stone pickaxe)</text>')
boxes = [('collect stone', 'at point 3'), ('collect wood', 'at point 9'), ('craft plank', 'at the workshop'), ('craft pickaxe', 'at the workshop')]
bw, bx0, by = 128, 70, 172
for i, (a, b) in enumerate(boxes):
    x = bx0 + i * (bw + 26)
    A(f'<rect x="{x}" y="{by}" width="{bw}" height="46" rx="9" fill="var(--surface)" stroke="var(--hi)" stroke-width="1.6"/>')
    A(f'<text x="{x+bw/2}" y="{by+20}" class="box">{a}</text><text x="{x+bw/2}" y="{by+36}" class="boxsub">{b}</text>')
    if i < 3:
        A(f'<path d="M{x+bw+3} {by+23}H{x+bw+22}" stroke="var(--hi)" stroke-width="1.5" marker-end="url(#ar-hi)"/>')

# ---- low level: grid
A(f'<rect x="{GX}" y="{GY}" width="{13*CS}" height="{13*CS}" rx="4" fill="var(--surface)" stroke="var(--line)"/>')
for k in range(1, 13):
    A(f'<path d="M{GX+k*CS} {GY}V{GY+13*CS}M{GX} {GY+k*CS}H{GX+13*CS}" stroke="var(--grid)" stroke-width="0.8"/>')
ag = (6, 2)
# view radius
A(f'<rect x="{GX+(ag[1]-2)*CS}" y="{GY+(ag[0]-2)*CS}" width="{5*CS}" height="{5*CS}" rx="4" fill="var(--lo)" fill-opacity="0.12" stroke="var(--lo)" stroke-width="1.5"/>')
# route: agent (6,2) -> p3 (4,4) -> p9 (8,4) -> workshop (6,6)
route = [(6, 2), (5, 2), (4, 2), (4, 3), (4, 4), (5, 4), (6, 4), (7, 4), (8, 4), (7, 4), (6, 4), (6, 5), (6, 6)]
d = 'M' + ' L'.join(f'{cx(c):.1f} {cy(r):.1f}' for r, c in route)
A(f'<path d="{d}" fill="none" stroke="var(--route)" stroke-width="2.4" stroke-dasharray="5 4" stroke-linecap="round" stroke-linejoin="round"/>')
for p, (r, c) in enumerate(pts):
    A(f'<circle cx="{cx(c):.1f}" cy="{cy(r):.1f}" r="5" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.6"/>')
ws = (6, 6)
A(f'<rect x="{cx(6)-7:.1f}" y="{cy(6)-7:.1f}" width="14" height="14" rx="3" fill="var(--surface)" stroke="var(--ink)" stroke-width="1.8"/>')
A(f'<circle cx="{cx(ag[1]):.1f}" cy="{cy(ag[0]):.1f}" r="6.5" fill="var(--route)" stroke="var(--surface)" stroke-width="2"/>')

# ---- anchored actions (only contact)
anch = [(0, (4, 4)), (1, (8, 4)), (2, (6, 6)), (3, (6, 6))]
for i, (r, c) in anch:
    x = bx0 + i * (bw + 26) + bw / 2
    yy = [266, 276, 286, 286][i]
    if i == 1:
        xm = cx(c) + CS / 2
        d2 = f'M{x} {by+46}V{yy}H{xm:.1f}V{cy(r):.1f}H{cx(c)+6:.1f}'
    else:
        d2 = f'M{x} {by+46}V{yy}H{cx(c):.1f}V{cy(r)-7:.1f}'
    A(f'<path d="{d2}" fill="none" stroke="var(--hi)" stroke-width="1.5" stroke-dasharray="2 3" stroke-linejoin="round"/>')
    A(f'<circle cx="{x}" cy="{by+46}" r="3.5" fill="var(--hi)"/>')


# ---- observation arrow (low -> high)
A('<path d="M50 470V110" stroke="var(--lo)" stroke-width="2" marker-end="url(#ar-lo)"/>')
A('<text transform="translate(42 300) rotate(-90)" class="obs">observe: contents within 2 cells</text>')

# ---- low level text
tx = 330
lines = [('Anchored actions (blue lines) are the only', 'contact'), ('contact between the levels.', 'contact'), ('Cells and moves are seen directly.', 'lowt'), ('Routes = shortest paths over roads already walked.', 'lowt'),
         ('Collection points are places only; what they', 'lowt'), ('hold lives in the high level: moving never', 'lowt'), ('depends on it.', 'lowt')]
for i, (t, c) in enumerate(lines):
    A(f'<text x="{tx}" y="{378+i*19}" class="{c}">{t}</text>')
leg = [('agent', 470), ('view (radius 2)', 496), ('route', 522), ('collection point', 548)]
A(f'<circle cx="{tx+7}" cy="526" r="6" fill="var(--route)"/><text x="{tx+20}" y="530" class="tiny">agent</text>')
A(f'<rect x="{tx+90}" y="519" width="14" height="14" rx="3" fill="var(--lo)" fill-opacity="0.15" stroke="var(--lo)"/><text x="{tx+110}" y="530" class="tiny">what it sees</text>')
A(f'<path d="M{tx} 552H{tx+16}" stroke="var(--route)" stroke-width="2.4" stroke-dasharray="5 4"/><text x="{tx+20}" y="556" class="tiny">route to the next action</text>')
A(f'<circle cx="{tx+177}" cy="552" r="5" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.6"/><text x="{tx+190}" y="556" class="tiny">collection point</text>')
A(f'<rect x="{tx+250}" y="519" width="14" height="14" rx="3" fill="var(--surface)" stroke="var(--ink)" stroke-width="1.8"/><text x="{tx+270}" y="530" class="tiny">workshop</text>')

# ---- agent loop
LX, LW = 740, 236
A(f'<text x="{LX}" y="48" class="looptitle">The agent, every step</text>')
steps = [('1', 'Observe', 'what is within 2 cells', 'lo', 'LOW → HIGH'), ('2', 'Update what it knows', 'record the contents it saw', 'hi', 'HIGH'),
         ('3', 'Plan on what it knows', 'anchored actions to the goal', 'hi', 'HIGH'), ('4', 'Move along the routes', 'or explore if there is no plan', 'lo', 'LOW')]
ys = [72, 182, 292, 402]
for (n, t, sub, lv, tag), y in zip(steps, ys):
    A(f'<rect x="{LX}" y="{y}" width="{LW}" height="78" rx="11" fill="var(--surface)" stroke="var(--{lv})" stroke-width="1.6"/>')
    A(f'<rect x="{LX}" y="{y}" width="6" height="78" rx="3" fill="var(--{lv})"/>')
    A(f'<text x="{LX+22}" y="{y+30}" class="stepn" fill="var(--{lv})">{n}</text><text x="{LX+44}" y="{y+30}" class="stept">{t}</text>')
    A(f'<text x="{LX+44}" y="{y+50}" class="steps">{sub}</text>')
    A(f'<text x="{LX+44}" y="{y+68}" class="tag" fill="var(--{lv})">{tag}</text>')
for y in ys[:-1]:
    A(f'<path d="M{LX+LW/2} {y+80}V{y+108}" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#ar-ax)"/>')
A(f'<path d="M{LX+LW+2} {ys[3]+39}H{LX+LW+14}V{ys[0]+39}H{LX+LW+4}" fill="none" stroke="var(--muted)" stroke-width="1.5" marker-end="url(#ar-ax)"/>')
A(f'<text x="{LX}" y="512" class="steps">Goal met → the next goal arrives;</text><text x="{LX}" y="530" class="steps">what it knows and the roads it walked are kept.</text>')
A('</svg>')
svg = ''.join(o)

css = '''
.levels{display:block;width:100%;min-width:760px;height:auto}
.levels text{font-family:var(--body)}
.levels .band{font:700 13px var(--mono);letter-spacing:.12em}
.levels .bandsub{font-size:12.5px;fill:var(--muted)}
.levels .lab{font-size:12.5px;font-weight:600;fill:var(--fg)}
.levels .q{font:700 13px var(--display);fill:var(--muted);text-anchor:middle}
.levels .num{font:500 9.5px var(--mono);fill:var(--muted);text-anchor:middle}
.levels .tiny{font-size:11px;fill:var(--muted)}
.levels .box{font-size:12.5px;font-weight:600;fill:var(--fg);text-anchor:middle}
.levels .boxsub{font-size:11px;fill:var(--muted);text-anchor:middle}
.levels .contact{font-size:12.5px;font-weight:600;fill:var(--hi)}
.levels .contact2{font-size:12px;fill:var(--muted)}
.levels .obs{font-size:11.5px;font-weight:600;fill:var(--lo);text-anchor:middle}
.levels .lowt{font-size:12.5px;fill:var(--fg)}
.levels .looptitle{font:700 15px var(--display);fill:var(--fg)}
.levels .stepn{font:700 18px var(--display)}
.levels .stept{font-size:13.5px;font-weight:600;fill:var(--fg)}
.levels .steps{font-size:11.5px;fill:var(--muted)}
.levels .tag{font:700 10px var(--mono);letter-spacing:.1em}
.diag{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px;overflow-x:auto;margin-top:1rem}
.scene{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;margin-top:1rem;align-items:start}
@media (max-width:820px){.scene{grid-template-columns:minmax(0,1fr)}}
.scene figure img{max-width:520px;margin:0 auto}
.scene .txt p{max-width:none}
.scene .txt ul{padding-left:18px;margin:.4rem 0}
.scene .txt li{margin:.3rem 0}
'''
tokens_light = '--hi:#2a5bd7; --hi-soft:#eef3fd; --lo:#0f8a8c; --lo-soft:#e8f5f4; --route:#d27a1f; --ink:#2b3440; --grid:#e6eaf0; --res-wood:#4c8a3f; --res-stone:#98a1ab; --res-iron:#4d76a6; --res-coal:#2a2c31; --res-clay:#b8643c; --res-fiber:#b39a22; --res-empty:#b9a58a;'
tokens_dark = '--hi:#7aa2ff; --hi-soft:#17223a; --lo:#45c4c6; --lo-soft:#12292b; --route:#f0a050; --ink:#cfd6df; --grid:#26303c; --res-wood:#6cb259; --res-stone:#a7b0ba; --res-iron:#6f9fd6; --res-coal:#0b0c0e; --res-clay:#d07a50; --res-fiber:#d4b844; --res-empty:#8a7a64;'

section = '''
<h2>1. O cenário</h2>
<p>O Forja é o exemplo que atravessa o artigo. Um robô numa grade precisa fabricar objetos com recursos espalhados em 16 pontos de coleta. Ele vê a grade e se move, mas só descobre o que cada ponto contém quando chega perto.</p>
<div class="scene">
  <figure><img src="figs/fig1a_map.png" alt="Forja map, shaded where the agent does not know yet"><figcaption><b>O Forja</b> no momento em que o agente encontra o primeiro plano. O escuro é o que ele ainda não sabe; o quadrado verde-azulado é o que vê agora; o tracejado laranja é o plano.</figcaption></figure>
  <div class="txt">
    <p><b>Os dois níveis, no Forja:</b></p>
    <ul>
      <li><b>Nível de baixo</b> (geometria): células, movimentos, a oficina. É observável e não depende do que há nos pontos.</li>
      <li><b>Nível de cima</b> (simbólico): o que cada ponto contém e o que o agente carrega. Só é visto em parte, de perto.</li>
      <li><b>Contato entre eles:</b> só nas ações ancoradas em lugares, como coletar num ponto ou fabricar na oficina.</li>
    </ul>
    <p>O diagrama abaixo mostra como o agente usa essa separação. Ele está em inglês para servir de figura no artigo.</p>
  </div>
</div>
<div class="diag">''' + svg + '''</div>
<p class="sub">Leitura: em cima, o agente planeja só com o que sabe (os pontos conhecidos) e produz uma cadeia de ações de alto nível. Cada uma está ancorada num lugar embaixo, onde as rotas são resolvidas sem consultar o nível de cima. A observação sobe do nível de baixo para o de cima e atualiza o que o agente sabe.</p>
'''

p = S + 'argumento.html'
s = open(p).read()
for a, b in [('<h2>5. O que falta', '<h2>6. O que falta'), ('<h2>4. Objeções', '<h2>5. Objeções'), ('<h2>3. Seção por seção', '<h2>4. Seção por seção'),
             ('<h2>2. As afirmações', '<h2>3. As afirmações'), ('<h2>1. O argumento em sete passos</h2>', '<h2>2. O argumento em sete passos</h2>')]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
s = s.replace('<h2>2. O argumento em sete passos</h2>', section + '\n<h2>2. O argumento em sete passos</h2>', 1)
s = s.replace('seção 2 desta página', 'seção 3 desta página')
s = s.replace('a { color', 'a { color')
# tokens
s = s.replace('--display:"Space Grotesk"', tokens_light + '\n  --display:"Space Grotesk"', 1)
s = s.replace('--accent:#7aa2ff; --accent-soft:#1d2a46; --ok:#5cc48d; --ok-soft:#16301f; --warn:#e0aa45; --warn-soft:#332810; --bad:#ec7b6e; --bad-soft:#3a1d1a; color-scheme:dark}',
              '--accent:#7aa2ff; --accent-soft:#1d2a46; --ok:#5cc48d; --ok-soft:#16301f; --warn:#e0aa45; --warn-soft:#332810; --bad:#ec7b6e; --bad-soft:#3a1d1a; ' + tokens_dark + ' color-scheme:dark}')
assert s.count(tokens_dark) == 2
s = s.replace('a{color:var(--accent)}', css + 'a{color:var(--accent)}', 1)
open(p, 'w').write(s)
print('ok', len(svg))
