# Quadro dos Related Works — frase por frase

Versão do texto: commit após "K-replanner sem observação passiva" (12/12).
Para cada frase: **o que dizemos**, **o que o trabalho fez de fato** (com fonte e página),
**como conecta com o HKNP**, **ajuda ou atrapalha** o nosso posicionamento, e **veredito**.

Grau de leitura: **[lido]** = li o PDF nesta sessão; **[resumo]** = só o resumo;
**[memória]** = não consegui abrir, confira.

---

## Abertura

**Texto:** "We position HKNP with respect to three lines of research: planning with incomplete
information, planning over knowledge, and factored and hierarchical models of the state."

- **Conexão:** cada linha corresponde a uma parte do HKNP: (1) o que fazer com o que não se sabe,
  (2) como representar o que se sabe, (3) a fatoração em dois níveis.
- **Veredito:** OK.

---

## Parágrafo 1 — Planning with incomplete information

### 1.1 "Offline contingent planners build a plan that covers every possible outcome of their observations \citep{hoffmann2005,albore2009}."

- **Contingent-FF (hoffmann2005) [memória]:** busca AND-OR no espaço de crenças, crença implícita
  (sequência de ações + CNF com checagens SAT); produz árvore de plano.
- **CLG (albore2009) [lido]:** traduz o problema parcialmente observável P num problema FOND X(P)
  no espaço de estados (literais KL/t com "tags"); a solução é uma árvore de política com um
  ramo por resultado de sensoriamento (§4, p.1624). Tem modo offline (considera os dois
  resultados) e modo online/execução (sorteia um e segue) (§7, p.1627).
- **Conexão:** é o "planejar para toda contingência" que o HKNP evita; é o nosso baseline
  Contingent no Experimento B.
- **Ajuda/atrapalha:** ajuda — define o extremo oposto. Cuidado: o CLG também tem modo online,
  então "offline" descreve o uso, não o planejador inteiro.
- **Veredito:** OK.

### 1.2 "This makes them complete, but the size of their plans, and the effort to build them, can grow exponentially with the number of hidden facts \citep{komarnitsky2016}."

- **Komarnitsky & Shani 2016 [resumo]:** constroem o plano contingente repetindo um solver
  online: executam até a próxima observação, ramificam e replanejam cada ramo; representam a
  árvore como grafo para economizar. O resumo diz: "In many cases a plan tree can be exponential
  in the number of state variables".
- **CLG [lido], contraponto:** a tradução é polinomial quando a largura contingente é limitada,
  e "the contingent width of almost all contingent benchmarks turns out to be 1" (§5.2, p.1626).
  Mas a Tabela 1 (p.1627) mostra planos enormes (doors-9: 46 024 ações).
- **Conexão:** sustenta o resultado do Experimento B (esforço do Contingent explode com N).
- **Ajuda/atrapalha:** ajuda, desde que a frase fale do **tamanho do plano** (correto) e não da
  representação da crença (que o CLG torna polinomial).
- **Veredito:** OK. "can grow" é a formulação certa. Ler o Komarnitsky além do resumo antes de
  submeter.

### 1.3 "The K-replanner plans over known literals and assumes convenient values for the unknown fluents, replanning when observations refute them \citep{bonet2011}."

- **K-replanner [lido]:** traduz P em K'(P) com literais KL/K¬L (Def. 4, p.1938); cada sensor
  vira duas "suposições" A(C,L) e A(C,¬L) no problema clássico K(P)[s] (Def. 7, p.1939); o FF
  resolve; executa-se o prefixo até revelar uma suposição e replaneja (§3.3, p.1940). É correto e
  completo para problemas "simple" com espaço conectado (Teo. 11). Sensores disparam sozinhos
  quando a condição vale (§2.1, p.1937) — **retiramos isso do texto** porque aproxima do HKNP.
  Domínios: freespace, doors, wumpus, colored-balls (grid com bolas de posição e cor
  desconhecidas), trail.
- **Conexão:** mesmo laço online, mesma base em K-literais, mesma ideia de conhecimento
  monotônico (Prop. 3). Diferença real: ele **supõe** valores e planeja para revelá-los; o HKNP
  não supõe.
- **Ajuda/atrapalha:** atrapalha se o revisor conhecer bem: é muito próximo, tem garantias de
  completude que o HKNP não tem, e domínios parecidos com a Forja. Ajuda a mostrar que
  "planejar só com o que se sabe" é uma escolha diferente de "planejar com otimismo".
- **Veredito:** OK como está. Risco de "por que não é baseline?" continua.

### 1.4 "Planning under local observability \citep{merlin2024} is the closest to HKNP: it plans only with the objects it has already observed and, when no plan exists, chooses an object that could make one feasible and searches for it."

- **LOMDP [lido]:** subclasse de OO-POMDP com sensores de alcance limitado e linha de visada;
  objetos passam de não observados a totalmente observados e assim ficam (§III, p.2). Algoritmo 1
  (p.4): `MDP_plan` com os objetos observados → se falha, `next_target` escolhe um objeto não
  observado (aleatório ou por heurística/prior) → `find_observe` navega até encontrar algum objeto
  novo e o observa. O mapa vem de SLAM ("Assuming that the robot has mapped the kitchen using
  SLAM", p.2). Usam Fast Downward com PDDL reescrito a cada observação. Comparam com OO-POMCP e
  com um MDP com informação completa no domínio PBJ (sanduíche) e num Spot real.
  Achado interessante: o LOMDP **supera o MDP com informação completa** em domínios grandes por
  "scoping" — só observa o que precisa (p.5).
- **Conexão:** é praticamente o laço do HKNP (planejar com o que se sabe; se falhar, buscar
  informação). Diferenças reais:
  - a busca deles é **dirigida a um alvo**; a nossa exploração é por contagem, sem alvo;
  - não há regras de atualização: só observação direta (o HKNP pode inferir fatos via δ_R);
  - o mapa é dado (SLAM); o HKNP constrói H;
  - não há separação em dois níveis nem contact points; o planejador é um PDDL plano;
  - não tratam sequência de metas.
- **Ajuda/atrapalha:** ajuda a validar a ideia (mesmo princípio, ganhos sobre POMDP). **Atrapalha**
  a novidade do laço "planejar com o que se sabe + explorar": já existe e foi publicado no ICRA
  2024. E a busca dirigida deles é **mais esperta** que a nossa exploração por contagem — um
  revisor pode perguntar por que não usamos algo assim.
- **Veredito:** OK, mas a contribuição do HKNP precisa ser vendida no **nível** (hierarquia com
  contact points + modelo navegacional aprendido + regras de atualização + metas sequenciais), não
  no laço em si.

### 1.5 "HKNP also plans only with what it knows, but assumes nothing about the rest and explores without a target; and it builds its navigational model from experience, whereas these planners are given the map."

- **Verificação:** "assumes nothing" contrasta com o K-replanner (correto). "explores without a
  target" contrasta com o LOMDP (correto). "given the map": K-replanner recebe o modelo completo
  (grid conhecido); LOMDP assume mapa por SLAM (p.2) — correto para os dois.
- **Ajuda/atrapalha:** "without a target" soa como fraqueza, não como vantagem. Se não houver
  argumento a favor (ex.: não precisa de prior nem de heurística de relevância), talvez seja
  melhor dizer só que a exploração é por contagem.
- **Veredito:** revisar o tom de "explores without a target".

---

## Parágrafo 2 — Planning with what is known

### 2.1 "Epistemic planning represents knowledge with dynamic epistemic logic, which generalizes sets of possible states and can also express what other agents know \citep{bolander2011}."

- **Bolander & Andersen 2011 [lido]:** estados são modelos de Kripke (Def. 1, p.11); ações são
  event models com product update (Defs. 7–9, p.14–15); "epistemic logic is at least as
  expressive as belief states … and … much more so" (p.10); decidível com um agente,
  semidecidível com vários (resumo). Artigo teórico, sem experimentos.
- **Conexão:** fraca. É o outro extremo: mais expressividade, mais custo. Serve para mostrar que
  conhecemos a área de "planejar sobre conhecimento".
- **Ajuda/atrapalha:** neutra. Não ameaça a novidade; também não agrega muito.
- **Veredito:** OK. Candidata a corte se faltar espaço.

### 2.2 "PKS instead plans over databases of facts the agent knows, updated by the effects of its actions and by domain-specific rules, with a sound but incomplete inference \citep{petrick2002}."

- **PKS [lido]:** bases K_f (fatos conhecidos, sem mundo fechado), K_w, K_v, K_x (p.3–4);
  inferência IA "sound … however, incomplete" (p.4); regras de atualização C ⇒ E (p.5).
- **Conexão:** K_f ≈ Π; regras ≈ δ_R; inferência correta e incompleta ≈ nossas regras.
- **Ajuda/atrapalha:** atrapalha a novidade da **representação** (Π e regras já existem no PKS);
  ajuda a mostrar que a representação é consolidada.
- **Veredito:** OK.

### 2.3 "HKNP shares this representation, but not the way it is used: PKS builds conditional plans that branch on the outcome of each sensing action, and therefore still plans for every contingency."

- **PKS [lido]:** Tabela 2 (p.6): o planejador escolhe entre adicionar ação ou ramificar sobre
  α ∈ K_w; "it must build a plan to solve for both contingencies".
- **Nuance:** a ramificação é escolha do planejador (só quando precisa), não obrigatória a cada
  sensoriamento. "branch on the outcome of each sensing action" exagera um pouco.
- **Veredito:** OK; se quiser precisão total, "branch on the outcomes of sensing actions".

### 2.4 "HKNP never branches; its knowledge grows from observations it receives passively as it acts, and when this knowledge is not enough, it explores."

- **Verificação:** correto em relação ao PKS (lá o conhecimento novo vem de ações de
  sensoriamento escolhidas, K_w, p.3).
- **Ajuda/atrapalha:** **mesmo problema da frase que tiramos do K-replanner**: observação sem
  ação explícita também existe no K-replanner (sensores disparam sozinhos) e no LOMDP (observa ao
  entrar no alcance). Aqui não é falso, mas pode ser lido como novidade, e não é.
- **Veredito:** considerar tirar "passively" também aqui, deixando "HKNP never branches; its
  knowledge grows from what it observes as it acts, and when this knowledge is not enough, it
  explores."

---

## Parágrafo 3 — Factored and hierarchical models

### 3.1 "Mixed-observability MDPs \citep{ong2010} split the state as we do, into a fully and a partially observable part. They are, however, probabilistic, require the full model in advance and are solved offline over beliefs."

- **MOMDP [lido]:** s=(x,y), x totalmente e y parcialmente observável (§3.1, p.5); crença só sobre
  y; T_X(x,y,a,x') pode depender de y (p.5); solver point-based SARSOP, offline, com recompensa
  (§4, p.9). Benchmarks: Tag, RockSample, AUV.
- **Conexão:** mesma divisão do estado. Diferença: no MOMDP a navegação pode depender do oculto;
  no HKNP não (independência). Probabilístico vs. qualitativo.
- **Ajuda/atrapalha:** ajuda — é a referência canônica da fatoração; o revisor de POMDP espera
  ver. A RockSample (mesma estrutura da Forja) saiu por espaço; um revisor pode lembrar dela.
- **Veredito:** OK.

### 3.2 "HILMO \citep{nguyen2022} singles out the mixed-observability problems in which, as in HKNP, the observable part evolves independently of the hidden one, and solves them with two levels: a top level that chooses target poses under partial observability and a bottom level that reaches them under full observability, both learned by reinforcement learning."

- **HILMO [lido]:** define MOB-MOMDPs com p(s'|s,a) = p(x'|x,a) p(y'|x,y,x') (eq. 3, p.3) — a
  parte observável não depende da oculta. Topo: política recorrente (RDPG/LSTM) que escolhe uma
  pose-alvo x^g; base: política condicionada a metas (DDPG + hindsight relabeling), até k passos
  (§4, p.4–6). Garantia de (quase) otimalidade para T_X determinístico (Teo. 1, p.8). Domínios
  MuJoCo contínuos (Two-Boxes, Ant-Heaven-Hell, Ant-Tag, Door-Push) e um UR5e real.
- **Conexão:** **mesma suposição de independência do HKNP** e mesma ideia de dois níveis (topo
  decide para onde ir, base chega lá com observabilidade total).
- **Ajuda/atrapalha:** ajuda a mostrar que a suposição é natural e aceita. Atrapalha a novidade
  de "dois níveis com navegação observável". Diferenças reais: não há nível simbólico nem base de
  conhecimento, não há contact points (o topo escolhe qualquer pose), aprende com recompensa e
  muitos episódios de treino; o HKNP não treina.
- **Veredito:** OK. Vale a pena deixar claro que o topo deles é uma política aprendida sobre
  histórico, não um planejador sobre conhecimento.

### 3.3 "Belief-space task and motion planning \citep{kaelbling2013,garrett2020replan} separates a symbolic from a geometric level and plans observation actions, such as opening a drawer, over probabilistic beliefs, with the geometric model given."

- **BHPN (kaelbling2013) [lido]:** regressão hierárquica no espaço de crenças; fluentes como
  BLoc(l, ε) = "Pr ≥ 1−ε" (p.19); determiniza a dinâmica da crença; replaneja quando a crença sai
  do envelope do plano (p.17–18); primitivas usam RRT sobre a configuração MAP (p.32).
- **SS-Replan (garrett2020replan) [lido]:** crença híbrida com partículas por objeto (§III);
  ação `detect` com atualização bayesiana como stream do PDDLStream (§IV-A); custo de observação
  determinizado por "self-loop" (§V); replaneja após cada ação reaproveitando a estrutura do
  plano anterior (§VI); abre gavetas para detectar objetos (Fig. 1); cozinha real com Panda.
- **Conexão:** separação simbólico/geométrico; planejam ações de observação. O HKNP não planeja
  observação: observa como consequência de se mover.
- **Ajuda/atrapalha:** ajuda — mostra que, em robótica, a separação em níveis com incerteza é
  feita com crenças probabilísticas e modelos dados; o HKNP é a versão qualitativa com modelo
  aprendido. O exemplo da gaveta é o mesmo da nossa introdução, o que conecta bem.
- **Veredito:** OK.

### 3.4 "HKNP, in contrast, is qualitative, learns its navigational model without rewards and links the two levels only at contact points."

- **Verificação:** "qualitative" vale contra MOMDP, HILMO, BHPN, SS-Replan. "learns … without
  rewards" vale contra HILMO (RL) e contra os que recebem o modelo. "only at contact points" vale
  contra todos do parágrafo.
- **Ajuda/atrapalha:** ajuda — é a frase que diz o que é nosso. Falta mencionar as regras de
  atualização e as metas sequenciais, que diferenciam do LOMDP.
- **Veredito:** OK.

---

## Riscos gerais (o que um revisor pode usar contra nós)

1. **O laço "planejar com o que se sabe; senão explorar" já existe** (LOMDP, ICRA 2024). A
   novidade precisa estar na hierarquia com contact points, no modelo navegacional aprendido, nas
   regras de atualização e no protocolo de metas sequenciais.
2. **A exploração por contagem é ingênua** comparada à busca dirigida do LOMDP.
3. **K-replanner e LOMDP não são baselines** no Experimento B.
4. **A suposição de independência entre navegação e fator oculto já aparece** no HILMO
   (MOB-MOMDP).

## Trabalhos encontrados e não citados (por espaço)

Rozek 2024 (POHRL + FOND, tirado nesta rodada), Amir & Russell 2003 (logical filtering),
PDDLStream, HCP (Shani 2013), LW1 (Bonet & Geffner 2014), MinePlanner, Craftax. Detalhes em
`revisao_relacionados.md`.
