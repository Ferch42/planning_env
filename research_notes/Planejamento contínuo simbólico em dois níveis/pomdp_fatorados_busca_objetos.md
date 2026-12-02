# POMDPs fatorados / observabilidade mista, OO-POMDPs para busca de objetos e planejamento de tarefas com objetos ausentes (trabalhos relacionados para tese de planejamento em dois níveis)

Legenda de verificação usada em todo o documento:
- **[V-PDF]** = verificado lendo o texto do PDF (extração página a página via alphaXiv `answer_pdf_queries`);
- **[V-ABS]** = verificado só por resumo/snippet/registro bibliográfico ou citação em outro artigo;
- **[NV]** = não verificado (memória/conhecimento prévio; precisa conferir antes de citar na tese).

---

## Q1. Para cada trabalho: fatoração do estado, observável vs oculto, estaticidade, probabilístico vs qualitativo, hierarquia/ponte entre níveis, independências explícitas, garantias, benchmarks/escala

### Protocolo de busca (registro)
- **Data**: 2026-12-02.
- **Bases/ferramentas**: alphaXiv (`discover_papers`, índice arXiv), alphaXiv `answer_pdf_queries` (leitura de PDF), WebSearch (motor geral, cobre NSF-PAR, researchr, Crossref, sites de grupos). Semantic Scholar/Google Scholar não foram consultados diretamente (sem ferramenta dedicada). Tentativas de WebFetch em `roboticsproceedings.org`, `cs.brown.edu` e `comp.nus.edu.sg` **falharam por bloqueio de rede do ambiente** (os hosts precisam ser liberados nas configurações de rede da sessão para ler os PDFs do MOMDP de Ong et al., do LOMDP e do "object scouting").
- **Strings exatas**:
  1. alphaXiv discover, keywords `["OO-POMDP","multi-object search","mixed observability","MOMDP","object search POMDP","missing objects task planning"]`, pergunta "Object-oriented POMDP multi-object search, 3D multi-resolution object search, generalized object search, hybrid continuous-discrete POMDP, mixed observability MOMDP follow-ups, task planning with missing objects under partial observability" → **17 resultados** examinados (títulos+resumos).
  2. WebSearch `Merlin Konidaris "Robot Task Planning Under Local Observability" ICRA 2024` → 10 links.
  3. WebSearch `Ong Png Hsu Lee "mixed observability" MOMDP IJRR 2010 SARSOP belief space fully observable state variables` → 10 links.
  4. WebSearch `Wandzel Oh Fishman Kumar Wong Tellex "Multi-Object Search using Object-Oriented POMDPs" ICRA 2019 language prior OO-POMCP` → 10 links.
  5. Leitura direta por ID arXiv: 2412.01348, 2607.10437, 2602.11468, 2110.09991, 2005.02878, 2506.02860, 1309.6826 (a ID 2203.09726 foi tentada por engano e retornou artigo de estatística irrelevante — descartado).
- **Total examinado**: ~47 hits (17 alphaXiv + ~30 web), com sobreposição.
- **Inclusão**: (i) formalismo POMDP/MDP/planejamento com fatoração explícita observável/oculto, ou (ii) busca de objetos com POMDP fatorado por objeto, ou (iii) planejamento de tarefas com objetos ausentes/desconhecidos com hierarquia; 2009–2026. **Exclusão**: navegação a objetos puramente aprendida end-to-end (ObjectNav RL), busca com objetos dinâmicos/alvos móveis, trabalhos sem componente de planejamento sequencial.
- **Lidos em PDF (texto completo ou páginas relevantes)**: HOO-POMDP (2412.01348), Inter-POMDP (2607.10437), LIOS (2602.11468), COS-POMDP (2110.09991), 3D-MOS (2005.02878), Tru-POMDP (2506.02860), π-MOMDP (1309.6826).
- **Só resumo/snippet/citação**: MOMDP de Ong et al. (RSS 2009 / IJRR 2010), OO-POMDP de Wandzel et al. (ICRA 2019), LOMDP de Merlin et al. (ICRA 2024), "object scouting" (Merlin, Paulius, Konidaris, CoRL-WS 2024), Araya-López et al. "A closer look at MOMDPs" (ICTAI 2010), Stein et al. (aprendizado sobre subobjetivos).
- **Identificados mas não lidos (candidatos para próxima rodada)**: "POMDP-based Object Search with Growing State Space and Hybrid Action Domain" (arXiv 2604.14965, 2026); "COMBS: Concealed Object Multi-modal Bayesian Search" (2611.15964, 2026 — usa priors de ontologias); "LEGS-POMDP" (2603.04705, 2026, Brown); "Visibility-Aware TAMP with Task-Centric Perception" (2611.16213, MIT, 2026); OVAMOS (2503.02106); Chen & Kurniawati "POMDP planning for object search in partially unknown environment" (NeurIPS 2023, citado em 2607.10437).

### Takeaway
Toda a linha de busca de objetos com POMDP (OO-POMDP → 3D-MOS → COS-POMDP → HOO-POMDP → Inter-POMDP) usa a mesma estrutura de "observabilidade mista": pose do robô conhecida, objetos estáticos ocultos, crença probabilística fatorada por objeto e hierarquia "planejador abstrato POMDP + planejador de movimento A*/POMCP"; nenhuma é qualitativa, nenhuma usa teoria lógica completa, e só COS-POMDP tem garantia formal (equivalência de políticas ótimas). No lado de planejamento de tarefas (LOMDP, LIOS), a ponte é encapsular a busca em ações determinísticas com custo esperado para um planejador clássico PDDL — o paralelo mais próximo da ideia de "eventos" da tese, mas sem crença em 3 valores nem compilação para FOND.

### Cited Findings

**(a) Observabilidade mista / POMDPs fatorados**

- **MOMDP — Ong, Png, Hsu, Lee.** "POMDPs for robotic tasks with mixed observability", RSS 2009; versão de periódico "Planning under uncertainty for robotic tasks with mixed observability", IJRR 29(8):1053–1068, 2010 [V-ABS] — [busca](https://m.roboticsproceedings.org/rss05/p26.html); [citação em Drougard et al.](https://arxiv.org/abs/1309.6826).
  - Fatoração: estado separado em variáveis totalmente observáveis e parcialmente observáveis via representação fatorada, dando "compact lower-dimensional representation of the belief space"; exemplo: orientação conhecida por bússola, posição incerta [V-ABS] — [snippet de busca/RSS](https://m.roboticsproceedings.org/rss05/p26.html).
  - Resultado: algoritmo point-based "many times faster" que um líder point-based em problemas padrão [V-ABS] — idem.
  - [NV] Detalhes que precisam conferência no PDF (bloqueado): s=(x,y); T_X(x,y,a,x') **permite x' depender de y** no caso geral; espaço de crenças = união, sobre x, de simplex B_Y(x); implementado no APPL/SARSOP; benchmarks Tag, RockSample, Underwater Navigation, Homecare. *A tese deve verificar se Ong et al. supõem ou não independência de x em relação a y — pelo que me lembro, NÃO supõem (isso torna a hipótese da tese mais forte e distintiva).*
  - Relato de Drougard et al.: o MOMDP exato de Araya-López et al. [ICTAI 2010] "consumes the entire RAM after 15 iterations" num grid 10×10 com 2 estados ocultos; usaram APPL em modo de observabilidade mista [V-PDF] — [Drougard et al. 2013](https://arxiv.org/abs/1309.6826).
- **Araya-López, Thomas, Buffet, Charpillet, "A closer look at MOMDPs", ICTAI 2010** — formalização alternativa independente de MOMDPs [V-ABS, via citação] — [Drougard et al.](https://arxiv.org/abs/1309.6826); [core.ac.uk](https://core.ac.uk/download/50040906.pdf).
- **π-MOMDP — Drougard, Farges, Teichteil-Königsbuch, Dubois, "Qualitative Possibilistic Mixed-Observable MDPs", UAI 2013 (arXiv 1309.6826)** [V-PDF] — [arXiv](https://arxiv.org/abs/1309.6826).
  - **Único trabalho encontrado que é qualitativo + observabilidade mista.** Crenças são distribuições de possibilidade numa escala ordinal finita L; ignorância total = possibilidade 1 em todos os estados.
  - Fatoração S = S_v × S_h; Teorema 1: toda crença alcançável é (s_v, β_h); tamanho do espaço de crenças passa de #L^{#S_v·#S_h} − (#L−1)^{#S_v·#S_h} para #S_v × (#L^{#S_h} − (#L−1)^{#S_h}) — "exponentially smaller". Note: ainda é um **produto** #S_v × #B_h.
  - Garantia: Value Iteration com política estacionária ótima para critério otimista (Sugeno) sob hipótese de ação "stay" (Teorema 3, prova no apêndice).
  - Experimento: robô em grid g×g com posição perfeitamente conhecida (S_v), movimentos determinísticos, dois alvos de posição conhecida, estado oculto estático binário "qual alvo é A"; π-POMDP padrão não resolve nem 3×3 (>3,7·10^12 crenças vs 81 no π-MOMDP); comparação com POMDP probabilístico (APPL) em 10×10 favorece o possibilístico quando o modelo de observação é impreciso.
  - **Muito próximo do testbed da tese** (grid, posição conhecida, conteúdo oculto estático em pontos fixos), mas sem estrutura lógica (S_h enumerado) e sem hierarquia.
- **POMDPs híbridos/contínuos**: POMCPOW (Sunberg & Kochenderfer, ICAPS 2018) para estados/ações/observações contínuos [V-ABS, citado em 3D-MOS e Inter-POMDP] — [3D-MOS refs](https://arxiv.org/abs/2005.02878). Garrett et al., "Online replanning in belief space for partially observable task and motion problems", ICRA 2020 [V-ABS, citado em HOO-POMDP] — [HOO-POMDP](https://arxiv.org/abs/2412.01348). [NV] Brunskill et al. (POMDPs de estado contínuo com dinâmica híbrida) e BHPN de Kaelbling & Lozano-Pérez (IJRR 2013) não foram verificados nesta rodada.

**(b) OO-POMDP e busca de objetos**

- **OO-POMDP — Wandzel, Oh, Fishman, Kumar, Wong, Tellex, "Multi-Object Search using Object-Oriented POMDPs", ICRA 2019, pp. 7194–7200** [V-ABS] — [NSF-PAR](https://par.nsf.gov/biblio/10146415-multi-object-search-using-object-oriented-pomdps); [H2R blog](https://h2r.cs.brown.edu/2019/06/).
  - Estado e observação fatorados por classes/objetos; crença fatorada em distribuições independentes por objeto → tamanho **linear** (não exponencial) no nº de objetos; linguagem humana usada para inicializar a crença; planejador OO-POMCP; simulação + robô físico [V-ABS].
  - A suposição de independência de objetos em MOS 2D é descrita explicitamente por Zheng et al.: "A simplifying assumption is made for the 2D MOS domain that objects are independent so that the belief space scales linearly... b_t(s)=∏_i b_t^i(s_i)" [V-PDF] — [3D-MOS](https://arxiv.org/abs/2005.02878).
- **3D-MOS — Zheng, Sung, Konidaris, Tellex, "Multi-Resolution POMDP Planning for Multi-Object Search in 3D", IROS 2021 (arXiv 2005.02878)** [V-PDF] — [arXiv](https://arxiv.org/abs/2005.02878).
  - Estado s={s_1..s_n, s_r}; s_r=(pose 6D da câmera, conjunto F de objetos achados) "assumed to be observable"; objetos-alvo e obstáculos estáticos: Pr(s'_i|s,a)=1(s'_i=s_i); robô com dinâmica estocástica própria.
  - Crença em octree por objeto, atualização exata "since the objects are static", O(|V| log|G|); abstrações em múltiplas resoluções (teoria de abstração de Li, Walsh, Littman) resolvidas em paralelo por POUCT (MR-POUCT).
  - Garantias: Lemma 1 (normalizador correto), amostragem exata O(log|G|); POUCT assintoticamente ótimo citado; sem garantia para o esquema multirresolução como um todo.
  - Escala: grid 3D simulado (crescente) vs busca exaustiva e POUCT sem hierarquia; robô real achou 3 de 6 objetos em duas regiões 10m²×2m em ~15 min.
  - Limitação declarada: independência de objetos "may discard useful object dependence information".
- **COS-POMDP — Zheng, Chitnis, Sung, Konidaris, Tellex, "Towards Optimal Correlational Object Search", ICRA 2022, pp. 7313–7319 (arXiv 2110.09991)** [V-PDF] — [arXiv](https://arxiv.org/abs/2110.09991).
  - Estado = (s_robot, x_target) apenas; outros objetos **não** entram no estado, mas entram via modelo de observação correlacional Pr(z_i|x_target,s_robot)=Σ_{x_i} Pr(z_i|x_i,s_robot)Pr(x_i|x_target).
  - "The objects are assumed to be static"; ações de movimento mudam apenas s_robot segundo T_m (dinâmica do robô independente dos objetos); robô observa a pose "without noise" nos experimentos.
  - Independência condicional explícita: z_i ⟂ outros objetos | x_i, s_robot.
  - **Garantia formal**: Teorema 1 + Corolários 1–2: a COS-POMDP e o POMDP "completo" (F-POMDP, crença exponencial nos objetos) induzem a mesma distribuição de histórias e têm as mesmas políticas ótimas.
  - Hierarquia: grafo topológico gerado a partir da crença; COS-POMDP de alto nível planeja subobjetivos (navegar/buscar localmente); baixo nível A* ou COS-POMDP local; crença compartilhada entre níveis.
  - Benchmarks: AI2-THOR, 4 tipos de cômodo, 10 cenas de validação cada, YOLOv5; baselines Random, Greedy-NBV, Target-POMDP; +42,1% SPL vs Target-POMDP e 2,1× vs greedy para alvos com TP<40%.
- **HOO-POMDP — Mangannavar, Fern, Tadepalli, "Hierarchical Object-Oriented POMDP Planning for Object Rearrangement", arXiv 2412.01348 (v3, ago/2025, "under review")** [V-PDF] — [arXiv](https://arxiv.org/abs/2412.01348).
  - Estado abstrato s=(s_r, s_targets); s_target_i=(loc, pick, place_locs, is_held, at_goal, g_i), localizações discretizadas no mapa 2D; Pr(z_r|s_r)=1 "since the robot pose changes deterministically".
  - **Independência de objetos explícita**: P(z_i|s_j,z_j,s_i)=P(z_i|s_i) e P(s'_i|s_i,s_j,a)=P(s'_i|s_i,a).
  - Objetos **não** estáticos (rearranjo: pick/place mudam a crença para delta).
  - Hierarquia: POUCT sobre ações abstratas {Move_AB, Rotate, PickPlace, Done} → políticas de baixo nível (A* para navegação; 2 agentes RL (PPO) + A* para PickPlace); um "abstraction system" converte crença contínua em estado abstrato discreto.
  - Garantias: nenhuma teorema; menciona apenas que planejadores dão "completeness guarantee... given enough time" contra LLMs (argumento informal).
  - Benchmark novo MultiRoomR (2–4 cômodos, 10–20 objetos, 10–30% visibilidade inicial, caminhos/objetivos bloqueados), mais RoomR e ProcTHOR; baselines VRR (RL), FHC, MSS; oráculos PK/PD.
  - Limitações declaradas: independência falha em ambientes desordenados; não lida com classes desconhecidas.
- **Inter-POMDP — Yang, Xia, Zhang, Han, Zhao, Li, Zhang, Wardi, Hou, "Interleaved POMDP Planning for Multi-Object Search in Unknown Multi-Room Household Environments", arXiv 2607.10437 (jul/2026)** [V-PDF] — [arXiv](https://arxiv.org/abs/2607.10437).
  - Estado s_t={s_r, S_tar, S_obj, S_obs}; robô (x,y,θ) "fully known"; alvos, marcos e obstáculos desconhecidos; mapa de ocupação de mobília conhecido.
  - **Rejeita explicitamente a independência do OO-POMDP**: "we explicitly model object-object and object-furniture relations, departing from the independence assumption in OO-POMDP"; relações C_oo, C_of inferidas por LLM (GPT-4o).
  - Obstáculos ocultos afetam a navegação (colisões, custo −10) → **o fator oculto afeta a dinâmica de movimento** (contrário da hipótese da tese).
  - Hierarquia "interleaved": POUCT de alto nível (crença histograma em nível de móveis) ↔ POMCP de baixo nível (partículas sobre obstáculos); custos de navegação do baixo nível inicializam Q(s,a) e o rollout do alto nível (fluxo bidirecional).
  - Garantias: alega que a inicialização "without altering the asymptotic convergence guarantees of MCTS" — sem teorema; problema declarado NP-difícil.
  - Escala: 3 cenas ProcTHOR de 8–12 cômodos, 3 alvos, 15 trials; baselines CSG-TL e COS-POMDP; robô real RealMan em 8,71×7,22 m; até −63% colisões, −35% passos, −32% detecções. Modelo de observação com "perfect accuracy".

**(c) Planejamento de tarefas com objetos ausentes**

- **LOMDP — Merlin, Parr, Parikh, Orozco, Gupta, Rosen, Konidaris, "Robot Task Planning Under Local Observability", ICRA 2024, pp. 1362–1368, DOI 10.1109/ICRA57147.2024.10610876** [V-ABS] — [researchr](https://researchr.org/publication/MerlinPPOGR024/bibtex); [NSF-PAR](https://par.nsf.gov/biblio/10498003).
  - Modela incerteza sobre atributos em nível de objeto com observabilidade local (sensor de alcance limitado) e sub-rotinas para buscar e observar objetos; aplicado em robô móvel [V-ABS].
  - Procedimento em 3 estágios (resumo secundário): tentar resolver só com objetos observados; senão, gerar conjunto de objetos candidatos que, se observados, viabilizariam um plano; executar [V-ABS, fonte secundária].
  - Segundo LIOS: separa ações no espaço conhecido das ações de busca que "incrementally expand the robot's envelope of observability"; usa estratégia gulosa "front-loaded" que localiza todos os objetos relevantes antes de progredir; custo de busca "pessimista" [V-PDF, via LIOS] — [LIOS](https://arxiv.org/abs/2602.11468).
  - [NV] Garantias formais e benchmarks: PDF bloqueado (cs.brown.edu/~gdk/pubs/lomdps.pdf).
- **Object scouting — Merlin, Paulius, Konidaris, "Least commitment planning for the object scouting problem — preliminary results", 2nd CoRL Workshop on Learning Effective Abstractions for Planning, 2024** [V-ABS, via citação] — [LIOS refs](https://arxiv.org/abs/2602.11468). Problema = (1) como achar rápido objetos ausentes, (2) quais objetos buscar, (3) quando buscar durante a execução [V-PDF, definição dada em LIOS]. Abordagem de planejamento de ordem parcial/least commitment [NV — PDF bloqueado].
- **LIOS — Arnob, Merlin, Paudel, Hedegaard, Konidaris, Stein, "Effective Task Planning with Missing Objects using Learning-Informed Object Search", arXiv 2602.11468 (fev/2026)** [V-PDF] — [arXiv](https://arxiv.org/abs/2602.11468).
  - Robô conhece layout, containers e o conjunto de objetos existentes; localização dos objetos O_MISS desconhecida; busca revela conteúdo de containers não buscados (estático, pontos de coleta fixos ≈ testbed da tese).
  - Ponte entre níveis: ação PDDL `find(?obj ?start ?target)` **tratada como determinística** (efeitos: holding obj, rob-at target) com custo = custo esperado Q^{π_o} de uma política de busca, calculado por equação de Bellman com P_FOUND aprendido (rede sobre embeddings Sentence-BERT, 500 mapas ProcTHOR); só 8 containers usados para limitar profundidade.
  - Variáveis de estado de objetos não vistos tratadas **otimisticamente**, com replanejamento se precondições falharem.
  - Alega planejamento "sound, and complete" no resumo — **sem teorema formal no texto lido**.
  - Planejador: FastDownward, FF-ASTAR2 (inadmissível). Cenários: Deliver 3-Object, Breakfast, Coffee, Breakfast+Coffee, Any-of-Three, 100 trials cada; LIOS isolado −59,9% custo vs greedy em 200 trials; robô Spot real com 9 containers.
  - Limitações declaradas: busca um objeto por vez (sem busca oportunista), supõe conhecer quais objetos existem e mapa com containers.
- **Stein et al. (aprendizado sobre subobjetivos em ambientes não mapeados)** — base do cálculo de custo esperado do LIOS ("Inspired by the planning approach of Stein et al. [40] in the space of point-goal navigation in unmapped environments") [V-PDF, via LIOS] — [LIOS](https://arxiv.org/abs/2602.11468). [NV] referência exata: Stein, Bradley, Roy, "Learning over Subgoals for Efficient Navigation of Structured, Unknown Environments", CoRL 2018. Bradley et al. (LTL + revelar espaço não visto) faz busca de política completa sobre ações estocásticas e "scales poorly" segundo LIOS [V-PDF, via LIOS].
- **Tru-POMDP — Tang, He, Huang, Xiao, Lu, Cai, NeurIPS 2025 (arXiv 2506.02860)** [V-PDF] — [arXiv](https://arxiv.org/abs/2506.02860).
  - Estado = (grafo de cena G_s com objetos visíveis e ocultos, hipótese de meta p_s); observação determinística = Visible(G_s); objetos em áreas fechadas ocultos; objetos estáticos exceto pelas ações do robô.
  - Crença = partículas geradas por LLM em "Tree of Hypotheses" (3 níveis: objetos-alvo, metas de colocação, localizações iniciais — cada objeto invisível consultado **independentemente**); filtragem bayesiana por eliminação + reabastecimento por LLM.
  - Planejador DESPOT (com garantias assintóticas citadas) + espaço de ações dinâmico + rollout em C++ gerado por LLM. RoboCasa, 5 cozinhas, até 40 áreas (29 fechadas), 300 tarefas; baselines ReAct, Reflexion, LLM-MCTS.

### Inferences
- A tese se diferencia de toda a linha (b) em quatro eixos simultâneos: (1) conhecimento **qualitativo de 3 valores** em vez de distribuições; (2) fator oculto é uma **teoria lógica completa** e não localizações de objetos; (3) regras Υ sobre o gerador de mundos para inferir fatos não observados; (4) compilação a **FOND** (contingente qualitativo) em vez de POUCT/DESPOT.
- O análogo formal mais próximo do "custo soma vs produto" é o par OO-POMDP/COS-POMDP: OO-POMDP troca produto por soma **entre objetos** (independência), COS-POMDP prova que a redução preserva políticas ótimas. A tese troca produto por soma **entre níveis** (geométrico × simbólico) — é uma fatoração ortogonal, e vale citar COS-POMDP como modelo de como provar que a redução não perde otimalidade.
- MOMDP/π-MOMDP **não** produzem soma: a representação continua #S_v × #B_h (produto, verificado em π-MOMDP). A tese precisa da hipótese adicional "dinâmica de x independente de c + eventos fixos" para passar a soma — isso deve ser destacado como o passo além do MOMDP.
- A ação `find` do LIOS é o análogo mais próximo dos "eventos fixos" como ponte entre níveis: encapsula a parte geométrica/estocástica numa ação determinística com custo agregado. Diferença: LIOS usa custo esperado probabilístico e PDDL determinístico (otimista + replanejamento), enquanto a tese mantém ramificação contingente (FOND) sobre Π.
- O experimento do π-MOMDP (grid com posição conhecida, alvos em posições conhecidas, identidade oculta estática) é praticamente um caso degenerado do testbed da tese — bom baseline conceitual/qualitativo.

### Gaps
- PDFs de Ong et al. (RSS 2009/IJRR 2010), LOMDP (ICRA 2024) e object scouting não puderam ser lidos (hosts bloqueados na rede da sessão: roboticsproceedings.org, cs.brown.edu, comp.nus.edu.sg). Não confirmei: forma exata de T_X no MOMDP, benchmarks/números, garantias do LOMDP.
- Não verifiquei números experimentais do OO-POMDP de Wandzel et al. (só resumo).
- Não cobri sistematicamente POMDPs híbridos contínuo-discretos (Brunskill et al.; BHPN; Garrett et al. 2020) além de citações indiretas.
- Os candidatos 2026 listados no protocolo (2604.14965, 2611.15964, 2603.04705, 2611.16213) não foram lidos.

---

## Q2. Quais trabalhos declaram suposição equivalente a "o fator oculto não afeta a dinâmica de movimento" ou "independência entre objetos"?

### Takeaway
"Independência de objetos" é declarada explicitamente em OO-POMDP, 3D-MOS e HOO-POMDP (e como independência condicional de observações em COS-POMDP); "pose do robô observável e dinâmica do robô independente dos objetos" aparece implicitamente (via modelo de transição) em 3D-MOS, COS-POMDP, HOO-POMDP e π-MOMDP, mas **nenhum trabalho lido a enuncia como hipótese estrutural nomeada** nem a explora para decompor o custo entre níveis; Inter-POMDP e HOO-POMDP (caminhos bloqueados) a violam deliberadamente.

### Cited Findings
- HOO-POMDP: "we make an object independence assumption... P(z_i|s_j,z_j,s_i)=P(z_i|s_i)... P(s'_i|s_i,s_j,a)=P(s'_i|s_i,a)"; pose do robô muda deterministicamente [V-PDF] — [arXiv 2412.01348](https://arxiv.org/abs/2412.01348).
- 3D-MOS: adota a independência de objetos do OO-POMDP "for the same computational reason"; "The robot state is assumed to be observable"; objetos estáticos Pr(s'_i|s,a)=1(s'_i=s_i); robô muda por "domain-specific stochastic dynamics function" que não envolve objetos [V-PDF] — [arXiv 2005.02878](https://arxiv.org/abs/2005.02878).
- COS-POMDP: "a common conditional independence assumption in object search is made... z_i is conditionally independent of the observations and locations of all other objects given its location and the robot state"; "The objects are assumed to be static. Actions a_m ∈ A_m change the robot state... according to T_m" [V-PDF] — [arXiv 2110.09991](https://arxiv.org/abs/2110.09991).
- COS-POMDP critica: "existing POMDP-based approaches assume object independence for scalability" [V-PDF] — idem.
- Inter-POMDP: "departing from the independence assumption in OO-POMDP"; critica 3D-MOS por "assumes object independence"; obstáculos desconhecidos geram incerteza de trajetória e colisões [V-PDF] — [arXiv 2607.10437](https://arxiv.org/abs/2607.10437).
- π-MOMDP: no experimento, "The moves of the robot are deterministic" e a posição é perfeitamente conhecida; o estado oculto (identidade dos alvos) só entra na observação e na preferência [V-PDF] — [arXiv 1309.6826](https://arxiv.org/abs/1309.6826).
- Tru-POMDP: localização inicial de cada objeto invisível é inferida "independently, enabling parallelization" [V-PDF] — [arXiv 2506.02860](https://arxiv.org/abs/2506.02860).
- LIOS: find busca "one object at a time" e P_FOUND é estimado por objeto/container separadamente (independência implícita entre objetos) [V-PDF] — [arXiv 2602.11468](https://arxiv.org/abs/2602.11468).

### Inferences
- A hipótese da tese "dinâmica de x não depende de c" corresponde, nessa literatura, à combinação (robô observável) + (transição do robô sem argumento de objetos) — sempre presente mas nunca nomeada. A tese pode reivindicar que **nomeia e explora** essa hipótese para obter a decomposição aditiva, o que esses trabalhos não fazem (eles ainda planejam no produto via POUCT sobre (s_r, crença)).
- Casos de violação documentados (obstáculos ocultos no Inter-POMDP; caminhos bloqueados por objetos no HOO-POMDP) servem como exemplos concretos do que fica **fora** do escopo da tese.
- [NV] Em Ong et al. o MOMDP geral permite T_X depender de y; se confirmado, a tese é estritamente um subcaso com mais estrutura.

### Gaps
- Não encontrei trabalho que formalize "independência entre fator geométrico e fator simbólico" como em "transition-independent" Dec-MDPs aplicada a um só agente; não fiz busca específica por "transition independence" / "factored POMDP with independent components" (sugestão de próxima busca).

---

## Q3. Algum trabalho usa regras conhecidas sobre o gerador do mundo (priors como restrições lógicas) para inferir fatos não observados?

### Takeaway
Não nos trabalhos lidos: todos codificam conhecimento prévio como **priors probabilísticos** (correlações espaciais, P_FOUND aprendido, relações por LLM, hipóteses por LLM, linguagem humana), nunca como restrições lógicas que permitam dedução de fatos não observados. O mais próximo são as correlações binárias Close/Far (quase determinísticas) do COS-POMDP e a eliminação de partículas inconsistentes do Tru-POMDP.

### Cited Findings
- COS-POMDP: correlação dada como "factored form of that distribution... C_i(x_i,x_target)=Pr(x_i|x_target)"; nos experimentos, modelo binário Close/Far com valores 0/1 em função de distância esperada d(i,target) (aproxima uma restrição lógica); ablação com correlações estimadas/erradas mostra degradação [V-PDF] — [arXiv 2110.09991](https://arxiv.org/abs/2110.09991).
- Inter-POMDP: relações C_oo, C_of = probabilidades condicionais geradas por LLM + mapa de memória [V-PDF] — [arXiv 2607.10437](https://arxiv.org/abs/2607.10437).
- LIOS: P_FOUND por rede neural treinada em 500 mapas ProcTHOR [V-PDF] — [arXiv 2602.11468](https://arxiv.org/abs/2602.11468).
- Tru-POMDP: hipóteses do LLM com pesos de confiança; observação determinística elimina partículas inconsistentes (forma de consistência lógica, mas sobre amostras) [V-PDF] — [arXiv 2506.02860](https://arxiv.org/abs/2506.02860).
- OO-POMDP: linguagem humana atualiza a crença inicial [V-ABS] — [H2R blog](https://h2r.cs.brown.edu/2019/06/).
- π-MOMDP: usa possibilidade para modelar "total ignorance" sem prior frequentista — motivação próxima ao "unknown" da tese, mas sem regras [V-PDF] — [arXiv 1309.6826](https://arxiv.org/abs/1309.6826).

### Inferences
- O uso de Υ (regras do gerador) + Π (3 valores) para **deduzir** fatos não observados parece ser contribuição distintiva da tese em relação a esta linha. O paralelo correto está na literatura de planejamento contingente/conformante com invariantes e estado inicial em CNF (p.ex., tradução K-/contingente de Albore, Palacios & Geffner; belief tracking de Bonet & Geffner) — [NV], fora do escopo desta rodada e provavelmente coberto por outro pesquisador.
- O modelo Close/Far do COS-POMDP mostra que correlações quase-lógicas já ajudam busca; a tese pode argumentar que regras lógicas são o caso limite (probabilidades 0/1) com a vantagem de inferência exata e sem necessidade de estimar parâmetros.

### Gaps
- Não busquei especificamente "logical priors", "commonsense constraints", "Markov logic object search", "answer set programming object search" (p.ex., trabalhos de Shiqi Zhang com P-log/ASP + POMDP, como Amiri, Chandan & Zhang RA-L 2022 citado no Inter-POMDP) — candidatos claros para busca complementar [NV].

---

## Q4. O que explicitamente NÃO é coberto por esta linha (lacunas)?

### Takeaway
Nenhum trabalho lido combina: crença qualitativa de 3 valores, fator oculto como teoria lógica com regras de geração, planejamento contingente FOND com garantias de solução forte/forte-cíclica, e decomposição aditiva de custo entre níveis com eventos fixos. As limitações declaradas pelos próprios autores apontam para dependências entre objetos, objetos/classes desconhecidos, busca oportunista e precondições de objetos não vistos.

### Cited Findings
- HOO-POMDP: independência falha em ambientes desordenados; não lida com classes desconhecidas; trabalho futuro "partially relax our object independence assumption" [V-PDF] — [arXiv 2412.01348](https://arxiv.org/abs/2412.01348).
- 3D-MOS: independência "may discard useful object dependence information"; não raciocina sobre geometria do objeto; rollout heurístico sacrificaria otimalidade [V-PDF] — [arXiv 2005.02878](https://arxiv.org/abs/2005.02878).
- COS-POMDP: futuro — outros modelos de correlação, abrir containers, objetos dinâmicos, robô real [V-PDF] — [arXiv 2110.09991](https://arxiv.org/abs/2110.09991).
- LIOS: um objeto por vez, sem busca concorrente/oportunista; estado de objetos não vistos tratado otimisticamente; supõe saber quais objetos existem e mapa de containers [V-PDF] — [arXiv 2602.11468](https://arxiv.org/abs/2602.11468).
- Inter-POMDP: futuro — 3D, manipulação, ações contínuas via POMCPOW; detecção perfeita assumida [V-PDF] — [arXiv 2607.10437](https://arxiv.org/abs/2607.10437).
- π-MOMDP: qualitativo pode ser inadequado quando há informação probabilística; versão pessimista sem prova de otimalidade [V-PDF] — [arXiv 1309.6826](https://arxiv.org/abs/1309.6826).
- Tru-POMDP: overhead de múltiplas chamadas a LLM [V-PDF] — [arXiv 2506.02860](https://arxiv.org/abs/2506.02860).

### Inferences
- Lacunas que a tese ocupa: (i) incerteza **qualitativa** com dedução lógica (nenhum dos trabalhos de busca); (ii) **garantias** de corretude/completude do plano contingente (só COS-POMDP tem teorema, e é de equivalência de modelos, não de completude do planejador; LIOS alega "sound and complete" sem prova no texto); (iii) **decomposição aditiva** formal entre nível geométrico e simbólico (todos planejam conjuntamente via MCTS sobre estado abstrato + crença); (iv) mundo oculto como teoria (fatos relacionais arbitrários, não só posições de objetos).
- Lacunas que a tese também **não** cobre e deve declarar (pois a literatura aborda): fator oculto que afeta movimento (obstáculos ocultos — Inter-POMDP; bloqueios — HOO-POMDP), objetos movidos pelo agente (rearranjo — HOO-POMDP, Tru-POMDP), percepção ruidosa (todos os POMDPs com TP/FP), custos esperados/otimização probabilística (LIOS, COS-POMDP), objetos/classes desconhecidos de mundo aberto (Tru-POMDP), dependências entre objetos (COS-POMDP, Inter-POMDP).
- Comparação experimental natural: LIOS (find determinístico + replanejamento otimista) e LOMDP (busca front-loaded pessimista) são baselines conceituais diretos para o testbed de pontos de coleta fixos com conteúdo oculto.

### Gaps
- Não verifiquei se LOMDP/object scouting têm garantias formais (PDF bloqueado) — crítico, pois é o trabalho mais próximo em espírito (planejador clássico + expansão de observabilidade).
- Não verifiquei se existe trabalho 2023–2026 combinando FOND/contingente com busca de objetos em robótica (busca específica sugerida: "contingent planning object search", "FOND robot search", "qualitative belief object search").
