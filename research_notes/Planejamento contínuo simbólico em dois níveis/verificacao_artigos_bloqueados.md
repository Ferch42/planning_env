# Verificação de afirmações em artigos antes inacessíveis (MOMDP, LOMDP, object scouting, BHPN, Minecraft, abstração de estados, subgoals aprendidos, CFP ICAPS 2027)

Legenda: **[VERIFICADO]** = texto primário lido (PDF/HTML baixado e lido neste levantamento); **[NÃO VERIFICADO]** = texto primário não obtido.
Contexto da tese: posição x totalmente observável, cuja dinâmica não depende de um fator simbólico oculto e estático c; eventos fixos são a única ponte; conhecimento qualitativo trivalorado; FOND sobre conhecimento.

## Q1. MOMDP — Ong, Png, Hsu, Lee (RSS 2009; IJRR 2010)

### Takeaway
[VERIFICADO — RSS 2009 (roboticsproceedings.org) e preprint da versão IJRR ("TO APPEAR IN International Journal of Robotics Research", obtido em comp.nus.edu.sg/~leews/publications/tro09momdp.pdf; o link ijrr10momdp.pdf deu 404)]. No MOMDP, **x' pode depender explicitamente do fator oculto y** (T_X(x,y,a,x') = p(x'|x,y,a)), e **y pode mudar** (T_Y(x,y,a,x',y')). Nos benchmarks (Tag) o fator oculto é a posição de um alvo móvel. Isso difere da tese, em que x' não depende de c e c é estático. Ganhos: de cerca de 3,5x (Tag(29)) a cerca de 39x (Tag(55)) mais rápido que o SARSOP no RSS; no IJRR, o SARSOP fica sem memória em RockSample(11,11) e (12,11).

### Cited Findings
- Definição (RSS 2009, Seç. III-A): "Formally a MOMDP model is specified as a tuple (X, Y, A, O, T_X, T_Y, Z, R, γ). The conditional probability function T_X(x, y, a, x') = p(x'|x, y, a) gives the probability that the fully observable state variable has value x' if the robot takes action a in state (x, y), and T_Y(x, y, a, x', y') = p(y'|x, y, a, x') gives the probability that the partially observable state variable has value y' if the robot takes action a in state (x, y) and the fully observable state variable has value x'." — [Ong et al., RSS 2009](https://www.roboticsproceedings.org/rss05/p26.pdf)
- A mesma definição aparece literalmente no IJRR (Seç. 3, "Mixed Observability MDPs"): "T_X(x, y, a, x') = p(x'|x, y, a) … T_Y(x, y, a, x', y') = p(y'|x, y, a, x')". — [Ong et al., preprint IJRR](https://www.comp.nus.edu.sg/~leews/publications/tro09momdp.pdf)
- Logo, x' depende de y **em geral** e y é **dinâmico** em geral. Um fator oculto estático é apenas um caso particular, não uma suposição do modelo. No Tag (IJRR Seç. 5.1): "In Tag, the robot's goal is to follow a target that intentionally moves away." A posição do alvo é o y e muda a cada passo. No RockSample, y são os valores das rochas (na prática estáticos). — [preprint IJRR](https://www.comp.nus.edu.sg/~leews/publications/tro09momdp.pdf)
- Espaço de crenças (RSS, III-A): "B = ∪_{x∈X} B_Y(x) … while B has |X||Y| dimensions … each B_Y(x) has only |Y| dimensions." — [RSS 2009](https://www.roboticsproceedings.org/rss05/p26.pdf)
- Nota de rodapé (RSS): "A MOMDP can be regarded as an instance of dynamic Bayesian network (DBN). Following the DBN methodology, we could factor x or y further, but this may lead to difficulty in value function representation." — [RSS 2009](https://www.roboticsproceedings.org/rss05/p26.pdf)
- Algoritmo: modificação do SARSOP (point-based). IJRR Seç. 4.3: "the new algorithm provides the same theoretical guarantee as the original SARSOP algorithm". — [preprint IJRR](https://www.comp.nus.edu.sg/~leews/publications/tro09momdp.pdf)
- Resultados, RSS 2009 Tabela I (tempo em s, MOMDP vs SARSOP, recompensas equivalentes):
  - Tag(29): |X|=30, |Y|=29, |S|=870 — 4,7 vs 16,5
  - Tag(55): |S|=3.080 — 19 vs 736
  - RockSample(7,8): |X|=50, |Y|=256, |S|=12.545 — 160 vs 810
  - RockSample(10,10): |S|=102.401 — 318 vs 1589
  - RockSample(11,11): |X|=122, |Y|=2.048, |S|=247.809 — 188 vs 1369; "SARSOP never reached the same reward level attained by the MOMDP algorithm within the time limit"
  - AUV Navigation: |X|=96, |Y|=141, |S|=13.536 — 124 vs 409

  — [RSS 2009](https://www.roboticsproceedings.org/rss05/p26.pdf)
- Resultados, IJRR (Tabela 1):
  - acrescenta TwoRobotTag(24), |S|=14.400: MOMDP 1636 s; SARSOP 4095–7200 s
  - acrescenta RockSample(12,11), |S|=294.913
  - RockSample(11,11): MOMDP 103 s; SARSOP 1369 s, que "ran out of memory"
  - AUV: MOMDP 112 s; SARSOP 3463 s

  Resumo do abstract: "our approach improves the performance of a leading point-based POMDP algorithm by many times." — [preprint IJRR](https://www.comp.nus.edu.sg/~leews/publications/tro09momdp.pdf)

### Inferences
- Se as notas da revisão dizem que "no MOMDP o fator oculto é estático" ou que "x não depende de y", **é preciso corrigi-las**. O MOMDP é mais geral nos dois aspectos. A estrutura da tese (T_X independente de c; c estático) é um **caso especial estrito** do MOMDP, e é justamente esse caso que permite tratar c só por meio de eventos.
- O ganho do MOMDP vem só da redução dimensional (crença sobre Y para cada x). Ele não explora independência T_X ⟂ y nem estaticidade de y.

### Gaps
- Não obtive o PDF da versão publicada no IJRR (link 404), só o preprint "to appear". Por isso as páginas citadas são seções, não as páginas da revista. O link adacomp.comp.nus.edu.sg (rss09.pdf) falhou duas vezes (conexão interrompida) e ficou inacessível.

## Q2. LOMDP — Merlin, Parr, Parikh, Orozco, Gupta, Rosen, Konidaris, "Robot Task Planning Under Local Observability" (ICRA 2024, pp. 1362–1368)

### Takeaway
[VERIFICADO — PDF em cs.brown.edu/~gdk/pubs/lomdps.pdf]. **O termo "envelope of observability" não aparece no artigo.** O texto fala de "envelope of mapped space" (SLAM, na conclusão), e o artigo de object scouting fala de "envelope of known objects" e "envelope of known space". O LOMDP é uma subclasse de OO-POMDP com quatro suposições: sensores de alcance limitado, linha de visada, subrotinas observe/find e "manipulation requires observation", com objetos estáticos e um único agente. O mapa é considerado resolvido por SLAM. Não há teorema formal de completude. A garantia é argumentativa: find sempre encontra algum objeto novo, e repetir find sobre o mesmo alvo acaba por observá-lo.

### Cited Findings
- Definição (Seç. III): LOMDP é "a subclass of OO-POMDPs in which four assumptions hold":
  1. "Sensors are range limited";
  2. "Sensors are line-of-sight";
  3. "The robot is equipped with two subroutines: observe … and find, which searches the entire domain for an object";
  4. "Manipulation requires observation, which holds throughout the manipulation; also, objects are static and no other agents modify the world. Hence, once an object attribute has been observed, it remains so."

  — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Tupla: "A LOMDP is a tuple: (S, A, O, Ω, L, R, T, γ) … the locality function L—is novel to LOMDPs." Observações determinísticas: "each object is either accurately observed or not observed at all. The observation space is therefore Ω = S_r × {S_o1 ∪ φ} × ... × {S_on ∪ φ}". Localidade: "L(i, v) = {s ∈ S | O(i) = s_oi ∧ (s_oi = v)}". — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Mapa conhecido (Seç. III): "Assuming that the robot has mapped the kitchen using SLAM [2]—thereby resolving uncertainty to do with the map—the remaining uncertainty is all over object attributes." — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Estático (Intro): "in a (static, single-robot) LOMDP, an observed object is never subject to state uncertainty again." — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Comparação com MOMDP (Seç. II): "each factor is always either fully or partially observable and cannot change from one to the other, whereas in LOMDPs objects transition from unobserved to fully observed as they are sensed." — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Propriedades/garantias (Seç. IV): "a robot can always observe some new object using the find observe subroutine … an observed object stays observed". Também: "since all occluders are eventually observed, repeatedly calling the subroutine with the same target will eventually result in its observation." Algoritmo 1: um laço de MDP_plan sobre os objetos observados, depois next_target e find_observe. Não há prova formal de completude ou otimalidade. — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Objetos desconhecidos: "we can simply replace the unobserved object list with a list of object classes". — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Experimentos (Seç. V): "two deterministic domains"; Fast Downward é o planejador Markoviano. O domínio é PBJ (sanduíche), com armários tratados como pilhas. Os baselines são OO-POMCP e um MDP totalmente observável. Tabela I (100 trials, limite de 5 min):
  - 10 objetos / 5 armários: POMDP 265,7 s; MDP 8,3 s; LOMDP 3,9 s.
  - 15 objetos / 10 armários: sucesso POMDP 0%; MDP 53%; LOMDP 93%; LOMDP-H 97,1%; LOMDP-PR 98,6%; LOMDP-HPR 95%.

  Robô real: Spot fazendo café (duas xícaras ocultas e uma distratora). — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Analogia com SLAM (Seç. VI): "just as SLAM builds an envelope of mapped space around the robot that is suitable for use by a navigation planner, so should the robot build a collection of observed objects that are suitable for input to a manipulation planner". — [Merlin et al. 2024](https://cs.brown.edu/~gdk/pubs/lomdps.pdf)
- Antecessor: "Locally Observable Markov Decision Processes", workshop do ICRA 2020 (Merlin, Parikh, Rosen, Konidaris). — [Página de publicações de Konidaris](https://cs.brown.edu/~gdk/publications.html)

### Inferences
- Se as notas atribuem a Merlin et al. a definição de um "envelope of observability", isso precisa ser reformulado. O conceito existe de forma informal ("envelope of mapped space"; no artigo de scouting, "envelope of known objects"), mas não como termo definido.
- O LOMDP é o paralelo mais próximo da tese: mundo estático, observação determinística que é exata ou nula, e conhecimento monotônico ("once observed, it remains so"). As diferenças são duas. No LOMDP a incerteza é sobre atributos de objetos, a observação depende da localidade do robô e o planejamento é replanejamento guloso. Na tese o fator é simbólico oculto, a ponte são eventos fixos e o planejamento é FOND.

### Gaps
- Não há versão arXiv (busca sem resultado). O PDF do workshop de 2020 (eric-rosen.github.io) falhou no download.

## Q3. Object scouting — Merlin, Yang, Konidaris, Paulius, "Least Commitment Planning for the Object Scouting Problem"

### Takeaway
[VERIFICADO — PDF em cs.brown.edu/~gdk/pubs/scouting_pop.pdf]. **Correção de venue e autoria:** a página de Konidaris lista o artigo como **IROS 2025, pp. 21004–21010**, com os autores M. Merlin, **Z. Yang**, G. D. Konidaris e D. Paulius. Não encontrei registro de uma versão em workshop do CoRL 2024. O artigo propõe o SPOP (Scouting Partial-Order Planner), uma extensão do POP de Weld que usa objetos de Skolem e ações find/resolve, e o compara ao planejador LOMDP anterior (SFD).

### Cited Findings
- Venue: "M. Merlin, Z. Yang, G.D. Konidaris, and D. Paulius. Least Commitment Planning for the Object Scouting Problem. In Proceedings of the 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems, pages 21004-21010, October 2025." — [Página de publicações de Konidaris](https://cs.brown.edu/~gdk/publications.html)
- Definição do problema (Intro): "In the object scouting problem, a robot must find, localize, and state estimate the objects relevant to solving its task." — [Merlin et al. 2025](https://cs.brown.edu/~gdk/pubs/scouting_pop.pdf)
- Envelope: "The result is a model in which the robot actively constructs an envelope of known objects within which it can use an efficient Markov task-level planner. This is analogous to the way that SLAM constructs an envelope of known space within which path planning is effective." — [Merlin et al. 2025](https://cs.brown.edu/~gdk/pubs/scouting_pop.pdf)
- Abordagem (abstract): SPOP "exploits the characteristics of partial order and regression planning to plan around knowledge gaps the robot may have about the existence, location, and state of relevant objects". Seç. III-B: quando a única ação que satisfaz um predicado usa objetos de Skolem, o SPOP "inserts a resolve action (A_resolve) linked to pred, denoting that there is a possible future subplan to resolve once more information is gathered" e cria uma ação find para cada objeto de Skolem. Usa ainda "link reinforcement": links causais ameaçados são adicionados ao objetivo do subplano resolve. — [Merlin et al. 2025](https://cs.brown.edu/~gdk/pubs/scouting_pop.pdf)
- Experimentos (Seç. IV):
  - Domínio RoboHome, puramente simbólico, com objetivos como grilled cheese, omelet, coffee, set table e find my phone. Os priors têm de 3 a 6 locais possíveis por objeto, um deles com cerca de 65%.
  - PBJ com até 10 armários e 100 objetos.
  - AI2THOR com 50 trials por tarefa. Exemplo de café: SPOP-PR 40,66 s e 11,98 ações; SFD-PR 66,97 s e 19,30 ações.

  Resultado: "both versions of SPOP consistently outperform the baseline methods in average computation time and average plan length". Exceção: no PBJ com 10 armários e 100 objetos, o SFD é ligeiramente mais rápido. — [Merlin et al. 2025](https://cs.brown.edu/~gdk/pubs/scouting_pop.pdf)
- Suposição: "We assume that a single instance of every object type is present". — [Merlin et al. 2025](https://cs.brown.edu/~gdk/pubs/scouting_pop.pdf)

### Inferences
- A citação deve ser corrigida para IROS 2025 (com Z. Yang), a não ser que a nota se refira a um pôster de workshop que eu não localizei.
- Não há garantias formais de completude.

### Gaps
- Não confirmei se houve apresentação prévia em workshop do CoRL 2024. A busca não mostrou essa versão, e o PDF não indica a venue.

## Q4. BHPN — Kaelbling & Lozano-Pérez, "Integrated task and motion planning in belief space" (IJRR 2013)

### Takeaway
[VERIFICADO — PDF em lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf]. A crença é representada no nível simbólico por **fluentes cujo significado é um teste sobre o estado de crença** (BLoc, BVLoc, MLLoc, BV, ModeNear, BVRelPose, BClearX, BContents, BHolding). Não há predicados "know" trivalorados. Os fluentes são limiares de probabilidade com parâmetro ε. Os níveis geométrico e simbólico se ligam por regressão (pre-image backchaining) hierárquica (HPN) e por "generators" geométricos. A dinâmica de crença é **determinizada**: só se formalizam as observações favoráveis e assume-se a observação mais provável. A execução é em malha fechada com replanejamento. A garantia é fraca: a completude vale para domínios determinísticos finitos (remetendo a trabalho anterior), e no caso probabilístico só há alcance eventual se cada plano tiver probabilidade de sucesso finita. O mundo é estático: objetos só se movem quando estão na garra.

### Cited Findings
- Fluentes sobre crença (Seç. 4.1.2): "The meaning of a fluent f is defined by specifying a test, τ_f : args, b → {true, false} … A ground fluent … then denotes a subset of all possible belief states". Exemplos:
  - "BLoc(l, ε): the object is believed to be located in location l with probability at least 1 − ε: τ_BLoc((l, ε), b) := Pr_b(S = l) ≥ 1 − ε"
  - "BVLoc(ε): the value of the location of the object is believed with probability greater than 1−ε … Note that this fluent does not commit to which location the object is in."

  — [Kaelbling & Lozano-Pérez 2013](https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf)
- Domínio pick-and-place (Seç. 5.2.2): BVRelPose(o1,o2,ε,δ), "BClearX(r, x, ε): true if region r is known with confidence 1 − ε to be clear of obstacles", BHolding, BContents. — [K&LP 2013](https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf)
- Determinização (Seç. 1.1): "apply the hpn approach to interleaved planning and execution, but in the space of beliefs, using a determinized version of the belief-space dynamics". Seç. 4.1.3: "We do not need to characterize the complete dynamics of the belief state … we only go on to formalize the effects of cases 1 and 4" (os casos em que a probabilidade da localização-alvo aumenta). Seç. 4.3.2: "Under the assumption of getting the most likely observation, the regression of any ModeNear fluent under an observation action is that same fluent, unchanged." — [K&LP 2013](https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf)
- Ligação simbólico–geométrico (Intro/Seç. 3.2.1): "We take direct advantage of this analogy and use logical predicates to specify properties of belief states, as our earlier hpn approach does for properties of geometric configurations. Pre-image backchaining allows the construction of high-level plans". Sobre generators: "We use generators: functions that make use both of constraints from the goal and heuristic information from the starting state to make choices from these infinite domains". — [K&LP 2013](https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf)
- Garantias (fim da Seç. 3.1.3): "For finite deterministic environments, Kaelbling and Lozano-Pérez [2012a] state conditions … that guarantee completeness of hpn … In the probabilistic case, as long as each plan that is constructed has a finite probability of success, then eventually a goal state will be reached." — [K&LP 2013](https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf)
- Estado oculto estático (Seç. 2.1): "The world state is not dynamic, in the sense that objects are always at rest unless they are in the robot's gripper and the robot is moving." Seç. 4.3.1: a regressão de BV assume "the dynamics of X are stationary (that is, that the value of X does not change as a result of the observation action)". — [K&LP 2013](https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf)
- Representação de crença (Seç. 2.3): "we represent the distribution over their poses, together with the base pose of the robot, using a full joint Gaussian distribution", atualizada por UKF. A existência de objetos é parcialmente conhecida: "the robot knows of the existence of some (but not necessarily all) objects". — [K&LP 2013](https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf)

### Inferences
- O BHPN é um exemplo de "conhecimento como fluentes simbólicos", mas os fluentes são **probabilísticos com limiar** e a dinâmica é determinizada e otimista. Não é FOND sobre conhecimento. A tese pode se posicionar como alternativa: conhecimento qualitativo trivalorado com ramificação não determinística explícita sobre o resultado da observação. O BHPN modela só os desfechos favoráveis e depende do replanejamento.

### Gaps
- Não extraí números de experimentos (não foi pedido explicitamente). Os experimentos são demonstrações com o PR2 e em simulação.

## Q5. Wichlacz, Torralba, Hoffmann, "Construction-Planning Models in Minecraft" (HPlan@ICAPS 2019)

### Takeaway
[VERIFICADO — PDF em homes.cs.aau.dk/~alto/papers/whtn19.pdf]. O modelo é **totalmente observável e determinístico**. O mundo é uma grade 3D completamente conhecida, e não há posição nem inventário do agente. O artigo não trata de observabilidade parcial. Os planejadores usados são LAMA (PDDL), PANDA (HTN com busca heurística e FF) e SHOP2 (DFS). Casas de 3×3×3 até 9×9×9 são resolvidas em segundos de busca. O gargalo é a grounding quando o mundo cresce.

### Cited Findings
- Modelo (Scenario Design): "We model the Minecraft environment as a 3D grid, where each location is either empty or has a block of a number of types: wood, stone, or dirt." Também: "we avoid encoding the position of the agent and assume that all positions are always reachable. We also assume Minecraft's creative mode". — [Wichlacz et al. 2019](https://homes.cs.aau.dk/~alto/papers/whtn19.pdf)
- Modelo PDDL: as ações são "put-block(?location, ?block-type) and remove-block(?location, ?block-type) … the precondition of put-block requires one of the adjacent locations of ?location to be non-empty". Há uma segunda variante com ações auxiliares (begin_wall, build_row_in_wall, finish_wall). — [Wichlacz et al. 2019](https://homes.cs.aau.dk/~alto/papers/whtn19.pdf)
- Configuração experimental: "For the classical planning models we use the LAMA planner … [PANDA] heuristic search with the FF heuristic … For SHOP2, we use the depth-first search configuration … time limit of 30 minutes and a memory limit of 2GB." — [Wichlacz et al. 2019](https://homes.cs.aau.dk/~alto/papers/whtn19.pdf)
- Resultados: "All planners scale well with respect to search time, solving problems of size up to 9×9×9 in just a few seconds." Também: "somewhat counterintuitively, the size of the world environment has a greater impact on these planners' performance than the size of the construction." No experimento 2 (casa fixa de 5×5×5, mundo crescendo), "the performance of SHOP2 is not affected at all". — [Wichlacz et al. 2019](https://homes.cs.aau.dk/~alto/papers/whtn19.pdf)
- Discussão: "current planners may struggle when the size of the world increases. This is a serious limitation in the Minecraft domain, where worlds with millions of blocks are not unrealistic." — [Wichlacz et al. 2019](https://homes.cs.aau.dk/~alto/papers/whtn19.pdf)

### Inferences
- Se as notas citam este artigo como exemplo de planejamento sob observabilidade parcial ou com mapa desconhecido no Minecraft, isso está **errado**. Ele serve só como referência de escala e grounding em grades 3D totalmente conhecidas.

### Gaps
- Os tamanhos exatos do mundo (gráficos de fatos e operadores) aparecem só em figuras. O texto diz que o mundo começa em 5×5×5 e cresce uma unidade em cada direção a cada três passos.

## Q6. Li, Walsh & Littman, "Towards a Unified Theory of State Abstraction for MDPs" (ISAIM 2006)

### Takeaway
[NÃO VERIFICADO — anytime.cs.umass.edu: o túnel do proxy se estabelece, mas a transferência falha (testado mais de 4 vezes, com intervalo maior que 30 s). URLs alternativas (sites de Lihong Li, Semantic Scholar) também falharam]. Só há confirmação secundária, de Abel, Hershkowitz & Littman (arXiv 1701.04113): o artigo define **cinco** tipos de funções de agregação, inclui φ_model e φ_Q*, e tem como resultado central que abstrações exatas desses tipos não perdem valor ótimo. Definições literais e o enunciado do teorema não foram verificados.

### Cited Findings
- "Li et al. [24] developed a framework for exact state abstraction in MDPs. In particular, the authors defined five types of state aggregation functions, inspired by existing methods for state aggregation in MDPs. We generalize two of these five types, φ_Q∗ and φ_model … when exact criteria are used our bounds indicate that no value is lost, which is one of core results of Li et al. [24]." — [Abel et al. 2016, arXiv 1701.04113 (fonte secundária)](https://arxiv.org/pdf/1701.04113)
- "part (c) is a repetition of the comment given by Li et al. [24] that Q∗ abstractions preserve the optimal value function." — [Abel et al. (secundária)](https://arxiv.org/pdf/1701.04113)
- Registro bibliográfico: ISAIM 2006, Fort Lauderdale, 4–6 jan. 2006. — [researchr](https://researchr.org/publication/LiWL06-0)

### Inferences
- Pela memória da literatura (não verificado aqui), os cinco tipos seriam φ_model (≈ bissimulação), φ_Q^π, φ_Q*, φ_a*, φ_π*, com a hierarquia φ_model ≼ φ_Q^π ≼ φ_Q* ≼ φ_a* ≼ φ_π*. Também pela memória, as quatro primeiras preservariam a política ótima sob Q-learning/planejamento e φ_π* não garantiria convergência do Q-learning ao ótimo. **Tratar como não verificado** até ler o original.

### Gaps
- O texto primário segue inacessível. É preciso confirmar no PDF os nomes exatos, a hierarquia (Teorema 2) e o resultado sobre otimalidade (Teorema 4).

## Q7. Stein, Bradley, Roy, "Learning over Subgoals for Efficient Navigation of Structured, Unknown Environments" (CoRL 2018, PMLR v87)

### Takeaway
[VERIFICADO — proceedings.mlr.press/v87/stein18a/stein18a.pdf]. Os priors sobre o espaço não visto entram por uma **rede neural supervisionada**. A rede prevê, para cada subgoal (fronteira entre espaço livre e desconhecido), a probabilidade de sucesso P_S, o custo de sucesso R_S e o custo de exploração R_E. Esses valores entram numa equação de Bellman fatorada e aproximada. As reduções de custo reportadas variam por ambiente (ver Cited Findings). O ambiente é estático e desconhecido.

### Cited Findings
- Abstract: "We generate a dynamic action set defined by the current map, factor the Bellman Equation in terms of these actions, and estimate terms, such as the probability that navigating beyond a particular subgoal will lead to a dead-end … demonstrate a 21% expected decrease in cost-to-go compared to standard optimistic planning techniques that rely on Dijkstra's algorithm". — [Stein et al. 2018](https://proceedings.mlr.press/v87/stein18a/stein18a.pdf)
- Suposição (Seç. 2): "Our objective is to minimize the expected cost of navigating a static, unknown environment." Aproximação: "the expected cost of the future states can be approximated using the current observed map m_t, subject to the restriction that the set of future actions is simply the current set of actions minus the action that was just chosen: A(b_{t+1}) = A(b_t) \ {a_t}". — [Stein et al. 2018](https://proceedings.mlr.press/v87/stein18a/stein18a.pdf)
- Uso dos priors (Seç. 2.2): "Rather than attempt to compute these terms, we learn them … we train a fully-connected neural network to take as input (1) a single sensor observation, a 256-element vector of LIDAR range measurements, (2) the 2D robot-frame position of the goal, and (3) the robot-frame position of the subgoal". — [Stein et al. 2018](https://proceedings.mlr.press/v87/stein18a/stein18a.pdf)
- Resultados (Seç. 3):
  - Guided maze, 1.200 trials: custo líquido "22.3% lower"; pela razão RANSAC 0,570, "43% lower".
  - Random forest, 1.000 trials: razão 1,006, custo total "only 2% higher".
  - Floor plans, 2.000 trials: custo líquido "12.5% lower"; pela razão RANSAC 0,784, "21% shorter".

  — [Stein et al. 2018](https://proceedings.mlr.press/v87/stein18a/stein18a.pdf)
- Limitações (Seç. 6): "We make an independence assumption between our actions so that our model does not capture the impact of information gathering actions … our neural network model returns only the maximum likelihood value for each learned subgoal property". — [Stein et al. 2018](https://proceedings.mlr.press/v87/stein18a/stein18a.pdf)

### Inferences
- A frase "redução de 21%" refere-se à razão RANSAC no conjunto floor plan. O custo líquido somado nesse ambiente cai 12,5%. Convém citar os dois números para não exagerar.

### Gaps
- Nenhuma.

## Q8. ICAPS 2027 — Call for Papers

### Takeaway
[VERIFICADO — página icaps27.icaps-conference.org/calls/cfp/, baixada em 2026-12-02]. **O CFP não contém nenhuma política sobre uso de IA generativa ou LLMs por autores ou revisores.** LLMs aparecem só como tópico de pesquisa. As regras de autores são: AAAI-27 Author Kit; 8+refs (long) ou 4+refs (short); double-blind; revisão recíproca; no máximo 10 submissões por autor; submissão pelo EasyChair. A política do AAAI-27 Author Kit sobre IA generativa não foi verificada.

### Cited Findings
- O único uso de LLM no CFP está nos tópicos: "Learning-based planning, including planning methods that use or integrate foundation models (LLMs, VLMs, VLAs, etc.)". Uma busca por "generative", "LLM", "language model" e "ChatGPT" no HTML não encontra outra ocorrência. — [ICAPS 2027 CFP](https://icaps27.icaps-conference.org/calls/cfp/)
- Datas: "Abstract submission deadline: December 7, 2026, 11:59 PM UTC-12; Paper submission deadline: December 14, 2026, 11:59 PM UTC-12; Author response period: February 4-8, 2027; Notification: February 26, 2027". — [ICAPS 2027 CFP](https://icaps27.icaps-conference.org/calls/cfp/)
- Formato: "We welcome submissions of both long (8 pages plus additional page(s) for references) and short (4 pages plus additional page(s) for references) papers … must be formatted using the AAAI-27 Author Kit, but must follow the ICAPS-27 page limits … Inclusion of the AAAI reproducibility checklist is not required." — [ICAPS 2027 CFP](https://icaps27.icaps-conference.org/calls/cfp/)
- Limite de submissões: "each author may be listed on at most 10 submissions to ICAPS-27". Revisão recíproca: "Each submission must have at least one author who serves on the ICAPS-27 Program Committee (PC) or Senior Program Committee (SPC), unless none of its authors meet the minimum qualifications". — [ICAPS 2027 CFP](https://icaps27.icaps-conference.org/calls/cfp/)
- Double-blind e arXiv: "We discourage authors from posting their manuscripts on arXiv.org or other similar repositories from two weeks before the submission deadline until the author notification deadline". — [ICAPS 2027 CFP](https://icaps27.icaps-conference.org/calls/cfp/)
- Trilha especial "Planning Under a Different Name"; conferência presencial em Columbia, SC, de 27/06 a 02/07/2027. O CFP tem uma seção de Reproducibility que exige hardware, limites, versões dos planejadores e mais. — [ICAPS 2027 CFP](https://icaps27.icaps-conference.org/calls/cfp/)

### Inferences
- Se as notas afirmam que o ICAPS 2027 tem uma política de IA generativa, isso não está no CFP. Pode haver uma política no AAAI-27 Author Kit ou no EasyChair, o que exige verificação à parte.

### Gaps
- Não abri o AAAI-27 Author Kit nem a página da trilha especial. O CFP só tem link externo para o EasyChair.
