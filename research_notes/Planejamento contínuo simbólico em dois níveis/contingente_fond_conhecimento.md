# Planejamento qualitativo sob observabilidade parcial: contingente, FOND, replanejamento e planejamento no nível do conhecimento (trabalhos relacionados para a tese de dois níveis)

**Legenda de verificação** (usada em todas as afirmações):
- **[V-TC]**: verificado nesta sessão no texto completo (PDF lido; teorema ou página indicados).
- **[V-ANT]**: verificado no texto completo numa sessão anterior (notas em `research_notes/Planejamento contingente estado da arte/` e `Mapa do planejamento sob incerteza/`). Não foi relido agora.
- **[V-R]**: verificado só pelo resumo, pela página do editor ou por uma citação secundária.
- **[NV]**: não verificado (memória ou trecho de busca). Precisa ser conferido antes de entrar na tese.
- **[INF]**: inferência minha a partir das fontes. Não é afirmação de nenhum autor.

### Protocolo de busca (vale para todas as perguntas)

- **Bases e ferramentas.**
  - WebSearch (motor geral, modo standard).
  - alphaXiv `answer_pdf_queries`, que lê o PDF por URL ou id arXiv: arXiv, jair.org, cdn.aaai.org, o espelho das páginas de H. Geffner (RWTH) e o site do ICAPS 2004.
  - Notas internas de sessões anteriores, reaproveitadas e marcadas [V-ANT].
  - Semantic Scholar e Consensus não foram usados. A cobertura veio de PDFs primários e das listas de referências deles (*snowballing* para trás).
- **Strings exatas usadas nesta sessão.**
  1. `Bonet Geffner "Planning under partial observability by classical replanning" pdf simple problems invariants`
  2. `Bonet Geffner "Belief Tracking for Planning with Sensing" width complexity approximations arXiv`
  3. `Bonet Geffner "Flexible and Scalable Partially Observable Planning with Linear Translations" LW1 width-1 pdf`
  4. `FOND planners comparison PRP MyND FOND-SAT Paladinus strong cyclic benchmarks`
  5. `task and motion planning partial observability belief space symbolic hidden facts hierarchical contingent planning robot`
  6. `Gnad Hoffmann star-topology decoupled state space search nondeterministic OR partial observability sum instead of product`
  7. `Petrick Bacchus PKS "Extending the knowledge-based approach to planning with incomplete information and sensing" ICAPS 2004 Kf Kw Kv Kx`
  - Também usei grep nas notas anteriores com os termos `EXPSPACE|2-EXPTIME|Rintanen 2004|Haslum` e `MPSR|HCP|LW1|SDR|PO-PRP|Paladinus|FOND-SAT|MyND|DLV|PKS|simple problem|width`.
- **Resultados examinados.** As 7 buscas devolveram cerca de 70 links. Examinei todos os títulos e trechos. Os PDFs vieram das buscas e das listas de referências.
- **Lidos no texto completo nesta sessão (8).**
  - Rintanen, ICAPS 2004.
  - Bonet & Geffner, IJCAI 2011 (K-replanner).
  - Bonet & Geffner, AAAI 2014 (LW1).
  - Bonet & Geffner, JAIR 2014 (belief tracking), páginas selecionadas.
  - Muise, Belle & McIlraith, AAAI 2014 (PO-PRP).
  - Muise, McIlraith & Beck, AAAI 2024 (PR2), que compara PRP, MyND, FOND-SAT e Paladinus.
  - Garrett et al., ICRA 2020 (arXiv 1911.04577).
  - Petrick & Bacchus, ICAPS 2004 (PKS).
- **Só resumo ou trecho de busca.** Gnad & Hoffmann (AIJ 2018), Kaelbling & Lozano-Pérez (IROS 2011), Curtis et al. (arXiv 2403.10454), Thomas et al. (arXiv 1910.11683), FOND-SAT (arXiv 1806.09455), Safe-Planner (arXiv 2109.11471) e a tese RWTH sobre Boxel-TAMP (2026).
- **Critérios de inclusão.**
  - Planejamento qualitativo (não probabilístico) com incerteza no estado inicial e sensoriamento, ou FOND.
  - Planejamento no nível do conhecimento ou epistêmico de agente único.
  - Resultados de complexidade de existência de plano.
  - Trabalhos que combinam esses temas com hierarquia ou com um nível contínuo/geométrico.
  - Fontes primárias: proceedings de IJCAI, AAAI, ICAPS e ECP, revistas JAIR e AIJ, ou arXiv dos próprios autores.
- **Critérios de exclusão.**
  - POMDP puramente numérico sem componente lógico. Fica só como contraste.
  - Epistêmico multiagente (DEL multiagente).
  - Aprendizado de modelos.
  - Agregadores secundários, como liner.com e aitopics, quando havia fonte primária.
- **Limite da sessão.** Cerca de 17 chamadas de ferramenta. Ficaram de fora a leitura integral de CLG, SDR, MPSR, HCP, Contingent-FF, POND, MyND, FOND-SAT, Paladinus, Eiter et al. e Kaelbling & Lozano-Pérez 2013. Para os planejadores contingentes, uso o que foi verificado nas sessões anteriores [V-ANT].

---

## P1. Quais planejadores tratam "ações determinísticas + incerteza só no estado inicial", como representam a crença (literais K/¬K, tags, amostragem) e sob que condições (largura) são corretos e completos?

### Takeaway
O caso da tese (fator oculto c estático, ações determinísticas, fator x totalmente observado e independente de c) cai quase literalmente na classe dos **problemas "simples"** de Bonet & Geffner (IJCAI 2011). Nessa classe, a crença alcançável é **exatamente** o conjunto de literais conhecidos mais os invariantes não unários do estado inicial (Teorema 2). O conhecimento é monotônico (Prop. 3). Existe uma tradução **linear** para FOND, K′(P), correta e completa (Teoremas 5 e 6). O replanejamento clássico é correto e completo se o espaço for conexo e os invariantes estiverem em forma de implicados primos (Teoremas 10 e 11). O Π trivalorado da tese é, portanto, a representação K/¬K de Palacios & Geffner, Albore et al. e Bonet & Geffner, e os resultados de completude já existem para essa classe. O PO-PRP (AAAI 2014) já faz "contingente → FOND sobre literais K → PRP" offline. Isso é muito próximo do "nível simbólico compilado para FOND sobre Π" da tese.

### Cited Findings

**K-replanner: Bonet & Geffner, "Planning under Partial Observability by Classical Replanning: Theory and Experiments", IJCAI 2011, pp. 1936–1941** [V-TC] — [PDF](https://www-i6.informatik.rwth-aachen.de/~hector.geffner/www.dtic.upf.edu/~hgeffner/blai-ijcai11.pdf); [IJCAI](https://ijcai.org/proceedings/2011/324)
- **Restrições R1 e R2** (resumo e §1):
  - R1: as cláusulas não unitárias que representam a incerteza inicial são invariantes, isto é, respeitadas por todas as ações.
  - R2: fluentes ocultos no estado inicial não aparecem no corpo de efeitos condicionais, e todos os efeitos são determinísticos.
  - "The whole approach is sound and complete provided that in addition, the state-space is connected."
- **Def. 1 (p. 3).** P é *simple* se as cláusulas não unitárias de I são todas invariantes e nenhum fluente oculto aparece no corpo de um efeito condicional.
  - Fluentes ocultos **podem** aparecer em precondições e nas cabeças de efeitos. Não se exige que sejam estáticos.
  - O que não pode mudar são as restrições expressas pelas cláusulas não unitárias de I.
- **Relação com Albore et al. (p. 3).** Problemas com incerteza só sobre o valor inicial de variáveis multivaloradas, usadas em metas e precondições mas não no corpo de efeitos condicionais, têm largura contingente 1. Logo têm tradução X(P) de tamanho O(|P|²). Em geral, |X(P)| = O(|P|^{w(P)+1}).
- **Teorema 2, "Simple Beliefs" (p. 3).** Se b é alcançável e torna verdadeiro o conjunto R de literais, então b é o conjunto de estados que satisfazem R ∪ I_u, onde I_u são as cláusulas não unitárias. Os invariantes não mudam, por isso não precisam ser rastreados.
- **Proposição 3, monotonicidade (p. 3).** Literal conhecido continua conhecido em toda crença alcançável depois.
- **Def. 4, tradução K′(P) (p. 3).**
  - Fluentes KL e K¬L.
  - Sensores (C,L) viram regras não determinísticas KC, ¬KL, ¬K¬L → KL | K¬L.
  - Invariantes ¬C∨L viram axiomas D′: KC ⊃ KL.
  - Cada efeito C→L vira KC→KL e ¬K¬C→¬K¬L.
  - O resultado é um **problema FOND**.
- **Teoremas 5 e 6 (p. 4).** Correção e completude de K′(P) em relação a P. A completude vale para P simples, porque a crença é única dado o conjunto de literais (Teorema 2).
- **Def. 7, problema clássico K(P)[s] (p. 4).** Acrescenta ações de invariante KC→KL e ações-suposição A(C,L) e A(C,¬L). Estas tratam o resultado do sensor como escolha do planejador ("otimismo").
- **Def. 8 e Prop. 9 (p. 5).** O "prefixo executável" é o menor prefixo que revela uma suposição. Prop. 9 (exploration or exploitation): após o prefixo, ou a crença é meta, ou |Succ(b′)| > 1.
- **Teoremas 10 e 11 (p. 5).** Supõem espaço conexo e cláusulas não unitárias em *forma de implicados primos*. Π resolve P se e somente se, para cada crença alcançável, Π(b) é o prefixo executável de um plano clássico de K(P)[s_b].
  - Nota de rodapé: "space is connected when for every pair of states reachable from a possible initial state, one is reachable from the other".
- **K-planner (p. 5).** "always sound, and it is complete if P is simple and connected".

**CLG: Albore, Palacios & Geffner, "A Translation-Based Approach to Contingent Planning", IJCAI 2009, pp. 1623–1628** [V-ANT para o resumo; detalhes via Bonet & Geffner 2011/2014 V-TC] — [IJCAI](https://www.ijcai.org/Abstract/09/271)
- Traduz P parcialmente observável para um problema FOND X(P) com literais etiquetados KL/t.
- A tradução é quadrática no número de fluentes e completa para largura 1 — [LW1, AAAI 2014, p. 1 e p. 3](https://www-i6.informatik.rwth-aachen.de/~hector.geffner/www.dtic.upf.edu/~hgeffner/blai-aaai-2014.pdf) [V-TC].
- Não traduz problemas de largura > 1, como MasterMind — [Brafman & Shani 2012](https://arxiv.org/pdf/1401.6048) [V-ANT].

**LW1: Bonet & Geffner, "Flexible and Scalable Partially Observable Planning with Linear Translations", AAAI 2014, pp. 2235–2241, DOI 10.1609/aaai.v28i1.9047** [V-TC] — [PDF](https://www-i6.informatik.rwth-aachen.de/~hector.geffner/www.dtic.upf.edu/~hgeffner/blai-aaai-2014.pdf)
- **Modelo (p. 2).** ⟨S, S0, S_G, A, f, O⟩ com f **determinística**. O sensor o(s,a,b) pode depender da crença.
- **Representação.** Variáveis multivaloradas. Observáveis Y com Pre(Y) e W(Y=y) em DNF.
- **Def. 4, largura (p. 3).** w(X) é o número de variáveis relevantes para X que **não são determinadas**. w(P) é o máximo sobre variáveis de meta e de precondição.
  - "Determinadas" são as inicialmente conhecidas cujas causas também são todas determinadas.
  - Medical, Localize, Colorballs e Doors têm largura 1.
  - Em Wumpus a largura é o número de monstros ou poços: "the agent position is a determined variable".
  - Em Minesweeper a largura é o número total de células.
- **Def. 5, tradução X₀(P) (p. 3).** Literais KL. Axiomas D′ de MUTEX e OR para os valores de cada variável. Linear, como o K0 de Palacios & Geffner.
- **Def. 6, "action compilation".** Cobre efeitos com corpo incerto.
- **Teorema 9 (p. 4).** Progressão de ações completa em largura 1.
- **Def. 10 (p. 4).** Observações são processadas por **resolução unitária**: s^o_a = UNIT(s_a ∪ D′ ∪ K_o).
- **Teorema 11 (p. 4).** Completude para problemas de largura 1. Supõe termos positivos nos W(Y=y) em DNF.
- **Teorema 13 (p. 5).** Em problemas de largura 1 sem becos sem saída, o LW1 atinge a meta num número de iterações de replanejamento **limitado pela soma das cardinalidades das crenças sobre cada variável de estado**.
- Ver P4 para benchmarks e tamanhos.

**Teoria de belief tracking: Bonet & Geffner, "Belief Tracking for Planning with Sensing: Width, Complexity and Approximations", JAIR 50:923–970, 2014, DOI 10.1613/jair.4475** [V-TC, páginas 1–2, 10–11, 14, 17–19, 30, 34, 39–40] — [PDF JAIR](https://jair.org/index.php/jair/article/download/10901/25996)
- **Papel especial do estado inicial (p. 924).** Em problemas determinísticos, toda a incerteza relevante (sobre observações, precondições e metas) vem do estado inicial. Não determinismo pode ser compilado em efeitos condicionados a variáveis ocultas, mas o número delas cresce com o horizonte.
- **Def. 14 e Teorema 15 (p. 932).** Belief tracking é exponencial em w(P).
- **Teorema 22 (p. 936).** Factored belief tracking (projeções P_X) é correto e completo, com tempo e espaço exponenciais em w(P).
- **Teoremas 28 e 30 e Def. 31–32 (pp. 939–940).**
  - Causal belief tracking usa espaço exponencial na largura causal e tempo exponencial na largura.
  - **Teorema 33:** é completo para problemas *causally decomposable*. Exemplos: problemas em que as variáveis compartilhadas entre "beams" são **estáticas** (Minesweeper) ou estáticas/determinadas (Wumpus, cuja posição do agente é determinada).
  - **Def. 31:** "static variables are memory variables".
- **Beam tracking (Def. 34, p. 941).** Consistência local de arco relacional. Correto, incompleto, polinomial se a largura causal é limitada.
- **§10 (p. 941).** Duas extensões de linguagem: variáveis definidas e "**state constraints for restricting the possible value combination of subsets of variables**". Só li a frase introdutória; o detalhe é [NV].

**PO-PRP: Muise, Belle & McIlraith, "Computing Contingent Plans via Fully Observable Non-Deterministic Planning", AAAI 2014, pp. 2322–2329** [V-TC] — [PDF](https://cdn.aaai.org/ojs/9049/9049-13-12577-1-2-20201228.pdf)
- Classe tratada (p. 2322): "incomplete information about the initial state, deterministic actions, and sensing actions". O estado inicial inclui "a set of state constraints called state invariants". A incerteza decresce monotonicamente.
- Usa a tradução BG de Bonet & Geffner 2011 (Def. 2, p. 2324). Sensoriamento vira ação não determinística com precondição Kc ∧ ¬Kl ∧ ¬K¬l. Invariantes (c ⊃ l) ∈ I* viram ações A′_V.
- Diferenças em relação a BG: o agente escolhe quando sensoriar; a precondição ¬Kl∧¬K¬l evita crenças inconsistentes.
- **§3.2 (p. 2325), justiça (fairness).**
  - Ações de sensoriamento **violam a hipótese de justiça** dos planejadores FOND fortes-cíclicos.
  - A monotonicidade do conhecimento garante que cada sensoriamento ground ocorre no máximo uma vez.
  - Por isso nenhuma solução contém ciclo com sensoriamento, e as propriedades do planejador FOND se preservam.
- Segundo desafio citado: ramificações (efeitos indiretos) vindas dos invariantes.

**SDR e MPSR (Brafman & Shani)** [V-ANT] — [JAIR 45:565–600, 2012](https://arxiv.org/pdf/1401.6048); [MPSR AAAI 2012](https://tzin.bgu.ac.il/~shanigu/Publications/aaai12-28.pdf)
- **SDR.** Amostra poucos estados iniciais (até 2 bastaram), determiniza com uma tradução no estilo de Palacios & Geffner, replaneja com FF. Rastreia a crença por regressão preguiçosa.
  - A tradução é correta e completa quando o estado amostrado é o verdadeiro.
  - SDR idealizado atinge a meta "under certain assumptions on the connectivity".
- **MPSR.** Compilação multi-caminho, correta e completa mas enorme, para clássico. Na prática usa uma variante amostrada e incompleta.
- **Avaliação comparativa** [V-ANT, via Brafman & Shani 2012 §7.2]: o K-replanner trata apenas variáveis ocultas **estáticas**, e é "by far the best approach for domains with static hidden variables".

**HCP: Maliah, Brafman, Karpas & Shani, "Partially Observable Online Contingent Planning Using Landmark Heuristics", ICAPS 2014, pp. 163–171** [V-R] — [PDF](https://tzin.bgu.ac.il/~shanigu/Publications/ICAPS2014.pdf)
- Alterna sensoriamento e segmentos conformantes. Usa uma heurística de landmarks para escolher o próximo sensoriamento.
- O LW1 descreve o HCP como "extending the K-replanner with a subgoaling mechanism" — [LW1 p. 5](https://www-i6.informatik.rwth-aachen.de/~hector.geffner/www.dtic.upf.edu/~hgeffner/blai-aaai-2014.pdf) [V-TC].

**Planejadores por busca em espaço de crenças e representação simbólica (SAT, BDD, CNF)** [V-ANT, salvo indicação]
- **Contingent-FF** (Hoffmann & Brafman, ICAPS 2005, pp. 71–80). Crença implícita: histórico de ações e observações mais a CNF inicial, consultada por SAT — [Brafman & Shani 2012](https://arxiv.org/pdf/1401.6048).
- **POND** (Bryce, Kambhampati & Smith, JAIR 26:35–99, 2006). BDDs mais heurísticas LUG. Os detalhes da LUG são [NV].
- **MBP** (Bertoli, Cimatti, Roveri & Traverso, IJCAI 2001, pp. 473–478). Model checking com BDD. Citação verificada na lista de referências do PO-PRP [V-TC].
- **To, Son & Pontelli** (DNFct, CNFct, PIct; AAAI e IJCAI 2011) [V-R].
- **SAT/QBF.** Rintanen 1999, "Constructing conditional plans by a theorem-prover", JAIR 10:323–352. Citação verificada em [Rintanen 2004](https://gki.informatik.uni-freiburg.de/papers/rintanen-icaps04.pdf) [V-TC]; conteúdo [NV].

**Compilação conformante: Palacios & Geffner, "Compiling Uncertainty Away in Conformant Planning Problems with Bounded Width", JAIR 35:623–675, 2009** [V-ANT] — [arXiv 1401.3468](https://arxiv.org/abs/1401.3468)
- Tradução K_{T,M}(P) com literais KL/t (tags) e *merges*.
- **Teorema 24.** "For a fixed i, the translation K_i(P) is sound, polynomial, and if w(P) ≤ i, covering and complete."
- K0 (literais KL sem tags) é completo para largura 0.
- "Most conformant benchmarks have width 1".

**Planejadores FOND** (relevantes porque a tese compila o nível simbólico para FOND sobre Π)
- **PR2.** Muise, McIlraith & Beck, "PRP Rebooted: Advancing the State of the Art in FOND Planning", AAAI 2024 [V-TC] — [arXiv 2312.11675](https://arxiv.org/abs/2312.11675)
  - **Def. 1 (p. 2):** tarefa FOND ⟨V, s0, s*, A⟩ com s0 **completo**. Planos fracos, fortes e fortes-cíclicos (justiça de Cimatti et al. 2003).
  - **Tabela 1 (p. 7):** cobertura normalizada em 18 domínios e 800 problemas, 60 min e 4 GB. Totais: PR2 17,75; PRP 13,65; Paladinus 11,34; MyND 10,33; FOND-SAT 8,23 (este já com um resolvedor SAT moderno).
- **Referências verificadas na bibliografia do PR2** [V-TC]:
  - PRP: Muise, McIlraith & Beck, "Improved Non-deterministic Planning by Exploiting State Relevance", ICAPS 2012.
  - MyND: Mattmüller, Ortlieb, Helmert & Bercher, "Pattern database heuristics for fully observable non-deterministic planning", ICAPS 2010, pp. 105–112. Busca no espaço de políticas.
  - FOND-SAT: Geffner & Geffner, "Compact Policies for Fully Observable Non-Deterministic Planning as SAT", ICAPS 2018, pp. 88–96 ([arXiv 1806.09455](https://arxiv.org/abs/1806.09455)).
  - Paladinus: Pereira et al. 2022, busca no espaço de políticas. Título e venue [NV]; creio que seja "Iterative Depth-First Search for FOND Planning", ICAPS 2022.
  - GRENDEL: Ramírez & Sardiña 2014.
- **Pontos em PR2 §1 e §6** [V-TC]:
  - PRP representa a política como pares (estado parcial, ação) obtidos por regressão.
  - FOND-SAT e GRENDEL usam controladores.
  - MyND e Paladinus fazem busca no espaço de políticas.

**Planejamento no nível do conhecimento**
- **PKS: Petrick & Bacchus, "Extending the Knowledge-Based Approach to Planning with Incomplete Information and Sensing", ICAPS 2004, pp. 2–11** [V-TC] — [PDF](https://icaps04.icaps-conference.org/icapspapers/ICAPS04PetrickR.pdf)
  - Quatro bases de dados com semântica numa lógica modal de conhecimento de primeira ordem (p. 2).
    - **Kf:** literais conhecidos, positivos e negativos, sem hipótese de mundo fechado, mais valores de funções.
    - **Kw:** "know-whether", efeito de sensoriamento em tempo de planejamento.
    - **Kv:** valores de função conhecidos em tempo de execução.
    - **Kx:** conhecimento "exclusive-or": exatamente um dos literais ℓ1|…|ℓn é verdadeiro.
  - A inferência é "efficient, but incomplete".
  - Só se ramifica sobre fatos Kw.
  - Extensões de 2004: pós-dição (correta em relação ao cálculo de situações), metas temporais, aritmética e Kx sobre funções de domínio finito com ramificação múltipla.
  - Disjunções gerais não são representáveis: "The disjunctive conclusion that one of the liquids is poisonous cannot be represented by PKS" (p. 7).
  - A versão de 2002 é AIPS 2002, pp. 212–222 [V-TC, citada no K-replanner].
- **Eiter, Faber, Leone, Pfeifer & Polleres, linguagem K / DLV^K** [V-ANT]
  - "A Logic Programming Approach to Knowledge-State Planning: Semantics and Complexity", [arXiv cs/0112006](https://arxiv.org/pdf/cs/0112006), publicado em ACM TOCL. Ano e volume exatos [NV].
  - Parte II, "The DLV^K system", *AIJ* 144(1–2):157–211, 2003 [V-R].
  - Codificações de estado de conhecimento, em que fluentes podem ser explicitamente desconhecidos, podem transformar planejamento "seguro" (conformante) em planejamento "otimista".
  - Planejamento seguro de comprimento fixo é Σ3P-completo em geral e Σ2P-completo para domínios "proper".

### Inferences
- [INF] **Enquadramento da tese.** Seja P_c o nível simbólico: c estático, ações determinísticas, x conhecido e sem dependência de c, Υ dado como cláusulas.
  - P_c satisfaz **R1** trivialmente: como c nunca muda, toda cláusula sobre c é invariante.
  - P_c satisfaz **R2** se os eventos **não** tiverem efeitos condicionais cujo corpo menciona literais de c ainda desconhecidos.
  - Se um evento como "minerar dá ferro se a região tiver ferro" for modelado como efeito condicional com corpo oculto, o problema **deixa de ser simples**. A saída é modelar a dependência como precondição conhecida (KL) ou como sensor (C,L), não como efeito condicional.
- [INF] Pelo Teorema 2 de BG 2011, a dupla (Π, Υ) da tese é uma representação **sem perda** da crença em problemas simples. A completude da inferência sobre Π, porém, depende de Υ estar em **forma de implicados primos**: os axiomas KC⊃KL são aplicados por encadeamento unitário (Teoremas 10 e 11). Se a tese fizer só propagação unitária sobre Υ arbitrário, ela é correta mas **pode ser incompleta**. Isso precisa constar como hipótese ou lema.
- [INF] O "FOND sobre Π" da tese é essencialmente o K′(P) de BG 2011 / PO-PRP. A tese deve dizer o que acrescenta em relação a eles. Candidatos:
  1. O fator x geométrico/contínuo e os eventos como ponte.
  2. A separação explícita entre níveis.
  3. Regras Υ de primeira ordem (ver P2).
- [INF] **Consequência para a escolha do resolvedor FOND.** Com conhecimento monotônico, sensoriamento nunca participa de ciclos (PO-PRP §3.2). Logo uma política forte-cíclica de um planejador FOND sobre Π é, na prática, **forte (acíclica)** no que diz respeito ao sensoriamento. Se as ações de x forem determinísticas, o único não determinismo é o sensoriamento. Planejadores que assumem justiça (PRP, PR2, MyND, Paladinus) são então seguros, e a tese não precisa de semântica justa.

### Gaps
- Não li o texto completo de CLG (IJCAI 2009), SDR, MPSR, HCP, Contingent-FF, POND, MyND, FOND-SAT ou Paladinus nesta sessão. As afirmações sobre eles vêm de notas anteriores ou de terceiros.
- A referência exata do Paladinus (título e venue) não foi confirmada.
- Não li o detalhe das "state constraints" de JAIR 2014 §10.2.
- Não encontrei resultado de completude de K′(P) quando as cláusulas de Υ **não** estão em forma de implicados primos (só a exigência em BG 2011 Teoremas 10 e 11).

---

## P2. Como as restrições do estado inicial (oneof/or, invariantes, state constraints, axiomas) são usadas para inferir fatos ocultos? Isso equivale às regras Υ da tese? O que há de genuinamente novo em Υ como "regras sobre o gerador de mundos"?

### Takeaway
O uso de restrições sobre o mundo oculto para inferir fatos não observados está bem estabelecido. Os veículos são:
- Os **invariantes não unários** do estado inicial no K-replanner, com axiomas D′: KC ⊃ KL.
- Os axiomas MUTEX/OR e a resolução unitária sobre observações no LW1.
- O Kx (exclusive-or) do PKS.
- `oneof`/`or` na PDDL contingente (CLG, CFF, SDR).
- As "state constraints" de JAIR 2014.

O próprio exemplo de BG 2011 (kill-wumpus) usa regras do tipo "¬fedor(p) ⊃ ¬wumpus(p′)", "no máximo um wumpus" e "fedor(p) ⊃ ∨ wumpus(vizinhos)". Essas são exatamente "regras sobre como o mundo é gerado". **Semanticamente, Υ sobre um c estático equivale aos invariantes I_u de BG 2011.** A novidade de Υ tem de ser argumentada em outro plano: expressividade de primeira ordem ou de cardinalidade, garantias de completude da inferência, separação metodológica entre gerador e instância, e acoplamento com o nível geométrico.

### Cited Findings
- **Invariantes como cláusulas (BG 2011, p. 2)** [V-TC].
  - Definição: "an invariant in a planning problem is a formula that is true in each possible initial state, and remains true in any state that can be reached".
  - Invariantes de exaustividade (at least one) e de exclusão mútua viram expressões **oneof(x1,…,xn)**.
  - Algoritmos de detecção citados: TIM (Fox & Long, JAIR 9:367–421, 1998) e a tradução de Helmert (AIJ 173(5–6):503–535, 2009) — [BG 2011](https://www-i6.informatik.rwth-aachen.de/~hector.geffner/www.dtic.upf.edu/~hgeffner/blai-ijcai11.pdf).
- **A codificação importa (BG 2011, p. 3)** [V-TC]. "if I is encoded with the expressions oneof(x2, x3) and ¬x1, the problem would not be simple, even if the new formulas are logically equivalent to the old ones. The reason is that the information about the original one-of invariant is lost in the new encoding." Ou seja, as regras devem ser mantidas **separadas** do conhecimento factual, que é exatamente o desenho Π + Υ da tese.
- **Uso inferencial (BG 2011, Def. 4 e 7)** [V-TC]. D′ = {KC ⊃ KL : ¬C ∨ L invariante em I}. No problema clássico K(P), esses axiomas viram **ações de invariante** KC → KL. O estado sucessor no FOND é fechado sob D′.
- **Exemplo kill-wumpus (BG 2011, p. 6)** [V-TC].
  - Invariantes:
    1. ¬stench(p) ⊃ ¬wumpus(p′) para p e p′ adjacentes.
    2. ¬wumpus(p) ∨ ¬wumpus(p′).
    3. stench(p) ⊃ ∨_{i=1..4} wumpus(p_i).
  - A inferência "o wumpus está em (3,2)" sai do invariante 3 junto com as células já visitadas.
- **Requisito de forma (BG 2011, Teoremas 10 e 11, nota 2)** [V-TC]. As cláusulas não unitárias devem estar em **forma de implicados primos**: "any clause C entailed by C is a tautology or is subsumed by a clause C′ in C".
- **LW1 (AAAI 2014)** [V-TC].
  - Axiomas D′ de MUTEX e OR para variáveis multivaloradas.
  - Observações viram fórmulas K_o: "KC_i ⇒ K¬L_i".
  - Fechamento por **resolução unitária** (Def. 10).
  - Na tradução para seleção de ações H(P), as regras OR viram "ações dedutivas" (Def. 12).
  - Os autores citam "deductive rules or axioms (Thiébaux, Hoffmann, and Nebel 2005)", isto é, "In defense of PDDL axioms", AIJ 168(1–2):38–69.
  - Limite reconhecido: "some of these problems require forms of inference that are more sophisticated than unit resolution" (Minesweeper). Beam tracking com consistência de arco faz melhor (p. 6).
- **PO-PRP (AAAI 2014)** [V-TC].
  - "the initial state specification includes a set of state constraints called state invariants. These are commonly used to model the behaviour of a device, or physical environments with which the agent is interacting" (p. 2322).
  - Os invariantes (c ⊃ l) ∈ I* viram ações A′_V.
  - As ramificações induzidas pelos invariantes foram um dos três desafios técnicos (p. 2324).
- **PKS** [V-TC].
  - Kx representa "exactly one of the ℓi is true". Se um literal fica conhecido, os outros ficam falsos. Se n−1 ficam falsos, o restante é verdadeiro.
  - Desde 2004 há também Kx sobre funções de domínio finito, como f(x) ∈ {hi, med, lo}.
  - Não representa disjunções gerais — [ICAPS 2004, pp. 2, 6–7](https://icaps04.icaps-conference.org/icapspapers/ICAPS04PetrickR.pdf).
- **JAIR 2014 §10** [V-TC, só a frase]. Extensão com "state constraints for restricting the possible value combination of subsets of variables" — [PDF](https://jair.org/index.php/jair/article/download/10901/25996).
- **Sintaxe PDDL contingente** [V-ANT, parcialmente NV]. `(:init (unknown p) (oneof p q r) (or p q))` e ações com `:observe` são o padrão de fato vindo de Conformant-FF, CFF e CLG. As grafias exatas por planejador não foram conferidas na gramática.
- **Rintanen 2004** [V-TC]. O estado inicial é uma fórmula proposicional arbitrária, e a prova de EXPSPACE-dificuldade (Teorema 13) usa uma fórmula inicial com bicondicionais que ligam o conteúdo da célula vigiada às variáveis ocultas w. Restrições iniciais arbitrárias são, portanto, parte do modelo-padrão, e a complexidade já as contabiliza — [PDF, p. 5](https://gki.informatik.uni-freiburg.de/papers/rintanen-icaps04.pdf).

### Inferences
- [INF] **Equivalência semântica.**
  - Como c é estático, toda restrição Υ sobre c é invariante, e Υ ↦ I_u (cláusulas não unitárias de BG 2011).
  - "Ferro só em regiões de rocha" vira cláusulas binárias ¬ferro(r) ∨ rocha(r). Se rocha(r) é derivável do fator geométrico x, totalmente observável, então a cláusula mistura literal conhecido e literal oculto, o que BG trata sem problema.
  - "Cada região tem pelo menos um recurso principal" vira, aterrada, uma cláusula ∨_k recurso_k(r), equivalente a um `or`/`oneof` parcial.
  - Logo, como **objeto lógico**, Υ não é novo.
- [INF] **O que pode ser genuinamente novo (argumentos defensáveis):**
  1. **Forma lifted/de primeira ordem e restrições de cardinalidade** ("pelo menos um", "exatamente k", "no máximo um por região"). Aterradas, podem exigir muitas cláusulas, e sua forma de implicados primos pode ser exponencial. A tese pode dar inferência completa e eficiente para fragmentos específicos (Horn, binárias, cardinalidade por região), ou assumir explicitamente a forma de implicados primos.
  2. **Semântica de "gerador"**: Υ é conhecimento sobre a *distribuição de suporte* dos mundos (o conjunto de modelos admissíveis), independente da instância. Isso permite reuso entre instâncias e talvez aprendizado ou validação de Υ. Não encontrei nada disso na literatura contingente lida, onde I é sempre parte da instância.
  3. **Acoplamento entre níveis**: os literais de Υ podem depender de fatos geométricos derivados de x (tipo de região), avaliados no nível contínuo. Em BG/LW1 tudo é proposicional e plano.
  4. **Garantias**: enunciar e provar, para a tese, o análogo do Teorema 2 de BG 2011 (exatidão de Π+Υ) e da Prop. 3 (monotonicidade), com a condição explícita sobre os eventos (R2).
- [INF] Uma alegação de novidade do tipo "usamos regras sobre o mundo para inferir fatos ocultos" **seria refutável** por banca com BG 2011, LW1, PO-PRP e PKS. A formulação segura é: "adotamos a representação K/¬K + invariantes (BG 2011) e a estendemos com X, Y, Z".

### Gaps
- Não achei trabalho contingente que trate as restrições iniciais como regras de primeira ordem sobre um gerador de instâncias, com quantificadores ou cardinalidade, nem que estude a completude da inferência para essas classes. Isso é ausência de evidência numa busca limitada, não prova de inexistência.
- Não verifiquei como CLG e Contingent-FF tratam `or` não invariantes (Contingent-FF via SAT sobre a CNF inicial é completo, mas não li o texto).
- Não verifiquei a sintaxe exata de `oneof`/`or`/`unknown` nas gramáticas de cada planejador.

---

## P3. Qual é a classe de complexidade exata da existência de plano em planejamento contingente com ações determinísticas e incerteza só no estado inicial? (página e teorema)

### Takeaway
**EXPSPACE-completo** (Rintanen, ICAPS 2004):
- Dificuldade pelo Teorema 13 (p. 5 do PDF). Vale "also for problem instances with deterministic operators", mesmo sem observabilidade.
- Pertinência pelo Teorema 19 (p. 8).
- Resumo na Tabela 1 (p. 9): "partial observability / deterministic: EXPSPACE".

Com ações não determinísticas a classe sobe para 2-EXP. FOND (observabilidade total) é EXP. Com um único estado inicial, o caso determinístico parcialmente observável cai para PSPACE. Para a subclasse **"simples"** de BG 2011, que é a da tese, não encontrei resultado publicado. Argumento abaixo [INF] que ela fica em **PSPACE** (e é PSPACE-completa), o que seria um resultado a provar formalmente na tese.

### Cited Findings
Todas as citações desta lista vêm de Rintanen, "Complexity of Planning with Partial Observability", ICAPS 2004, pp. 345–354 [V-TC] — [PDF](https://gki.informatik.uni-freiburg.de/papers/rintanen-icaps04.pdf). As páginas indicadas são as do PDF. A paginação do volume foi confirmada pela lista de referências do [PO-PRP](https://cdn.aaai.org/ojs/9049/9049-13-12577-1-2-20201228.pdf).
- **Resumo (p. 1).** "for conditional planning with partial observability the problem of testing existence of plans with success probability 1 is 2-EXP-complete".
- **Teorema 9 (p. 4).** Um estado inicial e ações determinísticas: PSPACE-completo (Bylander 1994).
- **Teoremas 10, 11 e 16 (pp. 4 e 7).** Observabilidade total com não determinismo: EXP-completo. A dificuldade é originalmente de Littman 1997.
- **Teoremas 12 e 13 (pp. 4–5).** Sem observabilidade: EXPSPACE. **Teorema 13:** "The plan existence problem for problem instance with unobservability is EXPSPACE-hard. This holds also for problem instances with deterministic operators."
  - A prova simula uma MT de espaço exponencial com uma "watched tape cell" escolhida no estado inicial (variáveis w que **não mudam**).
  - Usa efeitos condicionais cujo corpo menciona (h = w), isto é, **variáveis ocultas no corpo de efeitos condicionais**.
- **Teoremas 14, 15 e 17 (pp. 5–7).** Observabilidade parcial com não determinismo: 2-EXP-completo (AEXPSPACE).
- **Teorema 18 (p. 8).** Observabilidade total com operadores determinísticos: PSPACE, "because iteration over an exponential number of initial states needs only polynomial space".
- **Teorema 19 (p. 8).** "The plan existence problem for problem instances with partial observability and deterministic operators is in EXPSPACE."
  - A prova usa a Fig. 2: com determinismo, "the sum of the cardinalities of the possible belief states is not higher than the number of initial states".
  - Busca binária com recursão de profundidade exponencial.
- **Tabelas 1 e 2 (p. 9).**

  | | determinístico | não determinístico |
  |---|---|---|
  | observabilidade total | PSPACE (T9, T18) | EXP (T16, T11) |
  | sem observabilidade | EXPSPACE (T13, T12) | EXPSPACE (T13, T12) |
  | observabilidade parcial | **EXPSPACE (T13, T19)** | 2-EXP (T14, T17) |

  - Texto: "Restriction to only one initial state affects the deterministic unobservable and partially observable planning problems only: they both come down to PSPACE from EXPSPACE."
- **Conclusão do artigo (p. 9).** "the special case with deterministic operators is EXPSPACE-complete".
- **Semântica.** Planos são grafos finitos (com laços permitidos), e a meta deve ser alcançada com probabilidade 1. Medidas probabilísticas de custo esperado tornam o problema indecidível (p. 9).
- **Conformante, Haslum & Jonsson** [V-ANT]. "Some Results on the Complexity of Planning with Incomplete Information", ECP-99, LNAI 1809 (Springer, 2000), pp. 308–318. Plano não ramificado em domínios não observáveis é EXPSPACE-completo — [PDF](https://www.ida.liu.se/divisions/aiics/publications/ECP-1999-Some-Results-Complexity.pdf).
  - A citação aparece como "1999" em Albore et al. e como "2000" em Rintanen. É o mesmo trabalho.
- **Variantes de horizonte polinomial** [V-ANT]: Baral, Kreinovich & Trejo, AIJ 122(1–2):241–267, 2000; Turner, JELIA 2002; Eiter et al.
  - Conformante de comprimento polinomial: Σ2P/Σ3P.
  - 0-aproximação: NP.
- **Erro na citação do PO-PRP** [V-TC]. O PO-PRP diz que "plan existence for conditional planning is 2-EXP-complete (Rintanen 2004; Baral, Kreinovich, and Trejo 2000)" — [AAAI 2014, p. 2322](https://cdn.aaai.org/ojs/9049/9049-13-12577-1-2-20201228.pdf). Mas a classe que o próprio PO-PRP trata (ações determinísticas e incerteza inicial) é **EXPSPACE** segundo a Tabela 1 de Rintanen. A tese não deve repetir esse erro.

### Inferences
- [INF] **Por que a dificuldade de Rintanen não se aplica diretamente à tese.** A redução do Teorema 13 depende de efeitos condicionais com corpo oculto. Isso viola R2 de BG 2011 e é exatamente o que torna a crença não fatorável em literais.
- [INF] **Esboço de PSPACE para problemas simples (candidato a teorema da tese, não verificado na literatura).**
  1. Pela Prop. 3 e pelo Teorema 2 de BG 2011, cada crença alcançável é determinada por um conjunto de literais conhecidos, de tamanho polinomial. Entre dois sensoriamentos informativos a dinâmica no nível de conhecimento é determinística.
  2. Cada sensoriamento informativo torna conhecido ao menos um literal antes desconhecido. Logo todo ramo do plano tem no máximo n_c pontos de ramificação, onde n_c é o número de fluentes ocultos.
  3. Algoritmo: AND/OR em profundidade com no máximo n_c níveis. Em cada nível, (i) escolher existencialmente o próximo estado de conhecimento em que um sensor ativa ou a meta vale; (ii) verificar a alcançabilidade determinística em NPSPACE = PSPACE (Savitch); (iii) ramificar universalmente nos ≤ 2 resultados. A verificação de que um literal é consequência de R ∪ Υ é coNP, portanto dentro de PSPACE.
  4. Espaço total: poly × poly. Logo plano existe ∈ PSPACE.
  5. A dificuldade vem do planejamento clássico (Bylander), que é caso particular (sem incerteza).
  6. Conclusão: **PSPACE-completo para problemas simples**, contra EXPSPACE no caso geral determinístico.
- [INF] **Ressalvas.** O argumento é sobre **existência** de plano. O plano explícito (árvore ou política) pode ter tamanho exponencial. Isso precisa ser demonstrado com cuidado, inclusive a semântica dos sensores automáticos de BG 2011 (disparam quando C vale) contra a escolha do agente no PO-PRP.
- [INF] **Relação com "SOMA em vez de PRODUTO".** O resultado de complexidade geral de Rintanen não distingue fatores. A "soma" aparece na literatura em dois lugares:
  - No número de replanejamentos do LW1: o Teorema 13 limita as iterações pela soma das cardinalidades das crenças por variável.
  - Na largura de JAIR 2014: variáveis **determinadas**, como a posição do agente, não contam para a largura.

  A tese deveria ancorar a sua alegação nesses dois resultados e diferenciá-la deles. Uma alegação plausível de novidade é sobre o espaço de busca do planejador no nível superior: |X| + |Π| em vez de |X| × |Π|, graças à interface por eventos.

### Gaps
- Não encontrei, nesta busca limitada, nenhum trabalho que dê a complexidade da existência de plano para "simple contingent problems" (BG 2011) ou para "static hidden variables". O argumento de PSPACE acima é meu e deve ser verificado ou provado. Pode existir em literatura que não li, por exemplo resultados de largura limitada para o contingente em Albore et al. 2009.
- Não confirmei o resultado "contingente de comprimento polinomial com sensoriamento" em Baral, Kreinovich & Trejo 2000 (ver nota [V-ANT] de que essa afirmação é frequentemente repetida sem verificação).
- A paginação exata do volume do ICAPS 2004 (345–354) vem da lista de referências do PO-PRP, não do índice oficial.

---

## P4. Algum planejador qualitativo explora um fator grande, totalmente observável, numérico ou geométrico, por hierarquia? Que benchmarks são usados (wumpus, doors, localize, colorballs, unix, rocksample) e que tamanhos foram alcançados?

### Takeaway
Na linha qualitativa (Geffner, Bonet, Shani, Brafman, Muise), o fator grande observável é a **posição do agente numa grade**, tratada como variável **determinada** (JAIR 2014, LW1 Def. 4). Isso faz com que ele **não entre na largura**. É o mecanismo formal mais próximo da "soma em vez de produto" da tese. Mas a posição não é tratada por hierarquia: a grade está aterrada no PDDL e o planejador clássico a resolve. Hierarquia com nível geométrico ou contínuo aparece só em TAMP sob observabilidade parcial (Kaelbling & Lozano-Pérez; Hadfield-Menell et al.; Garrett et al.; Phiquepal & Toussaint), quase sempre probabilística (crenças por partículas, determinização) e **sem garantias de completude qualitativas**. Não achei trabalho que combine **contingente/FOND qualitativo com completude** e um **nível geométrico separado ligado por eventos**. Esse parece ser o nicho da tese.

### Cited Findings

**Fator observável como variável determinada**
- JAIR 2014 [V-TC]: "Wumpus, where the non-static variable for the agent location is determined" (Teorema 33 e discussão, p. 940). Variáveis determinadas são "memory variables" (Def. 31) — [PDF](https://jair.org/index.php/jair/article/download/10901/25996).
- LW1 [V-TC]: "the width in a domain like Wumpus is given by the max number of monsters or pits (the agent position is a determined variable)" (p. 3).
- BG 2011, discussão de trabalhos relacionados (p. 1) [V-TC]: precondições divididas em "hidden preconditions and known preconditions", por exemplo "the agent is at the door and that the door is open. If the agent always knows its location…".
  - São citados freespace assumption planning (Koenig, Tovey & Smirnov, AIJ 147, 2003), PAO* (Ferguson, Stentz & Thrun, ICRA 2005), preferências sobre informação faltante (Likhachev & Stentz, AIJ 173, 2009), safe assumptions (Albore & Bertoli, ICAPS 2006) e continual planning (Brenner & Nebel, JAAMAS 19, 2009).
  - Essa é a estrutura "x observável, c oculto" da tese, em versão plana.

**Benchmarks e tamanhos (online)**
- **K-replanner** (BG 2011, Tabela 1, p. 5) [V-TC]. FF, 1800 s, 2 GB, 545 instâncias.
  - Domínios: freespace 134/140, doors 69/90, wumpus 70/70, kill-wumpus 30/30, colored-balls 26/75, trail 133/140.
  - Uma instância 9×9 de colored-balls com 18 bolas de 4 cores tem "more than (81·4)^18 = 1.54×10^45 possible initial states".
- **LW1** (AAAI 2014, Tabelas 1 e 2, pp. 5–6) [V-TC].
  - Todas as instâncias resolvidas em: clog huge, colorballs 9-5 e 9-7 (1000/1000), doors 17 e 19, ebtcs 50 e 70, elog 7, localize 15 e 17, medpks 199, rocksample 8-12 e 8-14, unix 3 e 4, wumpus 5d até **25d**.
  - O K-replanner falha em localize e rocksample. O HCP falha em localize.
  - Wumpus "rico" (monstros, poços e ouro desconhecido): 5×5, 10×10 e **15×15** com 100/100.
  - Minesweeper até 8×8: 43/100.
- **Belief tracking** (IJCAI 2013, arXiv 1909.13778) [V-ANT]:
  - Wumpus 30×30 com 32 poços e 32 wumpus: 89% de vitórias, 4,7 ms por decisão.
  - Minesweeper 16×16 com 40 minas: 79,8%.
  - Battleship 10×10 — [arXiv](https://arxiv.org/pdf/1909.13778).
- **Comparação entre planejadores** [V-ANT, BG 2013/2019]:
  - Wumpus: offline n = 7; CLG e SDR n = 20; K-replanner n = 40.
  - SDR chega a doors 17, localize 17, colorballs 9×9 com 7 bolas, wumpus 20, unix 4.
  - Brafman & Shani acrescentaram RockSample (8×8, 4 a 14 pedras), MasterMind e Wumpus com becos sem saída — [Brafman & Shani 2012](https://arxiv.org/pdf/1401.6048).

**Benchmarks e tamanhos (offline)**
- **PO-PRP** (Tabela 1, p. 2327) [V-TC]. 1 h, 2 GB, contra CLG offline.
  - Resolve cballs-4-3, cballs-10-1, ctp-ch-20, doors-9 e **wumpus-15**.
  - CLG excede o tempo em wumpus-15 e ctp-ch-20.
  - Todos falham em doors-11, wumpus-20 e cballs-10-2.
  - O tamanho do plano condicional cai de 362 615 (CLG) para 2 669 (PO-PRP) em wumpus-10.

**TAMP sob observabilidade parcial**
- **Garrett, Paxton, Lozano-Pérez, Kaelbling & Fox, "Online Replanning in Belief Space for Partially Observable Task and Motion Problems"**, ICRA 2020 [V-TC] — [arXiv 1911.04577](https://arxiv.org/abs/1911.04577)
  - SSP híbrido em espaço de crenças, formulado em PDDLStream.
  - **Crença fatorada** "as the product of independent posterior distributions over each variable". A configuração do robô e os ângulos de portas e gavetas têm estimativa pontual, isto é, são tratados como observáveis. As poses dos objetos usam filtro de partículas.
  - Determinização "self-loop" com custos transformados.
  - Replanejamento com "reuse-enforced" estrutura do plano anterior.
  - Garantia só informal: com restrição de plano decrescente e sem becos sem saída, a meta é atingida com probabilidade 1.
  - Tarefas Inspect, Stow, Swap e Cook numa cozinha simulada e num robô real. Sem benchmarks de escala.
  - O artigo classifica trabalhos anteriores como abstrações discretas (Phiquepal & Toussaint 2017; Wang, Chaudhuri & Kavraki 2018; Srivastava et al. 2018) ou "fluent-based" (Kaelbling & Lozano-Pérez IJRR 2013; Hadfield-Menell et al. IROS 2015).
- **Kaelbling & Lozano-Pérez** [V-R]. IROS 2011 (ponto de partida hierárquico, "HPN in belief space"): exemplo de alarme com localização discreta e portas contínuas — [PDF](https://people.csail.mit.edu/lpk/papers/IROSKR11.pdf). Versão de revista: "Integrated task and motion planning in belief space", IJRR 2013 (citação confirmada nas referências de Garrett et al.; conteúdo [NV]).
- **Hadfield-Menell, Groshev, Chitnis & Abbeel**, "Modular task and motion planning in belief space", IROS 2015, pp. 4991–4998. Citação [V-TC] via Garrett et al.; conteúdo [NV].
- **Phiquepal & Toussaint**, "Combined task and motion planning under partial observability: An optimization-based approach", RSS workshop 2017 e ICRA 2019. Citação [V-TC] via Garrett et al.; conteúdo [NV].
- **Curtis et al.**, arXiv 2403.10454 [V-R, trecho de busca]. TAMP com incerteza e risco. Observa que planos contingentes de TAMP existentes "operate in state space and assume prior transition probabilities" — [arXiv](https://arxiv.org/pdf/2403.10454v1).
- **Thomas et al.**, TMP para navegação em espaço de crenças [V-R] — [arXiv 1910.11683](https://arxiv.org/pdf/1910.11683).

**Decomposição "soma vs produto" em planejamento clássico**
- **Gnad & Hoffmann, "Star-topology decoupled state space search"**, *AIJ* 257:24–60, 2018 [V-R] — [dblp](https://dblp.org/rec/journals/ai/GnadH18); [PDF](https://ai.dmi.unibas.ch/research/reading_group/gnad-et-al-stardecoupling.pdf)
  - "Decoupled states" representam conjuntos de estados.
  - O número de estados desacoplados pode ser exponencialmente menor que o de estados.
  - A origem é a fork decoupling (SoCS 2015, [DOI](https://doi.org/10.1609/socs.v6i1.18348)).
  - Não achei extensão para observabilidade parcial ou FOND.

### Inferences
- [INF] Os domínios-padrão da linha BG (freespace, doors, wumpus, kill-wumpus, colored-balls, trail, rocksample) têm exatamente a estrutura da tese: grade com posição conhecida, mais fatos ocultos estáticos sobre células. Servem como **benchmarks de comparação direta**. A tese poderia rodar LW1, K-replanner, PO-PRP e PR2 sobre versões "achatadas" (grade e símbolos no mesmo PDDL) dos seus domínios e mostrar onde a separação em dois níveis ganha. Por exemplo, quando x é grande ou contínuo e o aterramento da grade explode.
- [INF] **Diferencial defensável em relação à linha BG.** Lá o fator observável entra no mesmo problema clássico e é aterrado, e o ganho está na **largura** (rastreamento de crença), não no **espaço de busca** do planejador. A tese reivindica ganho no espaço de busca e na composição entre níveis. Precisa mostrar que o planejador clássico sobre o problema achatado (por exemplo o FF no K-replanner) de fato sofre o produto, e que a interface por eventos o evita sem perder completude.
- [INF] **Diferencial em relação a TAMP em espaço de crenças.** Esses trabalhos usam crenças probabilísticas (partículas) e determinização, sem completude qualitativa. A tese oferece conhecimento trivalorado, regras Υ e resultados de correção e completude no estilo BG. O preço é exigir um x totalmente observável e independente de c, hipótese que Garrett et al. também adotam implicitamente para a configuração do robô.
- [INF] Star-topology decoupling (centro e folhas) é o análogo clássico mais próximo da "soma em vez de produto". Vale citar e distinguir: na tese, o acoplamento é por eventos fixos e o fator folha (c) é oculto.

### Gaps
- Não li Kaelbling & Lozano-Pérez IJRR 2013, Hadfield-Menell et al. 2015 nem Phiquepal & Toussaint 2019. As descrições são secundárias.
- Não encontrei nenhum planejador contingente/FOND **hierárquico** qualitativo (HTN com sensoriamento, macro-ações sobre crenças) com garantias. Kuter et al. 2007 ("Conditionalization", workshop ICAPS), citado no PO-PRP, é o candidato mais próximo e não foi lido.
- Não verifiquei se Gnad & Hoffmann ou sucessores estenderam a decoupled search para FOND ou observabilidade parcial (a busca não encontrou nada).
- Tamanhos de benchmark de CLG, SDR, MPSR e HCP vêm de notas anteriores ou de tabelas de terceiros, não das tabelas originais.
