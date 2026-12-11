# Revisão dos Related Works — afirmações e fontes

Para cada afirmação do texto atual (`latex/related.tex`): o que o artigo citado de fato diz (com
seção/página do PDF), o veredito e o que eu sugiro. Li todos os artigos abaixo nesta rodada, exceto
o Contingent-FF (indicado).

Legenda: **OK** = a afirmação se sustenta · **AJUSTAR** = impreciso, precisa reformular ·
**RISCO** = algo que um revisor pode usar contra nós.

---

## Resumo dos pontos que mais importam

1. **K-replanner (bonet2011) é o trabalho mais próximo do HKNP, mais que o Rozek.** Usa K-literais,
   sensores passivos (disparam sozinhos quando a condição vale), invariantes que inferem fatos
   ocultos (papel das nossas regras de atualização), conhecimento monotônico, replanejamento online
   com planejador clássico, e domínios de grid com objetos ocultos (`colored-balls` ≈ Forja).
   Diferença real: ele **supõe valores convenientes** para o que não sabe e planeja para
   revelá-los; o HKNP não supõe nada e explora por contagem. Além disso, ele recebe o mapa e a
   dinâmica completos; o HKNP aprende o modelo de navegação. Um revisor da escola do Geffner vai
   perguntar por que não é baseline. Hoje o texto trata o K-replanner em meia frase.
2. **"Esforço exponencial no número de fatos ocultos" é contestável para o CLG (albore2009).** Eles
   provam que a tradução é polinomial quando a *largura contingente* é limitada, e que quase todos
   os benchmarks têm largura 1. O que cresce exponencialmente com segurança é o **tamanho do plano
   contingente** (a árvore cobre cada combinação de observações; ex.: doors-9 com >46 mil ações).
   Sugiro trocar "effort" por "the size of their plans".
3. **PKS também tem regras de atualização** (já corrigido no texto). A diferença é que o PKS ramifica
   sobre cada sensoriamento.
4. **Bolander não é "em vez de estados possíveis"**: generaliza conjuntos de mundos possíveis (já
   corrigido).
5. **"The closest work we know" (Rozek) deveria ir para o K-replanner**, ou ser retirado.

---

## Parágrafo 1 — Planning with incomplete information

### 1.1 "Offline contingent planners reason about every state the world may be in, and build a plan or policy that works in all of them \citep{hoffmann2005,albore2009}."

- **Contingent-FF (hoffmann2005)** — *não consegui abrir o PDF nesta rodada (o host bloqueou);
  o que segue é de memória, confira.* Busca para frente AND-OR no espaço de crenças; a crença é
  representada implicitamente pela sequência de ações + CNF com checagens SAT; produz uma árvore de
  plano com um ramo por resultado de sensoriamento.
  PDF: https://typeset.io/pdf/contingent-planning-via-heuristic-forward-search-with-yks2ilkzt4.pdf
  · página AAAI: https://aaai.org/?p=79651
- **CLG (albore2009)** — https://www.ijcai.org/Proceedings/09/Papers/271.pdf
  - §1 (p.1623): contingente "usually [cast] as a non-deterministic (AND/OR) search problem in
    belief space". Eles traduzem P em um problema FOND X(P) **no espaço de estados**, cujos
    literais representam crenças.
  - §4 (p.1624): a solução é uma *policy tree*; um nó tem dois filhos quando a ação é de
    sensoriamento.
  - §7 (p.1627): CLG tem modo **offline** (considera os dois resultados de cada observação) e modo
    **online/execução** (sorteia um resultado e segue).
- **Veredito: OK, com nuance.** "build a plan or policy that works in all of them" está correto
  para o modo offline. "reason about every state" é verdade para o Contingent-FF; para o CLG é
  verdade em termos de cobertura (a árvore cobre todas as observações), mas ele não enumera estados
  — usa literais K/t. Se quiser ser preciso: "build a plan that covers every possible outcome of
  their observations".

### 1.2 "This is what makes them complete, and also what makes their effort grow exponentially with the number of hidden facts."

- **CLG** §5 (p.1625), Teorema 6: a tradução completa X_{S0} "is exponential in the number of
  uncertain fluents in the initial situation of P, in the worst case". Mas §5.2 (p.1626),
  Teorema 14: X_i é **polinomial** e completa se a largura w(P) ≤ i, e "the contingent width of
  almost all contingent benchmarks turns out to be 1".
- §8, Tabela 1 (p.1627): os planos completos explodem em tamanho (doors-9: 46 024 ações;
  cballs-4-3: 1 136 920 ações), e o texto (p.1628) diz que no modo online o CLG resolve instâncias
  "for which building a full contingent plan is not feasible due to its size".
- **Veredito: AJUSTAR.** Um revisor pode citar o próprio CLG: a *representação* não é
  exponencial para largura 1. O que é exponencial é o **tamanho do plano**.
  Sugestão: "…and also what makes the size of their plans, and the effort to build them, grow
  exponentially with the number of hidden facts." Verifique também qual contingente usamos no
  Experimento B e se ele se encaixa nessa descrição.

### 1.3 "Online replanners avoid this cost by planning under assumptions and replanning when observations contradict them; the K-replanner, for instance, assumes convenient values for the unknown fluents \citep{bonet2011}."

- **K-replanner (bonet2011)** — https://www.ijcai.org/Proceedings/11/Papers/324.pdf
  - §1 (p.1936): descreve exatamente a família: "A) make the most convenient assumption about the
    values of the hidden variables, B) execute the plan…, C) revise the assumptions and replan, if
    during the execution, the observations refute the assumptions". Cita freespace assumption
    (Koenig et al. 2003).
  - §3.2 (p.1939), Def. 7: as suposições são ações A(C,L) e A(C,¬L) no problema clássico K(P)[s].
  - §5 (p.1941): "generalizes and makes precise the idea and the scope of 'planning under
    optimism'".
- **Veredito: OK.** A descrição está fiel.

### 1.4 "HKNP, in contrast, makes no assumption about what it does not know: it plans only with what it knows and, when this is not enough, explores the world instead of replanning."

- **Veredito: OK como diferença, mas RISCO por omissão.** Pontos do K-replanner que se sobrepõem
  ao HKNP (confira nas páginas):
  - §2.1 (p.1937): sensores são pares (C,L) que "trigger when their preconditions hold" → também
    são **observações passivas**, como o nosso Ω.
  - §3 (p.1938), Teorema 2 e Prop. 3: em problemas "simple", a crença é só o conjunto de literais
    verdadeiros + invariantes, e o **conhecimento é monotônico**. Isso é muito próximo do nosso Π
    (e da Assumption 2).
  - §3.1 (p.1938), Def. 4: tradução K'(P) com KL/K¬L — os nossos K-literais; o componente D'
    usa invariantes para inferir literais (KC ⊃ KL), papel parecido com o das nossas regras δ_R.
  - Prop. 9 (p.1940), "Exploration or Exploitation": cada prefixo executado ou atinge a meta ou
    ativa um sensor.
  - §4 (p.1940): domínios `freespace`, `doors`, `wumpus`, `colored-balls` (grid, bolas com
    posição e cor desconhecidas — muito parecido com a Forja).
  - Restrições: hidden fluents não podem aparecer no corpo de efeitos condicionais; o espaço deve
    ser conectado (Teorema 11).
- **Diferenças reais que podemos afirmar:** (i) ele supõe valores e planeja para revelá-los; o HKNP
  não supõe e explora por contagem; (ii) ele recebe o modelo completo (mapa e dinâmica); o HKNP
  constrói o modelo de navegação pela experiência; (iii) não há separação em níveis nem contact
  points.
- **Sugestão:** dar ao K-replanner duas frases com essas diferenças, e decidir como responder à
  pergunta "por que não é baseline". Uma resposta honesta seria que ele precisa do modelo
  navegacional completo, que o HKNP não recebe.

### 1.5 "Its plans are therefore always executable, at the price of the exploration they require."

- **Veredito: OK**, desde que o modelo navegacional H seja determinístico e as precondições
  conhecidas valham (é o que o HKNP garante por construção). Não depende de artigo externo.

---

## Parágrafo 2 — Planning with what is known

### 2.1 "Epistemic planning represents knowledge with dynamic epistemic logic, which generalizes sets of possible states and can also express what other agents know \citep{bolander2011}."

- **Bolander & Andersen 2011** — https://www2.imm.dtu.dk/~tobo/bolaea_epis.pdf
  - Resumo (p.9): "Epistemic logic is a significantly more expressive … method for representing
    knowledge … than belief states"; permite "planning according to the knowledge (and iterated
    knowledge) of other agents".
  - §1 (p.10): "epistemic logic is at least as expressive as belief states … and … much more so".
  - §2, Def. 1 (p.11): estados são modelos de Kripke (mundos + relação de indistinguibilidade).
  - §6 (p.20–21): no caso de um agente, reproduz planejamento proposicional e observabilidade
    parcial (exemplo `openBox`, distinção plan-time/run-time).
  - Resultado: decidível com um agente, semi-decidível com vários (resumo).
- **Veredito: OK** (após a correção). A versão anterior ("rather than the possible states")
  estava errada.

### 2.2 "PKS … plans over databases of facts the agent knows, updated by the effects of its actions and by domain-specific rules, with a sound but incomplete inference \citep{petrick2002}."

- **Petrick & Bacchus 2002** — https://www.cs.nmsu.edu/~tson/classes/spring04-579/petricbacchus.pdf
  - "Databases" (p.3): K_f (literais conhecidos, sem mundo fechado), K_w (sabe-se-se, de
    sensoriamento), K_v (valores de funções), K_x (ou-exclusivo, p.3–4).
  - "Querying a knowledge state" (p.4): o algoritmo de inferência IA "is shown to be sound … IA is,
    however, incomplete".
  - "Domain specific update rules" (p.5): regras C ⇒ E "triggered in any knowledge state where the
    preconditions … are satisfied".
- **Veredito: OK.**

### 2.3 "PKS builds conditional plans that branch on the outcome of each sensing action, and therefore still plans for every contingency."

- "Knowledge-based planning", Tabela 2 (p.6): o algoritmo escolhe entre adicionar ação ou
  ramificar sobre α ∈ K_w; "Since at plan time the planner does not know which branch will be taken
  it must build a plan to solve for both contingencies."
- **Veredito: OK.** Nuance: a ramificação é uma *escolha* do planejador (só ramifica quando
  precisa), não obrigatória a cada sensoriamento. Se quiser precisão total: "that branch on the
  outcomes of its sensing actions".

### 2.4 "HKNP never branches; its knowledge grows from observations it receives passively as it acts…"

- **Veredito: OK em relação ao PKS** (lá o conhecimento novo vem de ações de sensoriamento,
  p.3 K_w). **RISCO:** a observação passiva *não* é exclusiva nossa — o K-replanner também tem
  sensores passivos (ver 1.4). Não apresentar isso como novidade.

### 2.5 "Its update rules are also a local, sound and incomplete alternative to logical filtering, which tracks the possible states exactly and remains compact only for restricted classes of actions \citep{amir2003}."

- **Amir & Russell 2003** — https://aima.eecs.berkeley.edu/~russell/papers/ijcai03-filter.pdf
  - Def. 2.1 e Teorema 3.1 (p.2–3): filtragem exata da crença como fórmula.
  - Teorema 3.5 (p.4): existe sistema em que a representação fica super-polinomial.
  - §4 (p.4–7): compacta indefinidamente para STRIPS não-determinístico e ações que permutam
    estados; senão, fornecem uma aproximação mais fraca.
- **Veredito: OK.** "sound" do nosso lado depende da Assumption 2 (regras consistentes). Vale
  verificar se o texto do framework deixa isso explícito.

---

## Parágrafo 3 — Factored and hierarchical models

### 3.1 "Mixed-observability MDPs \citep{ong2010} split the state as we do, into a fully and a partially observable part; RockSample, one of their benchmarks, has the same structure as Forja…"

- **Ong et al. 2010** — https://www.comp.nus.edu.sg/~leews/publications/tro09momdp.pdf
  - §3.1 (p.5): s=(x,y), x totalmente e y parcialmente observável; T_X(x,y,a,x') =
    p(x'|x,y,a) → **a transição de x pode depender de y** (não há separação em níveis).
  - §3.1 (p.6): o espaço de crença vira união de subespaços B_Y(x).
  - §4 (p.9): solver point-based SARSOP, com recompensa, offline.
  - §5.1 (p.13): RockSample — "The rover always knows its own position exactly, as well as those of
    the rocks. However, it does not know which rocks are valuable."
- **Veredito: OK.** Nota: o RockSample é de Smith & Simmons (2004); "one of their benchmarks" está
  correto (é benchmark usado por eles), mas não diz que foram eles que criaram.

### 3.2 "They are, however, probabilistic, require the full model in advance and are solved offline over beliefs, without separating the two parts into levels."

- Mesmas páginas acima (tupla do modelo p.5; Algoritmo 1 p.9).
- **Veredito: OK.**

### 3.3 "Hierarchical planning in belief space \citep{kaelbling2013} separates a symbolic from a geometric level and, like HKNP, plans over a symbolic description of what the robot knows, but this description is probabilistic and the geometric model is given."

- **Kaelbling & Lozano-Pérez 2013** — https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf
  - Resumo (p.1): planejamento no espaço de crença por regressão hierárquica; "a vocabulary of
    logical expressions that describe sets of belief states".
  - §1.1 (p.4): "Our description of the effects of the robot's actions … will not be in terms of
    their effect on the state of the external world … but in terms of their effect on the logical
    assertions that characterize the robot's belief" → é planejamento sobre descrição do
    conhecimento.
  - §4.1.2 (p.19): fluentes como BLoc(l, ε) = "Pr(S=l) ≥ 1−ε" → probabilístico.
  - §3.2.1 (p.17–18): BHPN replaneja quando a crença sai do envelope do plano.
  - §5.1 (p.32): primitivas chamam RRT sobre a configuração MAP → modelo geométrico dado.
- **Veredito: OK.** Diferença adicional que não está no texto: eles **replanejam**; nós exploramos.

### 3.4 "Task and motion planning \citep{garrett2020} also separates the two levels, under full observability."

- **PDDLStream** — https://arxiv.org/abs/1802.08705
  - §3 (p.2): formalização sobre STRIPS com estado completo (closed world).
  - Resumo/§1: streams como amostradores caixa-preta; sem incerteza.
- **Veredito: OK.** Se faltar espaço, é a primeira citação a sair.

### 3.5 "HKNP, in contrast, learns its navigational model from experience and links the two levels only at contact points."

- **Veredito: OK** (afirmação sobre o nosso método).

### 3.6 "The closest work we know is … \citep{rozek2024}, which also plans at an abstract level over predicates whose values are revealed during execution, and learns the low level by reinforcement learning."

- **Rozek et al. 2024** — https://ctpelok77.github.io/papers/aaai2024c.pdf (2 páginas)
  - Resumo (p.1): "improve exploration when the agent knows possible valuations of unknown
    predicates and how to discover them"; o plano abstrato decompõe o POMDP em "a tree of
    semi-POMDPs".
  - "Background" (p.1): extensão do PaRL; cada operador vira uma opção.
  - "Modeling Uncertainty" + Fig. 1 (p.2): modelo FOND com "discovery effects" via `oneof`
    (chave amarela / roxa / ausente).
  - "Defining Options" (p.2): "we rely on replanning".
  - "Preliminary Evaluations" (p.2): uma instância MiniGrid, visão 3×3, PPO/A2C.
- **Veredito: AJUSTAR "closest".** Pelo que li, o **K-replanner é mais próximo** (ver 1.4).
  Sugestão: tirar "The closest work we know" e escrever "Partially observable hierarchical RL with
  AI planning \citep{rozek2024} also plans…".

### 3.7 "Its abstract planner, however, enumerates the possible outcomes of each discovery, as in contingent planning, while HKNP plans only with what it knows and builds its navigational model without rewards."

- Fig. 1 e "Modeling Uncertainty" (p.2): os `oneof` enumeram os valores possíveis; o FOND gera
  política sobre eles.
- **Veredito: OK.**

---

## Fontes

- Hoffmann & Brafman 2005 (Contingent-FF): https://aaai.org/?p=79651
- Albore, Palacios & Geffner 2009 (CLG): https://www.ijcai.org/Proceedings/09/Papers/271.pdf
- Bonet & Geffner 2011 (K-replanner): https://www.ijcai.org/Proceedings/11/Papers/324.pdf
- Bolander & Andersen 2011: https://www2.imm.dtu.dk/~tobo/bolaea_epis.pdf
- Petrick & Bacchus 2002 (PKS): https://www.cs.nmsu.edu/~tson/classes/spring04-579/petricbacchus.pdf
- Amir & Russell 2003: https://aima.eecs.berkeley.edu/~russell/papers/ijcai03-filter.pdf
- Ong et al. 2010 (MOMDP): https://www.comp.nus.edu.sg/~leews/publications/tro09momdp.pdf
- Kaelbling & Lozano-Pérez 2013 (BHPN): https://lis.csail.mit.edu/pubs/tlp/IJRRBelFinal.pdf
- Garrett et al. 2020 (PDDLStream): https://arxiv.org/abs/1802.08705
- Rozek et al. 2024: https://ctpelok77.github.io/papers/aaai2024c.pdf

---

## Busca no Consensus (11/12) — trabalhos que NÃO citamos

Quatro buscas: replanejamento online sob observabilidade parcial; planejamento no nível do
conhecimento; MOMDP/observabilidade mista; planejamento simbólico + exploração em Minecraft.
Base só nos resumos; ler os artigos antes de citar.

### Muito próximos (RISCO se ficarem de fora)

- **Merlin et al. 2024, "Robot Task Planning Under Local Observability" (ICRA).**
  https://consensus.app/papers/details/w:c7e137c5-3250-4c05-ad90-660a32349fd8/
  Locally observable MDP (LOMDP): incerteza sobre atributos de objetos, sensor de alcance
  limitado. Processo em três etapas: "first, the robot plans using only observed objects; if that
  fails, it generates a target object that, if observed, could result in a feasible plan;
  finally, it attempts to locate and observe the target, replanning after each newly observed
  object." → É praticamente o laço do HKNP (planejar com o que se sabe; se falhar, buscar
  informação). Diferenças prováveis: a exploração deles é dirigida a um objeto-alvo; o HKNP
  explora por contagem e aprende o modelo navegacional; não há separação em níveis com contact
  points. **Prioridade máxima para ler e citar.**
- **Garrett et al. 2020, "Online Replanning in Belief Space for Partially Observable Task and
  Motion Problems" (ICRA) — SS-Replan.**
  https://consensus.app/papers/details/w:8e78df24-70f8-4f6f-933b-b0ded4af5f50/
  TAMP parcialmente observável com replanejamento online no espaço de crenças híbridas; o
  exemplo do resumo é "opening a drawer to observe its contents" — o mesmo exemplo da nossa
  introdução. Seria a citação certa no lugar do PDDLStream que tiramos.
- **Nguyen et al. 2022, "Hierarchical Reinforcement Learning Under Mixed Observability" (HILMO).**
  https://consensus.app/papers/details/w:a51927fc-0445-4350-9e64-f909f328cb56/
  Subclasse de MOMDP em que ações afetam o componente observável, que afeta o oculto;
  hierarquia de dois níveis que "restricts partial observability to the top level while the
  bottom level remains fully observable". → Mesma estrutura de dois níveis do HKNP, só que com
  RL e recompensa. Cabe no parágrafo de modelos fatorados, junto do MOMDP.

### Próximos (bons para posicionar)

- **Shani et al. 2013, "Heuristics for Planning under Partial Observability with Sensing
  Actions" (HCP).** https://consensus.app/papers/details/w:0f9512a8-453e-4dda-be76-091ef8fdc7a4/
  "In between sensing actions, one can use classical planning to derive the path to the next
  sensing action" — evita manter o espaço de crenças. Parecido com a ideia de planejar até um
  ponto de contato.
- **Bonet & Geffner 2014, LW1.**
  https://consensus.app/papers/details/w:ee362889-f905-46a7-b518-8eaca88453b3/
  Une o escopo do CLG à eficiência do K-replanner; o resumo confirma que o CLG é "complete for
  problems that have width 1" (reforça o ponto 1.2 acima).
- **Komarnitsky & Shani 2016; Maliah et al. 2021** — planos contingentes via replanejamento
  online; dizem que "a plan tree can be exponential in the number of state variables" — boa
  fonte para a frase sobre custo exponencial do contingente.
  https://consensus.app/papers/details/w:9a5c27b0-8af4-4b59-8269-25a9ddaef497/
- **Petrick & Bacchus 2004** (extensão do PKS) e **Oglietti 2005** (semântica formal do PKS) —
  não precisam entrar; `petrick2002` basta.

### Domínio (só se houver espaço)

- **Hill et al. 2023, MinePlanner** — benchmark de planejamento clássico em Minecraft.
  https://consensus.app/papers/details/w:679be845-3847-412d-a640-ee2ec6aff8cf/
- **Matthews et al. 2024, Craftax** e Crafter — benchmarks de RL com crafting e exploração.
- **Yang et al. 2021, MPPS** — ambiente 2D inspirado em Minecraft, parcialmente observado, com
  modelo generativo das regiões ocultas.

### Sugestão de mudança no texto (não aplicada)

1. Parágrafo 1: acrescentar LOMDP como o trabalho mais próximo ("plans using only observed
   objects and, when that fails, searches for an object that could make a plan feasible"),
   com a diferença do HKNP.
2. Parágrafo 3: trocar a frase "The closest work we know is…" (Rozek) — o LOMDP e o K-replanner
   são mais próximos; HILMO entra junto do MOMDP.
3. Se quiser recolocar TAMP, citar SS-Replan (parcialmente observável) em vez de PDDLStream.
