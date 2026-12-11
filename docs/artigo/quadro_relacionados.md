# Related Works — revisão frase a frase

Para cada frase do paper:
- 📄 **Paper:** o que escrevemos;
- 📚 **Literatura:** o que o artigo citado diz ou fez, com fonte;
- 🔗 **HKNP:** como se relaciona com o nosso trabalho.

[lido] = li o PDF · [resumo] = só o resumo · [memória] = não abri o PDF.

---

## Abertura

**1.** 📄 "We position HKNP with respect to three lines of research: planning with incomplete
information, planning over knowledge, and factored and hierarchical models of the state."
- 📚 Sem citação.
- 🔗 Cada linha corresponde a uma parte do HKNP: o que fazer com o que não se sabe, como
  representar o que se sabe, e a divisão em dois níveis.

---

## Planning with incomplete information

**2.** 📄 "Offline contingent planners build a plan that covers every possible outcome of their
observations \citep{hoffmann2005,albore2009}."
- 📚 Contingent-FF faz busca AND-OR no espaço de crenças [memória]. O CLG traduz o problema e
  gera uma árvore de política com um ramo por observação (§4, p.1624) [lido].
- 🔗 É o oposto do HKNP, que não planeja para toda contingência. O nosso baseline Contingent
  segue essa ideia.

**3.** 📄 "They are complete, but their plans can grow exponentially with the number of hidden
facts \citep{komarnitsky2016}, which is the cost that HKNP avoids."
- 📚 "In many cases a plan tree can be exponential in the number of state variables" (resumo)
  [resumo].
- 🔗 É o custo que o Experimento B mostra no Contingent e que o HKNP evita.

**4.** 📄 "Online planners avoid it as well."
- 📚 Sem citação; é uma ponte para os próximos trabalhos.
- 🔗 Coloca o HKNP junto dos planejadores online.

**5.** 📄 "The K-replanner \citep{bonet2011} plans with a classical planner, assuming convenient
values for the facts it does not know and replanning when an observation refutes them; like HKNP,
it interleaves planning and acting, but it relies on assumptions where HKNP explores."
- 📚 Traduz para literais conhecidos, transforma cada sensor em "suposições" e resolve com o FF
  (Def. 7, p.1939). Replaneja quando uma suposição é revelada (§3.3, p.1940). Resolve domínios
  com mais de 10^45 estados iniciais (p.1941) [lido].
- 🔗 **Igual:** planeja e age intercalando os dois, sobre literais conhecidos. **Diferente:** ele
  supõe valores; o HKNP não supõe e explora.

**6.** 📄 "\citet{merlin2024} plan only with the objects a robot has already observed and, when no
plan exists, search for an object that could make one feasible, which lets them solve tasks with
many hidden objects."
- 📚 **O que propõem:** o *locally observable MDP* (LOMDP), uma subclasse de POMDP orientado a
  objetos com quatro suposições (§III, p.2):
  1. o sensor tem alcance limitado;
  2. o sensor precisa de linha de visada;
  3. o robô tem duas sub-rotinas: `observe` (resolve os objetos ao alcance) e `find` (procura no
     ambiente);
  4. manipular exige observar, e um objeto observado fica conhecido (mundo estático).

  O mapa é dado por SLAM (p.2).
- 📚 **Algoritmo (Algoritmo 1, p.4):** um laço de três sub-rotinas.
  1. `MDP_plan(observados)`: planeja só com os objetos observados, com um planejador clássico
     (PDDL + Fast Downward, reescrevendo o PDDL a cada objeto novo).
  2. Se não há plano, `next_target`: escolhe um objeto não observado que poderia tornar o plano
     viável. Testaram escolha aleatória, uma heurística de relevância (-H) e priors de
     localização (-PR).
  3. `find_observe(alvo)`: navega pelos locais possíveis do alvo até observar algum objeto novo
     (não necessariamente o alvo) e volta ao passo 1.
- 📚 **Resultados (Tab. I, Fig. 2, p.5):**
  - No domínio de sanduíche (PBJ), com 15 objetos em 10 armários, o LOMDP resolve 93–98% das
    instâncias. O OO-POMCP (solver de POMDP orientado a objetos) resolve 0%, e um planejador com
    informação completa (MDP), 53%.
  - O LOMDP supera até o MDP com informação completa porque só observa o que é relevante
    ("scoping").
  - Também demonstram o método fazendo café num robô Spot.
  - [lido]
- 🔗 **Igual:** planejar só com o que já se sabe e buscar informação quando não há plano; mundo
  estático e conhecimento que só cresce (a nossa Assumption 2).

**7.** 📄 "HKNP follows the same principle; in addition, it infers facts through update rules,
explores by counts rather than toward a chosen object, and learns its navigational model instead
of receiving the map."
- 📚 Sem citação; continua a comparação com Merlin et al.
- 🔗 **Diferente:** regras de atualização (lá só há observação direta); exploração por contagem
  (lá é dirigida a um alvo); modelo navegacional aprendido (lá o mapa é dado). A frase não
  menciona os dois níveis nem as metas sequenciais.

---

## Planning with what is known

**8.** 📄 "PKS (Planning with Knowledge and Sensing) \citep{petrick2002} represents what the
agent knows, rather than the possible states of the world, as databases of known facts updated by
actions and by domain-specific rules, and scales better than planners over possible worlds on many
problems."
- 📚 Bases K_f, K_w, K_v e K_x (p.3–4); regras de atualização do domínio (p.5); "scales better"
  (resumo) [lido].
- 🔗 Literatura de base para a ideia de planejar sobre conhecimento.

**9.** 📄 "The knowledge base of HKNP follows the same idea."
- 📚 —
- 🔗 **Igual:** K_f ≈ Π; as regras do PKS ≈ δ_R.

**10.** 📄 "The two differ in how they use it: PKS builds conditional plans that branch on the
outcomes of sensing actions, while HKNP plans only with what it already knows and explores when no
plan exists."
- 📚 O planejador ramifica sobre fatos de K_w e resolve os dois ramos (Tabela 2, p.6) [lido].
- 🔗 **Diferente:** o PKS faz planos com ramos; o HKNP faz planos lineares e explora.

---

## Factored and hierarchical models

**11.** 📄 "Mixed-observability Markov decision processes (MOMDPs) \citep{ong2010} split the
state, as our framework does, into a fully and a partially observable part, which reduces the cost
of solving partially observable problems; they are, however, probabilistic and solved offline with
a full model."
- 📚 s=(x,y), com x observável e y oculto (§3.1, p.5); crença só sobre y; SARSOP offline.
  Acelera o solver muitas vezes em Tag, RockSample e AUV (Tab. 1, p.15) [lido].
- 🔗 **Igual:** a mesma divisão do estado. **Diferente:** é probabilístico, offline e precisa do
  modelo completo.

**12.** 📄 "\citet{nguyen2022} study the MOMDPs in which, as in HKNP, the observable part evolves
independently of the hidden one, and exploit this with two levels learned by reinforcement
learning: the upper level chooses where to go, and the lower level gets there."
- 📚 MOB-MOMDP: p(x'|x,a) não depende de y (eq. 3, p.3). O nível de cima escolhe uma pose-alvo a
  partir do histórico; o de baixo chega até ela (DDPG). Melhoram a taxa de sucesso e a eficiência
  amostral em tarefas MuJoCo e transferem para um UR5e real [lido].
- 🔗 **Igual:** a navegação é independente do fator oculto, e há dois níveis com a mesma divisão
  de papéis.

**13.** 📄 "HKNP shares this division of labour, but its levels are a planner over knowledge and a
search over experienced transitions, with no training."
- 📚 —
- 🔗 **Diferente:** os níveis deles são aprendidos com recompensa; os nossos planejam, sem treino.

**14.** 📄 "Belief-space task and motion planning \citep{kaelbling2013,garrett2020replan} also
separates a symbolic from a navigation level, as HKNP does, but reasons over probabilistic beliefs
and is given the map."
- 📚 BHPN: regressão hierárquica no espaço de crenças, com fluentes "probabilidade ≥ 1−ε"
  (p.19), num PR2 real. SS-Replan: crenças com partículas e replanejamento online; abre gavetas
  para observar (Fig. 1) [lido]. O nível de baixo é movimento (navegação e braço).
- 🔗 **Igual:** separa um nível simbólico de um nível de movimento. **Diferente:** crenças
  probabilísticas e modelo dado; o HKNP é qualitativo e constrói o modelo navegacional.

---

## Para decidir

- **Forma de citar.** Merlin e Nguyen estão como "X et al. fazem Y"; K-replanner, PKS e MOMDP
  só pelo nome do sistema; o TAMP só sustenta uma afirmação. Padronizar?
- **Frase 7.** Incluir os dois níveis e as metas sequenciais na diferença com Merlin et al.?
- **Fora por espaço:** Bolander 2011 (planejamento epistêmico), Amir & Russell 2003, Rozek 2024,
  PDDLStream.
