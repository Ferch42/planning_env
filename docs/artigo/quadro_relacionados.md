# Quadro comparativo dos Related Works

Texto de referência: `latex/related.tex` no commit 87d17a4 (navigation level).

Para cada trabalho: **o que dizemos** (frase do paper), **como citamos**, **o que o trabalho fez**,
**o que alcançou**, **como conversa com o HKNP** e **o que é diferente**.

Como citamos:
- **atribuição** = "X et al. fazem Y" (\citet);
- **sistema** = nomeia o sistema sem dizer quem propôs;
- **afirmação** = a citação só sustenta uma frase genérica.

Grau de leitura: **[lido]** PDF lido nesta sessão · **[resumo]** só o resumo ·
**[memória]** não consegui abrir o PDF.

---

## Resumo

| Trabalho | Como citamos | Ponto de contato com o HKNP | Diferença principal |
|---|---|---|---|
| Contingent-FF, CLG | afirmação | extremo oposto: planejar para toda contingência | HKNP planeja só com o que sabe |
| Komarnitsky & Shani 2016 | afirmação | custo exponencial que o HKNP evita | — |
| K-replanner | sistema | planeja e age online, intercalados | supõe valores; HKNP explora |
| Merlin et al. 2024 (LOMDP) | atribuição | planeja só com o que já observou | busca dirigida a objeto; mapa dado; sem regras de inferência |
| PKS | sistema | representa o que se sabe (≈ Π) | ramifica sobre sensoriamentos |
| Ong et al. 2010 (MOMDP) | sistema | mesma divisão do estado | probabilístico, offline, modelo completo |
| Nguyen et al. 2022 (HILMO) | atribuição | navegação independente do oculto; dois níveis | níveis aprendidos por RL |
| Kaelbling 2013; Garrett 2020 | afirmação | nível simbólico + nível de navegação | crenças probabilísticas; mapa dado |

---

## Parágrafo 1 — Planning with incomplete information

### Contingent-FF (Hoffmann & Brafman 2005) e CLG (Albore, Palacios & Geffner 2009)
- **O que dizemos:** "Offline contingent planners build a plan that covers every possible outcome
  of their observations."
- **Como citamos:** afirmação.
- **O que fizeram:**
  - Contingent-FF [memória]: busca para frente AND-OR no espaço de crenças, com crença implícita.
  - CLG [lido]: traduz o problema parcialmente observável num problema totalmente observável não
    determinístico, cujos literais representam crenças (§4, p.1624). Resolve com uma relaxação
    clássica e produz uma árvore de política, offline ou em modo de execução (§7, p.1627).
- **O que alcançaram:** o CLG escala melhor que Contingent-FF e POND nos benchmarks da época
  (Tabela 1, p.1627). Mostra que a tradução é polinomial quando a "largura contingente" é
  limitada, e que quase todos os benchmarks têm largura 1 (§5.2, p.1626).
- **Conversa com o HKNP:** representam o planejamento para toda contingência, que o HKNP não faz.
  O baseline Contingent do Experimento B segue essa ideia (busca AND/OR).
- **Diferença:** cobrem todos os resultados possíveis; o HKNP usa só o que já sabe.

### Komarnitsky & Shani 2016
- **O que dizemos:** "their plans can grow exponentially with the number of hidden facts, which is
  the cost that HKNP avoids."
- **Como citamos:** afirmação.
- **O que fizeram [resumo]:** constroem planos contingentes chamando repetidamente um solver
  online: executam até a próxima observação, ramificam e replanejam cada ramo. Representam a árvore
  como grafo para economizar memória.
- **O que alcançaram [resumo]:** escalam melhor que os planejadores offline da época. O resumo diz
  que "a plan tree can be exponential in the number of state variables".
- **Conversa com o HKNP:** sustenta a afirmação sobre o custo que o HKNP evita.

### K-replanner (Bonet & Geffner 2011)
- **O que dizemos:** "plans with a classical planner, assuming convenient values for the facts it
  does not know and replanning when an observation refutes them; like HKNP, it interleaves planning
  and acting, but it relies on assumptions where HKNP explores."
- **Como citamos:** sistema.
- **O que fizeram [lido]:**
  - Traduzem o problema para literais "sabe-se verdadeiro / sabe-se falso" (Def. 4, p.1938).
  - Cada sensor vira um par de ações de suposição (Def. 7, p.1939).
  - Um planejador clássico (FF) resolve.
  - Executam o plano até uma suposição ser revelada e replanejam (§3.3, p.1940).
- **O que alcançaram:**
  - Correção e completude para a classe de problemas "simples" com espaço conectado (Teo. 11).
  - Resolvem domínios cujos planos contingentes seriam grandes demais. Por exemplo, colored-balls
    9×9 tem mais de 10^45 estados iniciais (§4, p.1941).
- **Conversa com o HKNP:**
  - também intercala planejamento e execução;
  - também representa o conhecimento por literais conhecidos.
- **Diferença:** usa suposições otimistas; o HKNP não supõe e explora quando não há plano.

### Merlin et al. 2024 — Robot Task Planning Under Local Observability (LOMDP)
- **O que dizemos:** "plan only with the objects a robot has already observed and, when no plan
  exists, search for an object that could make one feasible, which lets them solve tasks with many
  hidden objects. HKNP follows the same principle; in addition, it infers facts through update
  rules, explores by counts rather than toward a chosen object, and learns its navigational model
  instead of receiving the map."
- **Como citamos:** atribuição.
- **O que fizeram [lido]:**
  - Definem o LOMDP, uma subclasse de POMDP orientado a objetos: o sensor tem alcance limitado e
    linha de visada, e um objeto observado fica conhecido (§III, p.2).
  - O Algoritmo 1 (p.4) segue três passos: planeja com os objetos observados (PDDL + Fast
    Downward); se falha, escolhe um objeto-alvo; procura até observar algum objeto novo.
  - O mapa vem de SLAM (p.2).
- **O que alcançaram:**
  - No domínio de sanduíche, resolvem tarefas com 10 armários e 15 objetos, que o OO-POMCP não
    resolve (Tabela I, p.5).
  - Superam também um planejador com informação completa, porque só observam o que é relevante
    (p.5).
  - Demonstração num robô Spot.
- **Conversa com o HKNP:** mesmo princípio de planejar com o que se sabe e buscar informação
  quando não há plano.
- **Diferenças:**
  - busca dirigida a um alvo, contra exploração por contagem;
  - só observação direta, contra regras de atualização;
  - mapa dado, contra modelo navegacional construído;
  - planejador de um nível, contra dois níveis com contact points.

---

## Parágrafo 2 — Planning with what is known

### PKS — Planning with Knowledge and Sensing (Petrick & Bacchus 2002)
- **O que dizemos:** "represents what the agent knows, rather than the possible states of the
  world, as databases of known facts updated by actions and by domain-specific rules, and scales
  better than planners over possible worlds on many problems. The knowledge base of HKNP follows
  the same idea. … PKS builds conditional plans that branch on the outcomes of sensing actions,
  while HKNP plans only with what it already knows and explores when no plan exists."
- **Como citamos:** sistema.
- **O que fizeram [lido]:**
  - Quatro bases de conhecimento: K_f (fatos conhecidos), K_w, K_v e K_x (p.3–4).
  - A inferência é correta e incompleta (p.4).
  - Regras de atualização do domínio (p.5).
  - O planejador busca para frente e ramifica sobre fatos de K_w (Tabela 2, p.6).
- **O que alcançaram:** "this more abstract representation … scales better" (resumo). Também
  suportam funções e variáveis de execução, o que planejadores sobre mundos possíveis não fazem.
- **Conversa com o HKNP:**
  - K_f corresponde a Π;
  - as regras correspondem a δ_R;
  - a inferência também é correta e incompleta.
- **Diferença:** planos condicionais com ramos, contra planos só com o que se sabe mais
  exploração. O PKS não tem nível de navegação.

---

## Parágrafo 3 — Factored and hierarchical models

### MOMDP (Ong, Png, Hsu & Lee 2010)
- **O que dizemos:** "split the state, as our framework does, into a fully and a partially
  observable part, which reduces the cost of solving partially observable problems; they are,
  however, probabilistic and solved offline with a full model."
- **Como citamos:** sistema.
- **O que fizeram [lido]:**
  - Fatoram o estado em s=(x,y), com x observável e y oculto (§3.1, p.5).
  - O espaço de crenças vira uma união de subespaços sobre y (p.6).
  - Adaptam o SARSOP, um solver point-based offline (§4, p.9).
- **O que alcançaram:** aceleram o SARSOP muitas vezes em Tag, RockSample e AUV (Tabela 1,
  p.15).
- **Conversa com o HKNP:** mesma divisão do estado em fator observável e fator oculto.
- **Diferença:** é probabilístico, com recompensa, modelo completo e política offline. A transição
  de x pode depender de y; no HKNP, a navegação não depende do fator oculto.

### HILMO (Nguyen, Yang, Baisero, Ma, Platt & Amato 2022)
- **O que dizemos:** "study the MOMDPs in which, as in HKNP, the observable part evolves
  independently of the hidden one, and exploit this with two levels learned by reinforcement
  learning: the upper level chooses where to go, and the lower level gets there. HKNP shares this
  division of labour, but its levels are a planner over knowledge and a search over experienced
  transitions, with no training."
- **Como citamos:** atribuição.
- **O que fizeram [lido]:**
  - Definem os MOB-MOMDPs, em que p(x'|x,a) não depende de y (eq. 3, p.3).
  - O nível de cima é recorrente e escolhe uma pose-alvo a partir do histórico.
  - O nível de baixo é condicionado à meta e treinado com DDPG + hindsight (§4, p.4–6).
- **O que alcançaram:**
  - (Quase) otimalidade quando a dinâmica de x é determinística (Teo. 1, p.8).
  - Melhor taxa de sucesso e eficiência amostral em tarefas MuJoCo de horizonte longo.
  - Política transferida para um UR5e real.
- **Conversa com o HKNP:**
  - mesma suposição de independência da navegação;
  - mesma divisão: um nível decide para onde ir, o outro chega lá.
- **Diferença:** os dois níveis são aprendidos por RL, com recompensa e treino. Não há base de
  conhecimento nem contact points.

### Belief-space TAMP — Kaelbling & Lozano-Pérez 2013 (BHPN) e Garrett et al. 2020 (SS-Replan)
- **O que dizemos:** "also separates a symbolic from a navigation level, as HKNP does, but reasons
  over probabilistic beliefs and is given the map."
- **Como citamos:** afirmação. Os dois trabalhos estão juntos.
- **O que fizeram [lido]:**
  - **BHPN:**
    - planejamento hierárquico por regressão no espaço de crenças;
    - fluentes do tipo "probabilidade ≥ 1−ε" (p.19);
    - replaneja quando a crença sai do envelope do plano (p.17–18);
    - movimento planejado com RRT sobre a configuração mais provável (p.32).
  - **SS-Replan:**
    - crenças com partículas por objeto (§III);
    - ação de detecção com atualização bayesiana no PDDLStream (§IV-A);
    - replanejamento online reaproveitando a estrutura do plano anterior (§VI);
    - abre gavetas para observar (Fig. 1).
- **O que alcançaram:**
  - BHPN: manipulação móvel com vários objetos num PR2 real.
  - SS-Replan: tarefas de cozinha em simulação e com um Panda real. A taxa de sucesso sobe com as
    restrições de reaproveitamento de plano (Tabela I).
- **Conversa com o HKNP:**
  - separam o nível simbólico do nível de movimento (navegação e manipulação);
  - o exemplo da gaveta é o mesmo da nossa introdução.
- **Diferença:** crenças probabilísticas e modelo de movimento dado, contra conhecimento
  qualitativo e modelo navegacional construído. Eles também planejam ações de observação; o HKNP
  observa enquanto se move.
- **Nota:** o nível de baixo deles é movimento, navegação e braço. Chamamos de "navigation level"
  para alinhar com o nosso texto.

---

## Pontos para você decidir na revisão

1. **Padronizar a forma de citar.** K-replanner, PKS e MOMDP aparecem como "sistema", e o TAMP
   como "afirmação". Passar para atribuição ("Bonet and Geffner (2011) propose…") e separar
   Kaelbling e Garrett custa algumas linhas.
2. **O que entra na diferença com Merlin et al.** O texto lista regras de atualização,
   exploração por contagem e modelo navegacional aprendido; não menciona os dois níveis nem as
   metas sequenciais.
3. **Trabalhos que saíram por espaço:**
   - Bolander & Andersen 2011 (planejamento epistêmico);
   - Amir & Russell 2003 (logical filtering);
   - Rozek et al. 2024;
   - PDDLStream.

   Os detalhes estão em `revisao_relacionados.md`.
