# Benchmarks de fabricação (crafting) e planejamento em mundos tipo Minecraft: posicionamento do Forja

Convenção de marcação usada em todas as afirmações:
- **[V]** verificado na fonte primária (texto do artigo lido nas páginas pertinentes, ou código-fonte lido).
- **[V2]** verificado só em fonte secundária confiável (outro artigo que descreve o trabalho).
- **[NV]** não verificado (memória, snippet de busca ou inferência). Não usar como fato na tese sem conferir.

## 1. Ficha técnica de cada benchmark (tamanho, observabilidade, geração, modelo de ação, receitas, inventário, objetivos, baselines, disponibilidade)

### Protocolo de busca (vale para todo o documento)
- **Data da busca:** 2026-12-02. Pesquisador único, sem dupla triagem.
- **Bases/ferramentas:** (a) alphaXiv `discover_papers` (índice arXiv) e `answer_pdf_queries` (recupera as páginas mais relevantes do PDF); (b) WebSearch geral (motor dos EUA); (c) leitor de repositório GitHub do alphaXiv (código do psketch); (d) PDF das atas do workshop IntEx@ICAPS 2017. Não usei Semantic Scholar nem Google Scholar diretamente.
- **Strings exatas:**
  1. alphaXiv discover: keywords `["Minecraft","PDDL","planning","crafting"]`; pergunta "Planning benchmarks in Minecraft-like or crafting domains using PDDL or symbolic planners, including partial observability and open-world, 2017-2026". 19 resultados.
  2. alphaXiv discover: keywords `["Crafter","Craftax","symbolic planner","partial observability","exploration","known model"]`; pergunta "Agents that use a known symbolic action model (PDDL or hand-coded) with a planner in Crafter, Craftax or Minecraft-like gridworlds under partial observability of the map…". 12 resultados.
  3. WebSearch: `Wichlacz Torralba Hoffmann "Construction-Planning Models in Minecraft" HPlan 2019` (10 resultados).
  4. WebSearch: `Polycraft World AI Lab PAL novelty PDDL planning agent` (10).
  5. WebSearch: `Roberts Piotrowski Aha "Automated planning with goal reasoning in Minecraft"` (10).
  6. WebSearch: `Roberts 2017 "goal reasoning" Minecraft PDDL numeric hybrid models IntEx workshop pdf` (10).
  7. WebSearch: `Craftax state of the art 2025 Craftax-1B Craftax-Classic 1M world model score` (10).
  8. Leitura direta por ID/URL (busca conhecida): arXiv 2109.06780 (Crafter), 2402.16801 (Craftax), 1611.01796 (policy sketches), 2312.12891 (MinePlanner), 2412.21033 (Plancraft), 2407.03969 (Craftium), 2301.11891 (PAL), 2401.03546 (NovelGym), 2611.32765 (EviCraft), 2312.12044 (XLand-MiniGrid), 2109.13202 (MiniHack), 2206.08853 (MineDojo), 2502.13006 (RAMP/NSAM), 2602.11468 (LIOS); atas IntEx 2017 (Roberts et al.); repositório github.com/jacobandreas/psketch (`worlds/craft.py`, `resources/craft/recipes.yaml`, `LICENSE`).
- **Total de resultados examinados (títulos/resumos):** cerca de 100 (19 + 12 + 7 buscas web × cerca de 10, com sobreposição).
- **Inclusão:** (i) ambiente ou benchmark de fabricação/coleta em grade 2D ou voxel tipo Minecraft; (ii) planejamento simbólico (PDDL/HTN/PDDL+) em domínios tipo Minecraft; (iii) trabalhos que combinam modelo de ação conhecido ou aprendido com mapa ou localização de objetos desconhecidos; (iv) benchmarks com LLM só quando trazem planejador ou oráculo de referência (Plancraft) ou tratam explicitamente de observabilidade (EviCraft).
- **Exclusão:** agentes LLM de Minecraft sem contribuição de benchmark (Voyager, JARVIS-1, Optimus, MineEvolve etc.); benchmarks de construção espacial (MineAnyBuild, MineCEraft); robótica doméstica sem estrutura de receitas, exceto LIOS/LOMDP, incluídos pela analogia direta com os pontos de coleta do Forja.
- **Lidos nas páginas pertinentes (as páginas recuperadas pelo `answer_pdf_queries`, que cobrem a seção do ambiente, as tabelas de resultados e os apêndices):** Crafter, Craftax, Andreas et al., MinePlanner, Plancraft, Craftium, PAL, NovelGym, EviCraft, XLand-MiniGrid, MiniHack, MineDojo, Roberts et al. 2017, RAMP, LIOS. Código lido: psketch.
- **Só resumo ou fonte secundária:** Wichlacz et al. 2019 (o PDF em homes.cs.aau.dk ficou **inacessível**: o host está fora da rede permitida da sessão); MineRL (Guss et al. 2019), NLE (Küttler et al. 2020), LOMDP (Merlin et al. ICRA 2024), NovelGridWorlds, Dedieu et al. 2025.
- **Bloqueios:** `gh api` não tem acesso ao repositório psketch (contornado pelo leitor do alphaXiv); homes.cs.aau.dk não resolve.

### Takeaway
Os benchmarks de RL (Craft world, Crafter, Craftax, MiniHack, XLand-MiniGrid, MineRL/MineDojo) são parcialmente observáveis, procedurais e com dinâmica que o agente precisa aprender. Os de planejamento (MinePlanner, Wichlacz, PAL/POGO, RAMP) entregam ao planejador o mapa inteiro, ou o mapa dentro de um raio, em PDDL. Nenhum deles tem árvore AND/OR com receitas alternativas explícitas como eixo de avaliação, e nenhum combina modelo conhecido, mapa desconhecido e conteúdo oculto mas estático em pontos de coleta conhecidos. Dois casos parciais se aproximam: os baús e as poções permutadas do Craftax, e os contêineres de conteúdo desconhecido do LIOS/LOMDP.

### Cited Findings

**(a) Craft world / policy sketches, Andreas, Klein & Levine, ICML 2017 (PMLR 70)**
- O ambiente é uma grade 2D discreta "inspirada em Minecraft". O agente interage com o objeto à frente via ação USE. Matérias-primas vão para o inventário, e estações de trabalho combinam ou transformam itens. Pontes permitem atravessar água e o machado permite quebrar pedra, dando acesso a regiões inicialmente inacessíveis [V] — [arXiv 1611.01796](https://arxiv.org/abs/1611.01796).
- O código tem `WIDTH = HEIGHT = 10`, com borda, o que deixa um interior de 8×8. A observação é uma janela local 5×5 (`WINDOW_WIDTH = WINDOW_HEIGHT = 5`, raio 2) mais uma visão grossa de 25×25 reduzida por max-pooling para 5×5. As features incluem ainda inventário, posição absoluta normalizada e direção. São 5 ações (4 movimentos e USE) e 3 workshops [V] — [psketch/worlds/craft.py](https://github.com/jacobandreas/psketch).
- Na geração, cada primitivo (iron, grass, wood) recebe 4 cópias em células livres aleatórias. Gold fica numa "ilha" cercada de água e gem numa "caverna" cercada de pedra. O RNG é `np.random.RandomState(0)`, então a sequência de cenários é determinística [V] — [psketch/worlds/craft.py](https://github.com/jacobandreas/psketch).
- As receitas são AND puras e **sem alternativas**: cada item tem exatamente uma receita, numa estação fixa (ex.: `bridge: wood 1 + iron 1 @ workshop2`; `axe: stick 1 + iron 1 @ workshop0`). São 9 receitas, 5 primitivos e, como "ambiente", boundary, 3 workshops, water e stone [V] — [psketch/resources/craft/recipes.yaml](https://github.com/jacobandreas/psketch).
- O inventário é um vetor de contagens **sem limite** (`n_inventory[thing] += 1`) [V] — [psketch/worlds/craft.py](https://github.com/jacobandreas/psketch).
- Os objetivos são 10 tarefas de crafting (make plank … get gem), com sketches de 2 a 5 subtarefas. A recompensa é esparsa, só no fim [V] — [arXiv 1611.01796](https://arxiv.org/abs/1611.01796).
- Na taxa de conclusão no crafting, o Modular (sketches) faz 0,89 em multitarefa, 0,77 em zero-shot e 0,76 em adaptação. As linhas de base fazem: Joint 0,49/0,01/–, Independent 0,44/–/0,01, Option–Critic 0,47/–/0,42 [V] — [arXiv 1611.01796, Tab. 1](https://arxiv.org/abs/1611.01796).
- O código é público, sob licença Apache-2.0, escrito em Python 2 com TensorFlow [V] — [github.com/jacobandreas/psketch](https://github.com/jacobandreas/psketch).

**(b) Crafter, Hafner, ICLR 2022**
- O mundo é uma grade de **64×64** gerada por OpenSimplex: campos, lagos, montanhas, cavernas, minérios, lava. Há um mundo novo por episódio, e toda a aleatoriedade é determinada por uma semente inteira [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
- A observação é uma imagem RGB 64×64 com vista local de **4 células a oeste e a leste e 3 ao norte e ao sul** (9×7), mais o inventário desenhado na imagem. À noite a visão fica restrita e ruidosa [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
- São 17 ações discretas. Ação sem pré-requisito vira no-op. Coordenadas e mapa semântico existem como informação privilegiada, proibida ao agente [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
- A árvore tecnológica é **linear e sem alternativas**: diamante ← picareta de ferro ← (fornalha, mesa, carvão, ferro, madeira) ← pedra ← picareta de madeira. Mesa e fornalha são colocadas pelo agente, não são fixas [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
- O jogo inclui sobrevivência (fome, sede, sono) e criaturas dinâmicas (zumbis, esqueletos, vacas). O episódio termina com a morte ou após 10.000 passos [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
- A avaliação usa **22 conquistas**, com orçamento de 1M passos. O score é a média geométrica das taxas de sucesso, S = exp(1/N Σ ln(1+s_i)) − 1 [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
- Scores relatados: humanos experientes 50,5±6,8%; DreamerV2 10,0%; PPO 4,6%; Rainbow 4,3%; Plan2Explore 2,1%; RND 2,0%; aleatório 1,6%. Nenhum agente coletou ferro ou diamante [V] — [arXiv 2109.06780, Tab. 1/A.1](https://arxiv.org/abs/2109.06780).
- O limite de inventário é de 9 por item [NV] (de memória; não aparece nas páginas lidas). A instalação é `pip install crafter` [V]; a licença MIT é [NV] — [danijar.com/crafter](https://danijar.com/crafter).

**(c) Craftax e Craftax-Classic, Matthews et al., ICML 2024 (PMLR 235)**
- O Craftax-Classic reimplementa o Crafter em JAX e roda até cerca de 250× mais rápido. Diferenças em relação ao Crafter: ruído de Perlin em vez de Simplex, número máximo de criaturas fixo e limite de 10 plantas [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801).
- A vista do mapa é **7×9 no Classic e 9×11 no Craftax**. A observação pode ser simbólica (one-hot por célula: bloco 37, item 5, criatura 36, mais luz; vetor de 1345 no Classic e 8268 no Craftax) ou em pixels (63×63 e 110×130). Há também um renderizador textual [V] — [arXiv 2402.16801, App. D.4](https://arxiv.org/abs/2402.16801).
- O Craftax tem **9 andares** procedurais (o Crafter tem um único mapa 64×64), 19 criaturas, combate físico/fogo/gelo, armadura, encantamentos, atributos e um chefe [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801).
- **Conteúdo oculto, relevante ao Forja:** um arco é encontrado "num baú aleatório no primeiro andar de masmorra" e livros também vêm de baús. Os efeitos das poções são **permutados aleatoriamente a cada episódio**, e o agente precisa descobrir o mapeamento cor→efeito por tentativa e erro [V] — [arXiv 2402.16801, §3.2](https://arxiv.org/abs/2402.16801).
- O inventário permite até **99 de cada item** [V] — [arXiv 2402.16801, App. D.4](https://arxiv.org/abs/2402.16801).
- Há 17 ações no Classic e 43 no Craftax, e 22 conquistas no Classic contra 65 no Craftax. As conquistas do Craftax valem 1, 3, 5 ou 8 por categoria (Basic, Intermediate, Advanced, Very Advanced), com máximo de 226 [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801).
- Protocolos: Craftax-1B (10⁹ interações, simbólico) e Craftax-1M (eficiência amostral) [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801).
- No Craftax-1B, PPO-RNN é a melhor linha de base. Nenhum método avança nas categorias difíceis, e RND, ICM e E3B não melhoram (E3B piora). O eixo da Fig. 3 vai até cerca de 16% da recompensa máxima [V]; o valor exato do PPO-RNN (cerca de 15%) é [NV] — [arXiv 2402.16801, Fig. 3–4](https://arxiv.org/abs/2402.16801).
- No Craftax-Classic, PPO com 1B passos chega a cerca de 90% da recompensa ótima em 51 minutos numa GPU [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801).
- O estado da arte em Craftax-Classic-1M seria Dedieu et al. (ICML 2025), com transformer world model: recompensa de 67,42% (v1) ou 69,66% (v3) e score de 27,91%, acima do humano em recompensa [NV, só snippet] — [arXiv 2502.01591](https://arxiv.org/abs/2502.01591); [PMLR v267](https://proceedings.mlr.press/v267/dedieu25a.html).
- O código está em [github.com/MichaelTMatthews/Craftax](https://github.com/MichaelTMatthews/Craftax) [V]; a licença (MIT) é [NV].

**(d) MiniHack / NetHack Learning Environment, Samvelyan et al., NeurIPS 2021 D&B; Küttler et al., NeurIPS 2020**
- O mapa do NetHack é **21×79** (glyphs, chars, colors). A observação é um dicionário que inclui o mapa global e **crops egocêntricos N×N configuráveis** (`*_crop`). As linhas de base usam crop 9×9 mais o mapa completo e as estatísticas [V] — [arXiv 2109.13202, App. B/D](https://arxiv.org/abs/2109.13202).
- As fases são descritas com `des-file`, que suporta subespecificação (objeto ou monstro aleatório em posição aleatória) e geração procedural (MAZEWALK, RANDOM_CORRIDORS). São mais de 580 tipos de monstro e 450 itens [V] — [arXiv 2109.13202](https://arxiv.org/abs/2109.13202).
- Há tarefas de navegação (Room 5×5/15×15, Corridor, KeyRoom etc.) e de habilidades (WoD, LavaCross, Quest). Nas versões "Dark", o agente só vê as células adjacentes [V] — [arXiv 2109.13202, App. C](https://arxiv.org/abs/2109.13202).
- Não existe crafting no sentido de árvore de receitas [V, por ausência nas tarefas descritas]. O NLE usa 1B passos no artigo original [V2 via Crafter] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
- O código está em [github.com/facebookresearch/minihack](https://github.com/facebookresearch/minihack) [V]; a licença Apache-2.0 é [NV].

**(e) MineRL / MineDojo, Guss et al., IJCAI 2019; Fan et al., NeurIPS 2022 D&B**
- O MineDojo tem 3.000+ tarefas: 1.581 programáticas (Survival, Harvest, Tech Tree, Combat) e 1.560 criativas, mais 64 "starter tasks". A observação traz RGB egocêntrico, inventário de 36 slots, voxels 3×3×3 ao redor, GPS e bússola. O LIDAR é privilegiado e fica fora da especificação do benchmark [V] — [arXiv 2206.08853, App. B](https://arxiv.org/abs/2206.08853).
- O MineRL v0.4 tem 11 tarefas e cerca de 60M quadros de demonstrações humanas. O MineRL v1.0 (VPT) acrescenta controle por mouse e teclado [V] — [arXiv 2206.08853, Tab. A.1](https://arxiv.org/abs/2206.08853).
- As receitas são as do Minecraft real, com alternativas (por exemplo, por tags de madeira) [NV para o MineDojo; ver Plancraft]. O mundo é 3D e quase infinito, e é lento: cerca de 72 passos/s no MineDojo [V] — [arXiv 2407.03969, Tab. 4](https://arxiv.org/abs/2407.03969).

**(f) Plancraft, Dagan, Keller & Lascarides, COLM 2025**
- O benchmark se limita à **GUI de crafting do Minecraft**: 46 slots (grade 3×3, slot de saída e 36 de inventário). As ações são `move` e `smelt`, com origem, destino e quantidade. São **634 receitas**, formadas (shaped) ou não (shapeless) [V] — [arXiv 2412.21033](https://arxiv.org/abs/2412.21033).
- É **totalmente observável e determinístico, sem navegação**. As observações são em texto ou imagem 664×704 [V] — [arXiv 2412.21033 §3.1–3.2](https://arxiv.org/abs/2412.21033).
- As tarefas são amostradas como árvores de dependência a partir do item-alvo, com 4, 8 ou 16 itens distratores. São 1.145 de treino, 570 de validação e 580 de teste, com subconjuntos de 110 e 117. Cerca de 17% são **impossíveis**, e o agente deve emitir `impossible` (medido por F1). O limite é de 30 passos [V] — [arXiv 2412.21033](https://arxiv.org/abs/2412.21033).
- O planejador de referência é uma DFS memoizada sobre receitas, com timeout de 30 s. Os autores observam que PDDL clássico "poderia teoricamente" ser aplicado, mas o espaço de busca é grande [V] — [arXiv 2412.21033 §3.4, App. D](https://arxiv.org/abs/2412.21033).
- Melhor sucesso com texto: Llama-70B com `search` (RAG da Wiki) chega a 0,67. Com imagem pura, os VLMs ficam perto de 0 [V] — [arXiv 2412.21033 §5](https://arxiv.org/abs/2412.21033).
- O código está em [github.com/gautierdag/plancraft](https://github.com/gautierdag/plancraft) [V]; a licença não foi verificada [NV].

**(g) Craftium, Malagón, Ceberio & Lozano, ICML 2025**
- É uma plataforma, não um benchmark fixo: voxels 3D sobre o motor Luanti, ex-Minetest, de código aberto. As tarefas são definidas por mods em Lua, com interfaces Gymnasium e PettingZoo. A observação é RGB egocêntrica e configurável. Mundos procedurais chegam a 64K³ blocos, e há gerador procedural de masmorras para RL contínuo [V] — [arXiv 2407.03969](https://arxiv.org/abs/2407.03969).
- O desempenho é de cerca de 2.747 passos/s em um ambiente e mais de 12K passos/s com 16 ambientes paralelos, contra cerca de 72 do MineDojo [V] — [arXiv 2407.03969, Tab. 4](https://arxiv.org/abs/2407.03969).
- O código está em [github.com/mikelma/craftium](https://github.com/mikelma/craftium) [V]; a licença não foi verificada [NV].

**(h) XLand-MiniGrid, Nikulin et al., NeurIPS 2024 D&B (meta-RL, crafting por regras de produção)**
- As **regras de produção** têm a forma `TileNear(a,b) → c`, isto é, colocar dois objetos adjacentes os transforma num terceiro. Elas formam uma árvore de tarefa com profundidade de 0 a 3 nos benchmarks trivial, small, medium e high, com até 18 regras e **regras distratoras que podem tornar a tarefa insolúvel**. **Regras e objetivos ficam ocultos ao agente** [V] — [arXiv 2312.12044](https://arxiv.org/abs/2312.12044).
- A visão é parcial e egocêntrica, codificada como (tile, cor), com opção de não ver através de paredes. O agente **carrega um item por vez** [V] — [arXiv 2312.12044 §2.2](https://arxiv.org/abs/2312.12044).
- As grades são configuráveis (ex.: R9-25×25, até 255), com layouts de 1 a 9 salas. Os benchmarks pré-amostrados têm 1M ou 3M rulesets [V] — [arXiv 2312.12044](https://arxiv.org/abs/2312.12044).
- RL² (PPO recorrente) mostra uma lacuna grande de generalização, com o 20º percentil perto de 0 no high-1m mesmo com 10¹² transições. A licença é **Apache-2.0** [V] — [arXiv 2312.12044](https://arxiv.org/abs/2312.12044).

**(i) Polycraft World AI Lab (PAL), Goss et al. 2023, e NovelGym, Goel et al., AAMAS 2024**
- Tarefa POGO: um campo de grama de **30×30** cercado de bedrock, com 5 árvores e 1 mesa de crafting. A cadeia é madeira → tábuas → gravetos → tree tap → borracha → **pogo stick**. A API tem `SENSE_ALL`, que devolve **o mapa simbólico inteiro**, além de `SENSE_RECIPES` e `TP_TO` (teletransporte) [V] — [arXiv 2301.11891](https://arxiv.org/abs/2301.11891).
- O agente planejador do POGO usa PDDL 2.1 escrito à mão e o planejador FF, e "requer conhecimento do espaço de ações e dos itens disponíveis no mapa". Há 547 cenários, 1.641 torneios e 164.100 instâncias. O programa DARPA SAIL-ON avalia novidades [V] — [arXiv 2301.11891](https://arxiv.org/abs/2301.11891).
- NovelGym é uma grade 2D (PettingZoo/Gym) com a tarefa pogostick. O PDDL é gerado automaticamente e o planejador é MetricFF. As observações podem ser LIDAR (8×|E|) ou vista local n×n. As novidades incluem axe, chest, fence, fire, trader, entre outras. O agente híbrido RapidLearn usa PPO+ICM para recuperar quando o plano falha [V] — [arXiv 2401.03546](https://arxiv.org/abs/2401.03546).
- Em RAMP/NSAM (Benyamin, Mordoch, Shperberg & Stern, arXiv 2025, submetido à AIJ), os mapas PAL têm N×N ∈ {6, 10, 15}. O estado inicial **inclui o mapa completo**, o movimento é por `TP_TO` e o planejamento numérico é **totalmente observável**. NSAM aprende o modelo numérico e Metric-FF planeja, com sucesso ≥ 0,91 no Pogo 15×15 contra 0,13–0,71 do BC. O código está em [github.com/SPL-BGU/PolyPlan](https://github.com/SPL-BGU/PolyPlan) [V] — [arXiv 2502.13006](https://arxiv.org/abs/2502.13006).

**(j) EviCraft, Yi et al., arXiv nov/2026: observabilidade "honesta" em Minecraft**
- O artigo mostra que as ferramentas semânticas usuais (`mineBlock` etc. via Mineflayer) leem o estado carregado do simulador **sem teste de visibilidade**. Propõe o regime G, *perception-grounded*, que admite só fatos vistos ou retornados por ações, e compara com o regime L, *loaded-state* [V] — [arXiv 2611.32765](https://arxiv.org/abs/2611.32765).
- Na tarefa Survival (22 marcos), sob G os modelos "Flash" chegam ao diamante em 32–40% das execuções, contra 76–94% sob L. Remover só o teste de linha de visada fecha 93–96% da lacuna [V] — [arXiv 2611.32765](https://arxiv.org/abs/2611.32765).
- **Priors do gerador permitidos:** "general game knowledge, such as recipes and ore depths, is allowed", enquanto fatos específicos do mundo são proibidos. A biblioteca de habilidades "afirma em que profundidades os minérios são gerados". Os autores enquadram o gargalo como **prospecção ativa 3D** [V] — [arXiv 2611.32765, §6 e App. B](https://arxiv.org/abs/2611.32765).

**(k) Busca de objetos com planejador determinístico: LIOS, Arnob et al., arXiv 2026, e LOMDP, Merlin et al., ICRA 2024**
- O robô conhece o layout, os contêineres e o conjunto de objetos, mas não sabe em qual contêiner cada objeto está. Uma ação `find(obj, start, target)` é tratada como determinística em PDDL, com custo esperado dado por uma equação de Bellman sobre P_FOUND aprendido. O replanejamento ocorre a cada revelação. O planejador é Fast Downward (FF-astar) [V] — [arXiv 2602.11468](https://arxiv.org/abs/2602.11468).
- O LOMDP separa ações no espaço conhecido de ações de busca que "expandem o envelope de observabilidade" e usa busca gulosa no início (*front-loaded*) [V2 via LIOS] — [arXiv 2602.11468](https://arxiv.org/abs/2602.11468).

### Inferences
- Pela ficha comparativa, Forja fica numa célula vazia: grade 2D de tamanho médio (18–100), visão local de raio r, **pontos de coleta fixos e conhecidos com conteúdo oculto e estático**, receitas **AND/OR com alternativas**, capacidade limitada e **sequências de objetivos no mesmo mundo**. Os parentes mais próximos em cada eixo são:
  - observabilidade local em grade 2D: Crafter/Craftax (9×7 / 9×11);
  - conteúdo oculto que se revela ao interagir: baús e poções do Craftax;
  - contêineres conhecidos com conteúdo desconhecido e planejador PDDL: LIOS/LOMDP;
  - capacidade de carga 1: XLand-MiniGrid;
  - receitas com alternativas e oráculo de planejamento: Plancraft;
  - PDDL de crafting em grade: PAL/POGO, NovelGym, RAMP.
- A "sequência de objetivos no mesmo mundo" do Forja lembra o protocolo de conquistas do Crafter (várias metas por episódio). No Crafter, porém, a ordem é livre e a recompensa vem da primeira ocorrência. Do lado do planejamento, a analogia é com o *goal reasoning* de Roberts et al.

### Gaps
- Não li o texto completo de Wichlacz et al. 2019 (PDF inacessível): faltam tamanhos de instância e planejadores (SHOP2, PANDA?) [NV].
- Ficaram sem verificação: o limite de inventário do Crafter, as licenças de Crafter, Craftax, MiniHack, MineDojo, Plancraft e Craftium, o tamanho de cada andar do Craftax e o número exato do PPO-RNN no Craftax-1B.
- Não confirmei a existência de alternativas de receita no Crafter ou no Craftax. Pelos textos lidos, a árvore do Crafter é única: fornalha exige pedra, sem rota por argila.

## 2. Quais são PDDL totalmente observáveis (planejamento) e quais são RL parcialmente observáveis (aprendizagem)? Existe benchmark com modelo de ação conhecido, mapa desconhecido e priors lógicos sobre o gerador?

### Takeaway
A literatura se divide em dois polos. No de planejamento, o PDDL é totalmente observável dentro de uma janela ou do mapa inteiro, e a observabilidade parcial é tratada por replanejamento em zonas. No de RL, a observação é parcial e o modelo, as regras e às vezes os objetivos são desconhecidos ou ocultos. Não encontrei **nenhum benchmark de crafting em grade** que publique simultaneamente (i) modelo de ação conhecido pelo agente, (ii) mapa desconhecido e (iii) regras lógicas declaradas sobre o gerador como conhecimento a priori. Há aproximações parciais: Roberts et al. 2017 (i e ii), EviCraft (ii, com prior de gerador permitido mas informal) e LIOS/LOMDP (i, ii e prior aprendido, mas sem crafting e fora de grade).

### Cited Findings
- **Polo PDDL, totalmente observável:**
  - MinePlanner tem 15 tipos × 3 dificuldades = 45 tarefas. A tarefa considera todos os blocos dentro da "observation range", de (13,9,13) a (71,31,71), **com o agente no centro** e todos os blocos no estado inicial. A versão numérica e a proposicional são geradas por MineDojo [V] — [arXiv 2312.12891](https://arxiv.org/abs/2312.12891).
  - No MinePlanner, Fast Downward/LAMA só traduz algumas tarefas Easy, e a tradução cresce exponencialmente com o mundo. ENHSP-20 aterra (grounding) quase tudo, mas estoura o timeout de 2 h. Powerlifted esgota 250 GB. Task scoping não remove objetos. **Nenhuma tarefa Hard é resolvida** [V] — [arXiv 2312.12891, Tab. 2–3](https://arxiv.org/abs/2312.12891).
  - Simplificações do MinePlanner: mundo plano, sem NPCs, sem ferramentas para quebrar blocos, tarefas de construção e coleta (log cabin com 116 predicados-meta) [V] — [arXiv 2312.12891](https://arxiv.org/abs/2312.12891).
- **Wichlacz, Torralba & Hoffmann (HPlan@ICAPS 2019, pp. 49–56):** modelam a construção de uma casa em PDDL clássico (com ações auxiliares para objetos de alto nível) e em HTN, tratando Minecraft como um "Blocksworld 3D" [V2] — [atas HPlan 2019](https://icaps19.icaps-conference.org/workshops/Hierarchical-Planning/HPLAN2019Proceedings.pdf); [bib SFB1102](https://sfb1102.uni-saarland.de/bib/672.bib). Segundo o MinePlanner, "abstraem a navegação" [V2] — [arXiv 2312.12891](https://arxiv.org/abs/2312.12891). Trabalho posterior de Köhn et al. 2020 diz que esses modelos são difíceis para planejadores HTN por causa do número de objetos [V2] — [arXiv 2010.03982](https://arxiv.org/abs/2010.03982).
- **Roberts et al. (IntEx@ICAPS 2017, pp. 43–49): o único trabalho PDDL encontrado com observabilidade parcial explícita.**
  - O agente "só observa o mundo diretamente ao redor". Há **zonas de observação e de plano** (front, back, left, right). O corredor tem 20×150 (10 seções de 20×15, cada uma com madeira, diamante ou zumbi aleatório).
  - Foram construídos modelos em PDDL 1.2, PDDL 2.1 numérico e PDDL+, este com **eventos para "objetivos oportunistas"**. O planejador é POPF com eventos, em 180 execuções.
  - A zona dinâmica (*goal reasoning*) reduz o tempo de planejamento em 15–20× sem perda significativa de coleta [V] — [atas IntEx 2017](https://icaps17.icaps-conference.org/workshops/IntEx/intex_proceedings.pdf).
  - Os autores afirmam que planejadores automáticos "remain largely confined to closed worlds with full observability" [V] — [mesma fonte](https://icaps17.icaps-conference.org/workshops/IntEx/intex_proceedings.pdf).
- **PAL/POGO, NovelGym e RAMP** usam PDDL com o mapa conhecido: `SENSE_ALL` devolve o mapa inteiro, e RAMP inclui o "map data" no estado inicial. A parcialidade em NovelGym existe só na observação subsimbólica (LIDAR ou vista local) do agente de RL [V] — [arXiv 2301.11891](https://arxiv.org/abs/2301.11891); [arXiv 2401.03546](https://arxiv.org/abs/2401.03546); [arXiv 2502.13006](https://arxiv.org/abs/2502.13006).
- **Polo RL, parcialmente observável e com modelo desconhecido:**
  - O Crafter declara-se "partially observed" e exige memória de onde há água ou recursos [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780).
  - Craftax, MiniHack (crop) e XLand-MiniGrid (regras ocultas) seguem a mesma linha [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801); [arXiv 2109.13202](https://arxiv.org/abs/2109.13202); [arXiv 2312.12044](https://arxiv.org/abs/2312.12044).
  - O XLand-MiniGrid tem um apêndice (G) de experimentos preliminares com as regras **visíveis** ao agente [V] — [arXiv 2312.12044](https://arxiv.org/abs/2312.12044).
- **Aproximações do cenário "modelo conhecido + mapa desconhecido + prior":**
  - EviCraft permite conhecimento geral do gerador (profundidade de minérios) e proíbe fatos do mundo específico [V] — [arXiv 2611.32765](https://arxiv.org/abs/2611.32765).
  - LIOS usa uma probabilidade aprendida de localização por contêiner como prior, sem regras lógicas, e planeja com PDDL determinístico mais custo esperado [V] — [arXiv 2602.11468](https://arxiv.org/abs/2602.11468).
- **Competição:** o IPC 2026 aparece no arXiv [V: título] — [arXiv 2612.01395](https://www.alphaxiv.org/abs/2612.01395). Não verifiquei se inclui domínio Minecraft ou crafting [NV]. Também não encontrei domínio Minecraft em IPCs anteriores [NV, ausência nas buscas]. RAMP diz ter evitado domínios do IPC justamente porque estes "raramente são usados para avaliar algoritmos model-free" [V] — [arXiv 2502.13006](https://arxiv.org/abs/2502.13006).

### Inferences
- A contribuição de posicionamento do Forja pode ser formulada assim: é o primeiro testbed de crafting em grade que torna explícitas, e como variável experimental, (1) a dinâmica conhecida, (2) o mapa e o conteúdo dos pontos de coleta ocultos e (3) **regras declarativas sobre o gerador** usadas como conhecimento a priori pelo planejador. A formulação deve ser cautelosa ("não encontramos") e citar Roberts 2017, EviCraft e LIOS/LOMDP como os mais próximos.
- O resultado do MinePlanner (grounding inviável com milhares de objetos) justifica empiricamente a separação em **dois níveis** do Forja, com posição numérica de um lado e fatos simbólicos do outro. Em vez de aterrar cada célula como objeto PDDL, o nível simbólico fica pequeno e a geometria fica no nível numérico ou de navegação. Isso ecoa as "plan zones" de Roberts et al.
- O argumento do EviCraft sobre vazamento de estado é uma salvaguarda metodológica que o Forja deve adotar e declarar: o planejador nunca lê o conteúdo de um ponto de coleta não visitado, e isso deve ser imposto pelo simulador e testado com mundos contrafactuais.

### Gaps
- Não verifiquei se existem domínios PDDL "Minecraft" em IPC, em PDDLGym ou nas coleções de planning.domains. Uma busca nesses repositórios fica pendente.
- Não encontrei benchmark de planejamento contingente ou conformante (POND, CPOR, K-planners) com crafting. A busca direcionada (ex.: "contingent planning crafting Minecraft") não foi feita.
- Não verifiquei o LOMDP (Merlin et al., ICRA 2024) na fonte primária.

## 3. Escolhas de design que tornariam o Forja comparável e o que um revisor pediria

### Takeaway
Para ser lido pelas duas comunidades, o Forja deve: (a) expor parâmetros com as convenções do Crafter/Craftax (vista 9×7 ou 9×11, conquistas, score por média geométrica); (b) oferecer uma exportação PDDL ou numérica do nível simbólico, à moda de MinePlanner e PAL, para rodar planejadores prontos; (c) incluir linhas de base dos dois lados e ablações de observabilidade e de prior. Um revisor pediria sobretudo: comparação com pelo menos um benchmark existente, linhas de base de RL e de planejamento, controle de vazamento de informação, e evidência de que receitas alternativas e prior do gerador importam.

### Cited Findings
- **Convenções de vista:** Crafter usa 9×7, isto é, 4 células na horizontal e 3 na vertical [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780). Craftax-Classic usa 7×9 e Craftax 9×11 [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801). Craft world usa 5×5, raio 2 [V] — [psketch](https://github.com/jacobandreas/psketch). MiniHack tem crop configurável, com 9×9 nas linhas de base [V] — [arXiv 2109.13202](https://arxiv.org/abs/2109.13202). Roberts et al. usam zonas de plano (5,1,3,3) e (8,3,8,8) [V] — [IntEx 2017](https://icaps17.icaps-conference.org/workshops/IntEx/intex_proceedings.pdf).
- **Métrica tipo conquistas:** o score do Crafter é a média geométrica das taxas de sucesso de 22 conquistas, o que favorece amplitude e conquistas raras [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780). O Craftax pondera categorias (1/3/5/8) e relata a recompensa como % do máximo [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801).
- **Métricas de planejamento:** Plancraft mede sucesso, comprimento médio do plano, "AE" (distância ao planejador especialista) e tokens, além de F1 em instâncias impossíveis [V] — [arXiv 2412.21033](https://arxiv.org/abs/2412.21033). MinePlanner mede tempo de tradução ou grounding e de busca [V] — [arXiv 2312.12891](https://arxiv.org/abs/2312.12891). EviCraft mede nAUC, taxa de alcance por marco e efeito pareado por mundo com bootstrap [V] — [arXiv 2611.32765](https://arxiv.org/abs/2611.32765).
- **Regimes de conhecimento como variável experimental:** EviCraft compara G contra L com agentes e mundos fixos, mais um teste de vazamento por pares de mundos contrafactuais [V] — [arXiv 2611.32765](https://arxiv.org/abs/2611.32765). XLand-MiniGrid compara regras ocultas contra visíveis (App. G) [V] — [arXiv 2312.12044](https://arxiv.org/abs/2312.12044).
- **Instâncias insolúveis:** Plancraft inclui 17% de tarefas impossíveis [V] — [arXiv 2412.21033](https://arxiv.org/abs/2412.21033). XLand-MiniGrid tem regras distratoras que criam becos sem saída [V] — [arXiv 2312.12044](https://arxiv.org/abs/2312.12044).
- **Generalização de tamanho:** RAMP mostra transferência zero-shot de 6×6 para 15×15 com modelo aprendido, algo que BC não consegue [V] — [arXiv 2502.13006](https://arxiv.org/abs/2502.13006). O MinePlanner mostra a explosão de grounding com o tamanho [V] — [arXiv 2312.12891](https://arxiv.org/abs/2312.12891).
- **Velocidade como requisito da comunidade de RL:** Craftax é cerca de 250× mais rápido que o Crafter, e Craftium motiva-se pela lentidão do MineDojo [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801); [arXiv 2407.03969](https://arxiv.org/abs/2407.03969).

### Inferences
**Escolhas de design recomendadas para o Forja:**
1. **Parâmetro r com predefinições comparáveis.** Oferecer r_x=4, r_y=3 ("Crafter-like", 9×7) e r=4/5 (9×9 / 11×11), além de r=2 (Craft world) e r=∞ (mapa totalmente observável). Isso permite dizer que o Forja-r∞ é um problema PDDL clássico, ou seja, o polo planejamento, e que o Forja-r4,3 tem a observabilidade do Crafter.
2. **Modo "conquistas".** Além das sequências de objetivos, permitir episódios com o conjunto de metas do Crafter e relatar o score por média geométrica, para comparação qualitativa com tabelas de RL.
3. **Exportação PDDL 2.1 (numérica) e PDDL proposicional do nível simbólico, com e sem o mapa.** Assim se rodam FD/LAMA, ENHSP e Metric-FF como nos trabalhos de MinePlanner, PAL e RAMP, e também se roda o PDDL do mundo totalmente revelado como **oráculo de limite inferior de custo**, no papel do "expert planner" do Plancraft.
4. **Interface Gymnasium simbólica** (one-hot por célula, como no Craftax-Symbolic), para que PPO-RNN e um agente com mundo-modelo (Dreamer) sejam linhas de base de RL. Implementar em JAX se o objetivo for também atrair a comunidade de RL, embora isso seja opcional para a tese.
5. **Ablações essenciais:**
   - planejador sem priors do gerador contra planejador com priors;
   - receitas alternativas ligadas contra desligadas (árvore AND pura, como Crafter e Craft world);
   - capacidade ilimitada contra limitada (ilimitada no Craft world, 99 no Craftax, 1 no XLand);
   - conteúdo oculto contra revelado;
   - r variando;
   - instâncias com objetivo inalcançável no mundo gerado (como o Impossible Set do Plancraft), para testar se o raciocínio lógico sobre o gerador detecta inviabilidade.
6. **Controle de vazamento**, ao modo do EviCraft: um teste automático com mundos pareados que diferem só em conteúdo não observado, garantindo que o agente age igual nos dois.

**O que um revisor provavelmente pediria:**
- "Por que um ambiente novo e não Crafter, Craftax, MiniHack ou PAL?" A resposta é a tabela do §1 mostrando que nenhum combina modelo conhecido, mapa oculto, AND/OR e priors do gerador.
- Pelo menos uma linha de base de RL (PPO-RNN, com orçamento declarado) e uma de planejamento padrão (replanejamento otimista do tipo free-space assumption, ou determinização), além do oráculo com mapa completo.
- Escalonamento em tamanho de grade (18→100), número de regiões e profundidade da árvore, com tempo de planejamento separado do custo de execução.
- Validade externa: se Forja é "original", mostrar que um subconjunto reproduz a estrutura do Crafter (mesma árvore e vista) para calibrar.
- Formalização das regras do gerador, para deixar claro o que conta como prior permitido e o que seria vazamento, à moda da cláusula "general game knowledge… allowed" do EviCraft.
- Código, sementes e instâncias públicos, com licença permissiva, como nos benchmarks citados.

### Gaps
- Não encontrei um protocolo padronizado de "conhecimento permitido" fora do EviCraft. Não sei se existe consenso na comunidade de planejamento sobre declarar priors de gerador.
- Não há números publicados de planejadores PDDL ou contingentes em Crafter ou Craftax que pudessem servir de referência cruzada direta. Um trabalho de 2026 sobre "goal compilers" em Craftax ([arXiv 2611.19537](https://www.alphaxiv.org/abs/2611.19537)) apareceu na busca mas não foi lido.

## 4. Lacunas relevantes para a tese

### Takeaway
As lacunas que o Forja pode ocupar são:
1. Árvores de receita AND/OR com **alternativas** são ignoradas como dimensão de avaliação nos benchmarks de RL e de planejamento em grade.
2. Falta um benchmark com modelo conhecido e **mapa ou conteúdo oculto mas estático**, com **priors lógicos do gerador**.
3. O planejamento em dois níveis (numérico observável + simbólico oculto, ligados por eventos) ainda não foi avaliado em crafting.
4. Faltam **sequências de objetivos no mesmo mundo**, em que o conhecimento acumulado sobre o mapa é reaproveitado.

### Cited Findings
- As árvores tecnológicas de Crafter e Craft world são únicas, AND sem OR [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780); [psketch recipes.yaml](https://github.com/jacobandreas/psketch). O XLand-MiniGrid é AND binário com distratores [V] — [arXiv 2312.12044](https://arxiv.org/abs/2312.12044). Só o Plancraft, que herda o Minecraft real, tem várias receitas por item, e não tem navegação nem mapa [V] — [arXiv 2412.21033](https://arxiv.org/abs/2412.21033).
- Os planejadores do estado da arte falham em mundos Minecraft com milhares de objetos quando tudo vira objeto PDDL [V] — [arXiv 2312.12891](https://arxiv.org/abs/2312.12891).
- Roberts et al. apontam que poucos planejadores suportam PDDL+/métricas e pedem "zone shape" e visibilidade como trabalho futuro [V] — [IntEx 2017](https://icaps17.icaps-conference.org/workshops/IntEx/intex_proceedings.pdf).
- Sob observação honesta, o gargalo dos agentes LLM é a **busca de recursos ocultos**, não a receita [V] — [arXiv 2611.32765](https://arxiv.org/abs/2611.32765).
- O LIOS limita-se a busca de um objeto por vez, sem busca oportunista durante a navegação, e supõe conhecer o mapa e os contêineres [V] — [arXiv 2602.11468 §VIII](https://arxiv.org/abs/2602.11468).
- No Craftax-1B, os métodos de exploração intrínseca (RND, ICM, E3B) não ajudam e nenhum agente avança nas conquistas difíceis, o que sugere espaço para conhecimento estruturado [V] — [arXiv 2402.16801](https://arxiv.org/abs/2402.16801).
- No Crafter, o protocolo de conquistas recompensa apenas a primeira ocorrência por episódio, e a ordem é livre [V] — [arXiv 2109.06780](https://arxiv.org/abs/2109.06780). Não há, nos benchmarks lidos, metas sequenciais impostas em que a segunda meta dependa do que se descobriu na primeira [inferência por ausência nos textos lidos].

### Inferences
- **Hipóteses testáveis no Forja que os benchmarks existentes não permitem testar:**
  - **H1:** receitas alternativas mais prior do gerador reduzem o custo esperado em relação a uma árvore AND fixa, porque o planejador escolhe a rota cuja matéria-prima é mais provável nos pontos de coleta próximos (no exemplo do Forja, furnace de pedra ou de argila).
  - **H2:** em sequências de metas no mesmo mundo, o custo marginal da meta k cai com k, porque fatos estáticos revelados persistem. Isso não é mensurável em Crafter (metas livres) nem em LIOS (tarefa única).
  - **H3:** a decomposição em dois níveis evita a explosão de grounding observada no MinePlanner.
- A analogia LIOS ↔ Forja é forte: os "contêineres conhecidos de conteúdo desconhecido" correspondem aos "pontos de coleta conhecidos de conteúdo oculto e estático", e a "ação find com custo esperado" corresponde a uma macroação de coleta no nível simbólico. Vale citá-lo como trabalho relacionado central, junto com o LOMDP, apesar de ser robótica.
- A dualidade Craftax (conteúdo de baú e poções ocultos e aleatórios por episódio) ↔ Forja (oculto, mas estático e regido por regras do gerador) é um bom contraste para a seção de posicionamento.

### Gaps
- Não fiz busca sistemática específica sobre "AND/OR recipe" e "alternative recipes" em RL. Sugestão de strings: "alternative recipes" crafting reinforcement learning; "AND-OR" tech tree benchmark.
- Não examinei TextCraft (Prasad et al. 2023/ADaPT) nem SPRING ou outros agentes LLM em Crafter. Ficam como menção breve [NV].
- Não verifiquei se trabalhos de *open-world planning* (Talamadupala et al. 2010, Open World Quantified Goals) têm instância Minecraft. São citados por Roberts et al. só como trabalho relacionado [V2].
