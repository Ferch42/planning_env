# Roteiro de leitura do código (forja/base)

O código que importa são 7 arquivos, cerca de 1.700 linhas. Leia nesta ordem: cada arquivo só usa os anteriores.

| Ordem | Arquivo | O que é | Linhas |
|---|---|---|---|
| 1 | `domain.py` | O mundo: grade, pontos, receitas, proposições, operadores, gerador de mundos | 304 |
| 2 | `env.py` | O simulador: observação, passo, entrega da meta | 61 |
| 3 | `knowledge.py` | Π = (Π⁺, Π⁻) e as regras de atualização R | 116 |
| 4 | `planner.py` | A busca sobre (x, Π): hierárquica e plana | 225 |
| 5 | `agent.py` | O laço do agente: planeja, executa, explora | 216 |
| 6 | `contingent.py` | O baseline contingente (busca AND/OR) | 400 |
| 7 | `run_exps.py` | Os experimentos A, B e C | 206 |

Pode ignorar: `run_contingent.py`, `run_e2.py`, `run_e3_*.py`, `summarize_*.py`, `run_demo.py` (experimentos antigos), os `plot_exp*.py` (só gráficos) e tudo fora de `forja/base` (versões anteriores do projeto).

Em cada arquivo, o que ler e o que procurar:

1. **`domain.py`**: `Params` (l.114) traz os parâmetros; `points` (l.134), `workshop` e `start` dizem onde as coisas ficam; `move` (l.169) é T_X; `RECIPES` (l.47) são as receitas; `build_operators` (l.221) transforma coletar, fabricar e descartar em operadores sobre proposições; `generate` (l.289) sorteia o mundo.
2. **`env.py`**: `observe` (l.30) é o que o agente vê; `step` (l.41) aplica a ação; `deliver` (l.54) retira o item quando a meta é cumprida.
3. **`knowledge.py`**: `build_rules` (l.36) cria as regras; `Updater.delta` (l.87) aplica as regras até o ponto fixo.
4. **`planner.py`**: só a função `search` (l.130). O ramo `if mode == "hier"` (l.202) salta direto para os lugares onde há evento; o ramo `else` anda célula a célula. Ignore `assume` (era o K-replanner, que não usamos mais).
5. **`agent.py`**: só `run` (l.74) e `_explore` (l.154). Ignore `_directed` (exploração dirigida, descartada).
6. **`contingent.py`**: o docstring do topo, depois `observe` (l.127), `h` (l.156), `actions` (l.187), `succ` (l.215) e `plan` (l.230). Ignore `plan_any`.
7. **`run_exps.py`**: `job_A`, `job_B`, `job_C` e as constantes do topo.

---

# Premissas embutidas no código

Toda escolha que o código faz e que não está no modelo teórico. Origem:

- **Q**: vem da qualificação (o docstring cita);
- **C**: decidida nesta conversa;
- **I**: escolha minha de implementação, nunca discutida.

A coluna "Decisão" é para você marcar: manter, mudar ou remover.

## Mundo (`domain.py`, `env.py`)

| # | Premissa | Onde | Origem | Decisão |
|---|---|---|---|---|
| M1 | Grade 13×13 dividida em regiões 6×6, com um corredor central | domain.py:114, 123 | I | |
| M2 | 4 pontos de coleta por região, em posições fixas; com N < 16, pegam-se os primeiros N, alternando regiões | domain.py:34, 134 | I | |
| M3 | O agente começa em (0,0); a oficina fica no centro | domain.py:148-154 | I | |
| M4 | Visão: vê o conteúdo de todo ponto a distância de Chebyshev ≤ 2, e sempre vê a própria carga | env.py:30 | I | |
| M5 | Sem obstáculos: só a borda bloqueia o movimento | domain.py:169 | I | |
| M6 | Conteúdo de cada ponto: um de 6 recursos ou vazio, sorteado uniformemente (1/7 cada) | domain.py:289 | I | |
| M7 | Pontos são fontes inesgotáveis e o conteúdo nunca muda | domain.py (docstring) | Q | |
| M8 | Garantia do gerador: sorteia de novo até cada recurso exigido aparecer ao menos uma vez | domain.py:289 | C | |
| M9 | Coletar só no próprio ponto, um recurso por vez | domain.py:232 | I | |
| M10 | Capacidade de carga 4, somando todos os itens | domain.py:118 | I | |
| M11 | 18 receitas rasas (até 2 níveis), várias alternativas por item | domain.py:47 | I | |
| M12 | Fabricar e descartar só na oficina | domain.py:241, 259 | I | |
| M13 | Meta = carregar ao menos 1 unidade do item; ao cumprir, o item é retirado da carga | planner.py:38, env.py:54 | I | |
| M14 | Quantidades e carga viram proposições qty(i,k) e load(L), com um operador para cada combinação de (k, L) | domain.py:221 | I | |

## Conhecimento (`knowledge.py`)

| # | Premissa | Onde | Origem | Decisão |
|---|---|---|---|---|
| K1 | Regras R: cópia do observado, carga funcional, "exatamente um conteúdo por ponto", exclusão | knowledge.py:36 | Q (Def. 14) | |
| K2 | As regras **não** codificam a garantia do gerador | knowledge.py:36 | I | |
| K3 | As regras são aplicadas até o ponto fixo | knowledge.py:87 | I | |

## Busca (`planner.py`)

| # | Premissa | Onde | Origem | Decisão |
|---|---|---|---|---|
| S1 | Custo uniforme (Dijkstra) pelo número de passos, sem heurística, nas duas buscas | planner.py:130 | I (a qualificação usava BFS por eventos) | |
| S2 | Hierárquica: a rota até cada evento vem de uma BFS no mapa conhecido, guardada em cache e não contada nos nós | planner.py:202 | I | |
| S3 | O nó de busca é (x, Π) inteiro, inclusive o conteúdo conhecido dos pontos | planner.py:77 | Q | |

## Agente (`agent.py`)

| # | Premissa | Onde | Origem | Decisão |
|---|---|---|---|---|
| A1 | Laço: se não há plano e algo mudou, planeja; se há plano, executa; se não há, explora | agent.py:74 | Q (Alg. 5) | |
| A2 | Replaneja só quando Π ou o mapa mudam | agent.py:92 | I | |
| A3 | Exploração por contagem: o par (x, a) menos executado, com desempate aleatório | agent.py:154 | C | |
| A4 | Mapa conhecido desde o início em todos os experimentos | run_exps.py:74 | C | |
| A5 | No máximo 50.000 passos por execução | run_exps.py:74 | I | |
| A6 | "Sem memória" zera Π e as contagens a cada meta | agent.py:63 | C | |

## Contingente (`contingent.py`)

| # | Premissa | Onde | Origem | Decisão |
|---|---|---|---|---|
| P1 | A ação "ir(q)" salta direto para um ponto, com custo = distância de Manhattan | contingent.py:202 | I | |
| P2 | Ao chegar, ramifica (AND) sobre todos os conteúdos possíveis dos pontos visíveis | contingent.py:127 | I | |
| P3 | Usa a garantia do gerador para descartar mundos (emparelhamento recurso → ponto) | contingent.py:107 | C | |
| P4 | Heurística admissível própria e poda: ignora pontos sabidamente vazios e pontos que não podem ter recurso útil para a meta | contingent.py:156, 187 | I | |
| P5 | Só coleta quando o conteúdo do ponto já é conhecido | contingent.py:208 | I | |
| P6 | Busca de pior caso ótimo por aprofundamento iterativo; conta as reexpansões | contingent.py:230 | I | |
| P7 | Sem descarte de itens | contingent.py:187 | I | |

## Experimentos (`run_exps.py`)

| # | Premissa | Onde | Origem | Decisão |
|---|---|---|---|---|
| E1 | 10 sementes; os 5 itens-meta | run_exps.py:170 | C | |
| E2 | A: grades 13, 19, 25, 31 com N = 6; N = 6, 8, 12, 16 na grade 13 | run_exps.py:38 | C | |
| E3 | B: N = 2 a 7 com contingente; N = 8 só os agentes (o contingente não foi tentado) | run_exps.py:40, 110 | C | |
| E4 | B garante só os recursos da meta; A e C garantem os 6 | run_exps.py:119 | C | |
| E5 | C: N = 6, 20 metas sorteadas com a semente 1000+s | run_exps.py:134 | C | |
| E6 | Métrica: nós expandidos (A, B) e nós gerados (C); mediana para nós, média para passos | plot_exp*.py | I | |
| E7 | Limite de 4 GB de memória por processo (B) | run_exps.py:37 | I | |
