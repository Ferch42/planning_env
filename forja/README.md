# Forja — domínio de fabricação com mapa escondido

Domínio novo para o setup experimental: uma grade grande (padrão 100×100)
com terrenos, rios e recursos, e uma árvore de fabricação com caminhos
alternativos. O agente conhece as ações e as regras do gerador de mundos,
mas não o mapa sorteado. Todo o código está nesta pasta.

Estado: **v1**. Já existem o gerador, as receitas, o conhecimento Π com regras Υ,
o ambiente e o desenho do mapa. Ainda **não** existem agentes, baselines nem
experimentos.

A v1 troca a visão local por **quadrantes**: o mapa é dividido em quadrantes,
o agente percebe por inteiro o quadrante onde está, e cada quadrante tem uma
quantidade escondida de objetos de cada tipo. Os objetos se esgotam e o agente
segura um número limitado deles. A ideia é aumentar a complexidade do nível
simbólico sem explodir o número de fatos.

## O domínio

### Nível numérico (x)
- Grade `size × size` (padrão 100×100 = 10⁴ células).
- Terrenos: campo, floresta, rocha, areia, água; ponte (colocada pelo agente).
- Movimento N/S/L/O; água bloqueia até receber uma ponte.

### Nível simbólico
- Quadrantes `region × region` (padrão 20×20 → 5×5 = 25 quadrantes).
- **Objetos:** madeira, fibra, pedra, argila, carvão, ferro. Cada um ocupa uma
  célula; o agente precisa ir até ela para pegar. Pegar esgota o objeto.
- **Carga:** o agente segura no máximo `capacity` unidades (padrão 6), contando
  objetos e itens fabricados. Pode largar objetos em qualquer célula vazia, que
  passam a ser objetos daquele quadrante (depósitos).
- **Fabricar** usa o que está nas mãos; algumas receitas exigem estar ao lado de
  uma estação (bancada, forno) já colocada no mapa.
- **Fatos escondidos por quadrante:** terreno dominante (oneof), água, e a
  quantidade inicial de cada tipo de objeto, `qtd(tipo, q)`.

### Percepção (Φ)
- No quadrante atual: tudo (terreno, água, objetos e posições).
- Nos 4 quadrantes vizinhos: só terreno dominante e água (dá para ver de longe).
- Nos demais: nada.

### Regras Υ (o que o agente sabe sobre o gerador)
| | Regra |
|---|---|
| U1 | cada quadrante tem exatamente um terreno dominante |
| U2 | terreno e água limitam a quantidade de cada tipo (tabela abaixo) |
| U3 | o mapa tem pelo menos 3 ferros no total |

| terreno | madeira | fibra | pedra | carvão | ferro |
|---|---|---|---|---|---|
| campo | 0–2 | 3–6 | 0–2 | 0 | 0 |
| floresta | 4–8 | 0–3 | 0–1 | 0 | 0 |
| rocha | 0–1 | 0 | 4–8 | 0–3 | 0–3 |

Argila: 1–4 se o quadrante tem água, 0 se não tem.

Π guarda três valores para terreno e água e um **intervalo** [mín, máx] para cada
quantidade. Ver um vizinho de longe já estreita os intervalos dele: um vizinho de
campo tem ferro = 0 com certeza. Medida do que o agente não sabe: o número de
mundos compatíveis com Π. Na semente 0, com regras: 10⁷⁰ no início e 10²² depois de
1500 passos aleatórios. Sem regras: 10¹²⁹ e 10⁵².

### Eventos (ponte entre os níveis)
`entrar(q)` (percepção do quadrante), `pegar(objeto)`, `largar(objeto)`,
`fabricar(receita)`, `colocar(item)`. Fora dos eventos só x muda.

### Árvore de fabricação (E/OU)
15 receitas, 11 itens. Quatro pontos de escolha (OU):

| Item | Caminho A | Caminho B | Quando B compensa |
|---|---|---|---|
| forno | pedra×6 | argila×4 + pedra | rocha longe, rio perto |
| lingote | ferro + carvão | ferro + madeira×3 | sem carvão conhecido |
| ponte | tábua×2 + corda | pedra×3 | sem campo (fibra) por perto |
| recipiente | tijolo×3 | lingote×2 | sem ferro acessível |

Ferro e carvão exigem picareta. Com carga limitada e objetos finitos, a ordem importa:
levar 6 pedras para o forno enche as mãos, e gastar ferro num caminho pode faltar para outro. Profundidade máxima: 5 (serra, lanterna,
recipiente). O melhor caminho depende do mapa, então o plano ramifica
de acordo com o que o agente observa.

## Diálogo com trabalhos correlatos

| Trabalho | O que tem | O que muda aqui |
|---|---|---|
| Craft world, policy sketches (Andreas, Klein & Levine, ICML 2017) | grade com receitas, tarefas como sequências de subtarefas | lá as subtarefas são dadas e aprendidas por RL; aqui o modelo de ações é dado e o mapa é desconhecido |
| Crafter (Hafner, ICLR 2022) | mundo aberto de sobrevivência e fabricação, 22 conquistas, observação local | lá tudo é aprendido por RL a partir de pixels; aqui planejamento com modelo conhecido e regras sobre o gerador |
| Craftax (Matthews et al., ICML 2024) | Crafter em JAX, rápido, baseline PPO | serve de referência de RL e de escala |
| Construction-planning models in Minecraft (Wichlacz, Torralba & Hoffmann, HPlan@ICAPS 2019) | construção em PDDL clássico e HTN | lá o mundo é totalmente conhecido |
| MinePlanner (arXiv 2312.12891) | planejamento de longo horizonte em mundos grandes de Minecraft | conferir; aparentemente mundo conhecido |

Posição: entre os dois lados. Os trabalhos de RL não usam o modelo de
ações; os de planejamento supõem o mapa conhecido. Aqui o modelo é
conhecido e o mapa é uma de muitas possibilidades geradas por regras
conhecidas.

## Setup experimental planejado

Perguntas:
- **Q1** dois níveis contra flat quando a grade cresce (20, 50, 100);
- **Q2** o agente identifica só os fatos relevantes para a meta?
- **Q3** quanto se perde contra um oráculo que conhece o mapa;
- **Q4** várias metas no mesmo mundo: o conhecimento se paga?
- **Q5** ablações: sem hierarquia, sem regras Υ, sem buffer H.

Baselines, do mais barato ao mais caro: oráculo; otimista (supõe o recurso
na região mais próxima compatível com Υ e replaneja); explorar tudo e depois
planejar; flat do agente; POMCP; RL (PPO, referência Craftax).

Protocolo: 50–100 sementes por configuração, as mesmas para todos os
métodos; média com IC de 95%; timeout fixo; sementes e configurações no
material suplementar.

## Uso

```
python -m forja.test_forja      # testes
python -m forja.demo --seeds 0 1 2 --out forja/img
```
