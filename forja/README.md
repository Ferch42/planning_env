# Forja — domínio de fabricação com mapa escondido

Domínio novo para o setup experimental: uma grade grande (padrão 100×100)
com terrenos, rios e recursos, e uma árvore de fabricação com caminhos
alternativos. O agente conhece as ações e as regras do gerador de mundos,
mas não o mapa sorteado. Todo o código está nesta pasta.

Estado: **v0**. Já existem o gerador, as receitas, o conhecimento Π com regras Υ,
o ambiente e o desenho do mapa. Ainda **não** existem agentes, baselines nem
experimentos.

## O domínio

### Nível numérico (x)
- Grade `size × size` (padrão 100×100 = 10⁴ células).
- Terrenos: campo, floresta, rocha, areia, água; ponte (colocada pelo agente).
- Ações: mover N/S/L/O (água bloqueia), coletar, fabricar, colocar.
- Visão local: raio `view` (padrão 4, janela 9×9).

### Nível simbólico
- A grade é dividida em regiões `region × region` (padrão 10×10 → 100 regiões).
- **Fatos escondidos por região** (7 por região, 700 no padrão):
  `campo(r)`, `floresta(r)`, `rocha(r)` (terreno dominante), `ferro(r)`,
  `carvao(r)`, `argila(r)`, `agua(r)`. São estáticos: definem qual mundo é.
- **Conhecido:** inventário, estações colocadas, pontes.

### Regras Υ (o que o agente sabe sobre o gerador)
| | Regra |
|---|---|
| U1 | cada região tem exatamente um terreno dominante |
| U2 | `ferro(r) ⇒ rocha(r)` |
| U3 | `carvao(r) ⇒ rocha(r)` |
| U4 | `argila(r) ⇒ agua(r) ∨ agua(r′)` para algum vizinho r′ |
| U5 | região toda vista sem ocorrência ⇒ fato de presença falso |

O gerador obedece U1–U4 por construção (testado em `test_forja.py`).
Com as regras ligadas o agente conhece cerca de 30% mais fatos após o
mesmo passeio aleatório (ex.: 128 contra 96 fatos, semente 0, 600 passos).

### Eventos (ponte entre os níveis)
`entrar(r)` revela o terreno dominante de r; `coletar(recurso)`;
`fabricar(receita)`; `colocar(item)`. Fora dos eventos só x muda.
As células vistas revelam recursos e água (Φ no nível das células).

### Árvore de fabricação (E/OU)
15 receitas, 11 itens. Quatro pontos de escolha (OU):

| Item | Caminho A | Caminho B | Quando B compensa |
|---|---|---|---|
| forno | pedra×6 | argila×4 + pedra | rocha longe, rio perto |
| lingote | ferro + carvão | ferro + madeira×3 | sem carvão conhecido |
| ponte | tábua×2 + corda | pedra×3 | sem campo (fibra) por perto |
| recipiente | tijolo×3 | lingote×2 | sem ferro acessível |

Ferro e carvão exigem picareta. Profundidade máxima: 5 (serra, lanterna,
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
