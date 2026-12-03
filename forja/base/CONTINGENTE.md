# Forja-base como planejamento contingente

Esta nota formaliza o Forja-base como um problema de planejamento contingente, no formato de Bonet & Geffner (IJCAI 2011) e Palacios & Geffner (JAIR 2009). O objetivo é comparar com a formulação da tese: onde as duas coincidem, onde diferem, onde o plano se ramifica e qual o tamanho de cada coisa.

- Código: `contingent.py`.
- Experimento: `run_contingent.py`.

## 1. O mundo, em números

- **Grade:** 13 × 13. A oficina fica no centro, em (6, 6); o agente começa em (0, 0).
- **Pontos de coleta:** 16, em posições fixas (4 por região de 6 × 6). Cada ponto é fonte inesgotável de **um** recurso (madeira, pedra, ferro ou carvão) ou está vazio. Só o conteúdo é oculto.
- **Mundos possíveis:**
  - 5¹⁶ ≈ 1,5 × 10¹¹ combinações de conteúdo;
  - com a garantia do gerador ("cada recurso aparece em pelo menos um ponto"), sobram 1,36 × 10¹¹, cerca de 89%.
- **Visão:** raio 2, em distância de Chebyshev. Nesta grade:
  - cada ponto de coleta vê só a si mesmo, porque os pontos ficam a 3 ou mais células uns dos outros;
  - a oficina vê 4 pontos ao mesmo tempo: 3, 6, 9 e 12;
  - o início vê o ponto 0.

## 2. Receitas e caminhos possíveis

| Item | Receita(s) | Recursos brutos necessários |
|---|---|---|
| tábua | 1 madeira | {madeira} |
| ferramenta de pedra | 1 tábua + 1 pedra | {madeira, pedra} |
| lingote | 1 ferro + 1 carvão **ou** 1 ferro + 2 madeiras | {ferro, carvão} ou {ferro, madeira} |
| ferramenta de ferro | 1 tábua + 1 lingote | {madeira, ferro, carvão} ou {madeira, ferro} (3 madeiras) |

**Caminhos possíveis num mundo conhecido.** Para cada receita, escolhe-se de qual ponto vem cada recurso. Com m pontos de cada recurso:
- tábua: m caminhos;
- ferramenta de pedra: m²;
- lingote: 2m², por causa das duas receitas;
- ferramenta de ferro: m³ + m².

Com m = 2 isso dá 2, 4, 8 e 12 caminhos; com m = 3, 3, 9, 18 e 36. Fora isso há a ordem das coletas e as idas à oficina, que a carga limitada (4 itens) às vezes obriga a repetir. Num mundo típico, m ≈ 3, porque 16 pontos com 5 opções dão cerca de 3,2 pontos por recurso.

## 3. O problema contingente P = ⟨F, I, O, Sens, G⟩

**Fluentes F:**
- `at(l)` para l ∈ {início, oficina, ponto 0, …, ponto 15};
- `tem(p, t)` e `vazio(p)`: ocultos e estáticos;
- `qtd(i, k)` e `carga(L)`: conhecidos.

**Estado inicial I:**
- `at(início)`, `qtd(i, 0)` para todo item i, `carga(0)`;
- para cada ponto p: `oneof(tem(p, madeira), tem(p, pedra), tem(p, ferro), tem(p, carvão), vazio(p))`;
- opcional, a **garantia do gerador**: para cada recurso t, a cláusula `tem(0, t) ∨ … ∨ tem(15, t)`.

**Ações O:**

```
ir(l, l′)        pre: at(l)
                 efeito: at(l′), ¬at(l)
                 custo: distância de Manhattan de l a l′ (o mapa é conhecido nesta formulação)

coletar(p)       pre: at(p), carga(L), L < 4
                 efeitos CONDICIONAIS, um por recurso t e quantidade k:
                   tem(p, t) ∧ qtd(t, k) ∧ carga(L)  ▷  qtd(t, k+1), ¬qtd(t, k), carga(L+1), ¬carga(L)
                   (se vazio(p), nada acontece)
                 custo: 1

fabricar(r)      pre: at(oficina) e os insumos de r na carga
                 efeito: consome os insumos e soma 1 unidade do produto
                 custo: 1
```

**Sensores** (o par ⟨condição, literal⟩ de Bonet & Geffner): para cada lugar l e cada ponto p visível de l, o sensor ⟨`at(l)`, `tem(p, t)`⟩ informa o valor de `tem(p, t)`.

**Meta G:** `qtd(g, k)` para algum k ≥ 1.

**Solução:** uma **política forte**, isto é, uma árvore de ações que atinge G em todo mundo consistente com I. O planejador `plan()` acha a política de menor custo no pior caso; `plan_any()` acha alguma política forte com busca gulosa.

## 4. Onde o plano se ramifica

O plano só se ramifica numa **observação incerta**: ao executar `ir(l, l′)` e chegar a um lugar cujo raio de visão contém pontos ainda desconhecidos. Nesta grade isso acontece em dois casos:

- **Ao chegar a um ponto de coleta desconhecido.** O ponto vê só a si mesmo, então são até **5 ramos** (madeira, pedra, ferro, carvão, vazio). Com a garantia, ramos que tornariam algum recurso impossível são descartados.
- **Ao chegar pela primeira vez à oficina.** Ela vê 4 pontos ao mesmo tempo, então são até 5⁴ = **625 ramos**.

`coletar` e `fabricar` nunca ramificam. Quando o agente coleta, já está no ponto e já viu o conteúdo. Por isso o efeito condicional de `coletar` é decidido em cada ramo: a condição vira conhecida antes de a ação ser aplicada.

**Simplificação desta implementação:** a observação acontece só no destino de `ir`. O agente da tese observa a cada passo do caminho, então vê pontos de passagem que o contingente ignora. Isso favorece o agente da tese e precisa constar no texto. A versão fiel teria ramos em cada célula do caminho e uma árvore ainda maior.

**Tamanho da árvore.** Uma política que explora pontos em sequência tem até 5 ramos por ponto visitado (625 na oficina). Uma exploração completa distingue até 5¹⁶ ≈ 1,5 × 10¹¹ histórias de observação, uma por mundo. A política para uma meta corta os ramos em que a meta já pode ser atingida, mas continua exponencial no número de pontos ainda incertos.

**Espaço de busca.** Um nó do contingente é (lugar, carga, o que se sabe de cada ponto). Cada ponto pode estar desconhecido ou conhecido com um de 5 conteúdos: 6 valores por ponto. Com 18 lugares e 495 cargas possíveis (até 4 itens de 8 tipos), são até 18 × 495 × 6¹⁶ ≈ 2,5 × 10¹⁶ nós.

## 5. Existe plano?

Com o mapa conhecido, o agente pode visitar todos os pontos. Logo:

> existe política forte ⇔ a meta é atingível em **todo** mundo consistente com I.

- **Sem a garantia:** o mundo "todos os pontos desconhecidos vazios" é consistente e não tem recursos. Não há plano forte. O planejador prova isso na raiz (h = ∞).
- **Com a garantia:** todo mundo consistente tem pelo menos uma fonte de cada recurso. Existe plano forte.

A garantia é uma **cláusula não unitária**, `∨p tem(p, ferro)`, e é invariante, porque o conteúdo não muda. É o tipo de invariante que os problemas simples de Bonet & Geffner (2011) admitem em I. O K₀, e a base Π da tese, que guardam só literais, não a representam; Palacios & Geffner recuperam disjunções assim com *tags* e *merges*. A versão contingente usa a cláusula; a tese não.

## 6. A formulação da tese, lado a lado

| | Contingente | Tese |
|---|---|---|
| coletar | ação condicional `tem(p, t) ▷ +1 t` | evento com pré-condição de conhecimento `K tem(p, t)` |
| fluente oculto no corpo de efeito condicional | sim: viola a condição R2 dos problemas simples | não |
| o que conta como plano | política forte para todos os mundos | plano sobre (x, Π) só com o que já se sabe |
| quando não há plano | não há solução | explora e replaneja quando Π muda |
| nó da busca | (lugar, carga, crença sobre os 16 pontos): até 2,5 × 10¹⁶ | (lugar, carga), com Π fixo durante a busca: até 18 × 495 = 8.910 |
| usa a garantia "cada recurso existe" | sim | não (Π não representa disjunções) |
| replaneja | não; a política já cobre tudo | sim, a cada mudança de Π |

## 7. Experimento E3

- **Ambiente:** grade 13 × 13, mapa conhecido para todos os métodos, uma meta a partir do início.
- **Variação:** número de pontos k ∈ {4, 6, 8, 10, 12, 16}.
- **Repetições:** 5 sementes × 4 metas.
- **Limite:** 20 s por planejamento contingente.
- **Medidas:**
  - se há plano e se ele foi achado no limite;
  - o tamanho da busca: nós expandidos, nós gerados e estados de crença guardados;
  - o tamanho da política;
  - os passos no mundo real;
  - o tempo.

Para a tese, os nós contados somam todas as buscas feitas até cumprir a meta. Os resultados estão em `results/e3_contingente.json` e `results/e3_resumo.json`.

## 8. Resultados do E3 (tamanho da busca)

Medianas por instância (20 instâncias por k). Para a tese, os nós somam todas as buscas até cumprir a meta. "> N" indica que a busca estourou os 20 s depois de gerar N nós (limite inferior). "pulado" indica que a mesma meta já tinha estourado em todas as sementes de um k menor.

| k | Contingente ótimo: resolvidas | Nós gerados | Estados guardados | Contingente qualquer: resolvidas | Nós gerados | Tese (dirigida): nós gerados | Passos: tese (dirigida) / oráculo |
|---|---|---|---|---|---|---|---|
| 4 | 20/20 | 7.114 | 782 | 20/20 | 1.108 | 222 | 31,5 / 23,1 |
| 6 | 20/20 | 309.518 | 38.407 | 5/20 | > 2,1 milhões | 412 | 28,2 / 20,9 |
| 8 | 1/20 | > 1,7 milhão | — | 5/20 (15 pulados) | 69.664 | 336 | 30,2 / 21,4 |
| 10 | 1/20 (15 pulados) | > 1,8 milhão | — | 0/20 | > 1,0 milhão | 362 | 24,2 / 19,0 |
| 12 | 0/20 (15 pulados) | > 1,9 milhão | — | pulado | — | 489 | 26,6 / 20,1 |
| 16 | pulado | — | — | pulado | — | 368 | 23,1 / 19,2 |

As instâncias resolvidas com 8 e 10 pontos são metas de tábua em que a madeira fica visível logo no início.
