# Forja-base: especificação

Domínio experimental do artigo, escrito no arcabouço da qualificação (`docs/qualificacao/`, cap. 4 e 5).

## Estado (c, x)

- **x**: posição (i, j) numa grade N×N. As ações N, S, L, O movem; só as bordas bloqueiam. TX não depende de c. O agente não conhece TX e aprende pelo buffer H.
- **c**: teoria completa sobre as proposições
  - `tem(p, t)` / `vazio(p)`: conteúdo do ponto de coleta p, uma fonte inesgotável (estático);
  - `qtd(i, k)`: o agente carrega k unidades do item i;
  - `carga(L)`: carga total, até a capacidade (4).
- **Pontos de coleta**: 4 por região, em posições fixas. Regiões 6×6 por padrão; `region` maior espalha os pontos.
- **Oficina**: fixa, no centro. **Início**: (0, 0).

## Eventos e operadores (O aterrado, indexado por (xe, ae))

- `coletar` no ponto p: pre `tem(p, t)`, `qtd(t, k)`, `carga(L < cap)`; efeito k+1, L+1.
- `fabricar:r` na oficina, para cada receita r: consome os insumos e soma o produto.
- `descartar:i` na oficina: tira 1 unidade (evita a carga ficar travada).
- Num mundo completo, no máximo um operador por transição é aplicável (testado).

## Receitas

| Item | Receita |
|---|---|
| tábua | 1 madeira |
| ferramenta de pedra | 1 tábua + 1 pedra |
| lingote | 1 ferro + 1 carvão **ou** 1 ferro + 2 madeira |
| ferramenta de ferro | 1 tábua + 1 lingote |

## Observação Φ e regras Υ

- **Φ(c, x)**: `tem`/`vazio` de todos os pontos a distância de Chebyshev ≤ r (r = 2), mais a carga inteira. Φ ⊆ c.
- **Υ**, com regras ρ = (Γkb, Γobs, Γnew), aplicadas até o ponto fixo:
  - **R1** cópia dos literais observados dos pontos;
  - **R2** carga: `qtd(i, k)` observado, com os outros k falsos;
  - **R3** exatamente um: conteúdo conhecido, logo as outras opções são falsas;
  - **R4** exclusão: 4 opções falsas, logo a quinta é verdadeira.

## Metas

ΓG = "o agente sabe que carrega o item g". Ao cumprir uma meta, o item é entregue (sai da carga) e chega a próxima meta, a partir de onde o agente parou.

## Agente (Algoritmo 5 da qualificação)

- Se existe plano sobre (x, Π) usando o grafo H, executa.
- Senão, explora pelo par (x, a) menos executado. A variante da qualificação explora ao acaso.
- **Busca hierárquica**: os nós são (x, Π) e cada expansão é um evento; a rota até xe é uma BFS em H.
- **Busca achatada**: mesmos nós e mesma informação, expandidos ação a ação.
- As duas buscas usam custo uniforme em passos. A qualificação usava BFS por número de eventos.

## Decisões provisórias

- Carga como `qtd(i, k)`.
- Raio 2, em distância de Chebyshev.
- Sem correlações por terreno.
- O item é entregue ao cumprir a meta.
- A entrega é a única mudança de c fora dos eventos do agente. Ela acontece na fronteira entre metas e é observada.
