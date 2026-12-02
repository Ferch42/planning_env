# Forja-base como planejamento contingente

Esta nota formaliza o Forja-base como um problema de planejamento contingente, no formato de Bonet & Geffner (IJCAI 2011) e Palacios & Geffner (JAIR 2009). O objetivo é ter um ponto de comparação direto com a abordagem da tese. Código: `contingent.py`. Experimento: `run_contingent.py`.

## 1. O problema contingente

P = ⟨F, I, O, Sens, G⟩:

- **F (fluentes):**
  - `tem(p, t)` e `vazio(p)` para cada ponto de coleta p;
  - `qtd(i, k)` e `carga(L)`;
  - `at(q)` para cada lugar q (pontos e oficina).
- **I (estado inicial):**
  - posição e carga conhecidas;
  - para cada ponto, `oneof(tem(p, madeira), tem(p, pedra), tem(p, ferro), tem(p, carvão), vazio(p))`;
  - opcionalmente, a **garantia do gerador**: "cada recurso existe em algum ponto". É uma restrição de cardinalidade sobre vários pontos ao mesmo tempo.
- **O (ações):**
  - `ir(q)`: pré `at(q′)`; efeito `at(q)`, `¬at(q′)`; custo = distância. Nesta formulação o mapa é conhecido.
  - `coletar(p)` é uma **ação condicional**: pré `at(p)`; efeitos `tem(p, t) ∧ qtd(t, k) ∧ carga(L) ▷ qtd(t, k+1), carga(L+1)`, um para cada t, k e L. O efeito depende de um fluente oculto.
  - `fabricar(r)`: pré `at(oficina)` e os insumos; efeito: consome os insumos e produz o item.
- **Sens (sensoriamento):**
  - passivo, igual a Φ: em `at(q)`, observa `tem/vazio` de todo ponto a distância ≤ r de q;
  - cada observação incerta abre ramos no plano (AND).
- **G (meta):** `qtd(g, k ≥ 1)`.

**Solução:** uma **política forte**, isto é, um plano em árvore que atinge G em todo mundo consistente com I.

- `plan()` acha a política de menor custo no pior caso.
- `plan_any()` acha alguma política forte, com busca gulosa, como faria um planejador FOND.

**Crença:** o estado de crença é b = (lugar, carga, dom), em que dom[p] é o conjunto de conteúdos ainda possíveis do ponto p. Os pontos são independentes; a garantia do gerador é checada por emparelhamento entre recursos e pontos distintos. Por isso essa crença é **exata**, como na crença por literais mais invariantes de Bonet & Geffner, Teorema 2.

## 2. Existe plano?

Com o mapa conhecido e o sensoriamento passivo, sempre é possível visitar todos os pontos. Logo:

> existe política forte ⇔ a meta é atingível em **todo** mundo consistente com I.

- **Sem a garantia do gerador:** o mundo "todos os pontos desconhecidos vazios" é consistente e não tem recursos. Não há política forte, a não ser que os pontos vistos no início já bastem. O planejador prova isso na raiz (h = ∞).
- **Com a garantia:** todo mundo consistente tem pelo menos uma fonte de cada recurso. Existe política forte.

A garantia é uma restrição de cardinalidade ("pelo menos um") que **o K₀ e a base Π da tese não representam**, porque guardam só literais. É exatamente o tipo de disjunção que Palacios & Geffner recuperam com *tags* e *merges*. No contingente exato ela é usada; na tese, não.

## 3. Onde a tese difere: plano com o que se sabe, não com o que pode ser

A formulação da qualificação evita a ação condicional. O evento `coletar` tem **pré-condição de conhecimento**:

> `K tem(p, t)`: só é aplicável se Π já sabe que p tem t.

Com isso não há fluente oculto no corpo de um efeito condicional. Essa é a condição R2 dos problemas *simples* de Bonet & Geffner, que a formulação contingente acima **viola** (`tem(p, t) ▷ …`).

O agente da tese não planeja os ramos. Ele:
1. procura um plano clássico sobre (x, Π), usando só o que já sabe;
2. se não há plano, explora (par (x, a) menos usado);
3. replaneja quando Π muda.

A pergunta "existe plano?" muda de sentido nos dois casos:

- **No contingente:** "existe política forte que cobre todos os mundos possíveis?" A resposta é sim ou não, e a política resultante pode ser enorme.
- **Na tese:** "com o que eu sei agora, existe plano?" Se não, o agente explora até existir. Sob as premissas (mundo finito e conectado, garantia do gerador), a exploração por contagem acaba vendo todos os pontos, e então existe plano.

## 4. Experimento E3

- **Ambiente:** grade 13×13, mapa conhecido para todos os métodos, uma meta a partir do início.
- **Variação:** número de pontos de coleta k ∈ {4, 6, 8, 10, 12, 16}.
- **Repetições:** 5 sementes × 4 metas (tábua, ferramenta de pedra, lingote, ferramenta de ferro).
- **Limite de tempo:** 20 s por planejamento contingente.
- **Métodos:**
  - **C-ótimo** e **C-qualquer:** política forte, com a garantia do gerador. Medimos se achou, o tamanho da política (nós OR), o custo no pior caso, o custo realizado no mundo verdadeiro e o tempo.
  - **C-sem:** existe política forte sem a garantia?
  - **Proposta:** o agente da tese com o mapa conhecido. Medimos os passos no mundo verdadeiro, o tempo de planejamento e se havia plano logo no início.
  - **Oráculo:** conhece tudo; dá o mínimo de passos.

Resultados em `results/e3_contingente.json` e `results/e3_log.txt`.

## 5. Resultados do E3

Médias sobre 20 instâncias por k (5 sementes × 4 metas). O limite é de 20 s por planejamento contingente.

**Instâncias resolvidas:**

| Pontos (k) | Contingente ótimo | Política (nós, mediana) | Contingente qualquer | Sem a garantia |
|---|---|---|---|---|
| 4 | 20/20 | 29 | 20/20 | 1/20 |
| 6 | 20/20 | 1.097 | 5/20 | 1/20 |
| 8 | 1/20 | 133 | 5/20 | 1/20 |
| 10 | 1/20 | 633 | 0/20 | 0/20 |
| 12 | 0/20 | — | 0/20 | 0/20 |
| 16 | 0/20 | — | 0/20 | 0/20 |

As únicas instâncias resolvidas com 8 e 10 pontos foram metas de tábua em que a madeira está visível desde o início.

**Passos no mundo real:**

| Pontos (k) | Contingente ótimo | Sua, contagem | Sua, dirigida | Oráculo |
|---|---|---|---|---|
| 4 | 28,6 | 139,4 | 31,5 | 23,1 |
| 6 | 24,4 | 126,5 | 28,2 | 20,9 |
| 8 | — | 166,0 | 30,2 | 21,4 |
| 10 | — | 70,8 | 24,2 | 19,0 |
| 12 | — | 64,4 | 26,6 | 20,1 |
| 16 | — | 66,8 | 23,1 | 19,2 |

A abordagem da tese planeja em 0,01 a 0,05 s por meta em todos os k.

**Leitura:**

- A política contingente cresce exponencialmente com o número de pontos ocultos.
- A abordagem da tese não ramifica e escala.
- Com exploração por contagem, ela anda até 5 vezes mais que o contingente ótimo.
- Com exploração dirigida (ir até onde se vê um ponto desconhecido), fica a 3 ou 4 passos do contingente ótimo, onde ele resolve.

**Exploração dirigida (`explore="directed"`):** quando não há plano, o agente vai, por rotas conhecidas em H, até a célula mais próxima de onde se vê um ponto ainda desconhecido em Π. Sem rota conhecida, volta à exploração por contagem.
