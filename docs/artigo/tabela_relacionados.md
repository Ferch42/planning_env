# Trabalhos relacionados: tabela comparativa

Dimensões tiradas das escolhas do HKNP: (1) como o estado é fatorado; (2) como o planejador trata o
que está escondido; (3) o que faz o conhecimento mudar; (4) se há níveis e como eles se ligam;
(5) o que o trabalho tem a ver com o nosso, ou seja, por que citá-lo.

HKNP, para referência: estado (x, σ), x observável, σ parcialmente observável; planeja só com o que
sabe (Π⁺, Π⁻) e explora quando não basta; o conhecimento muda por observação passiva e regras de
atualização; dois níveis ligados só por pontos de contato conhecidos; rotas sobre transições
experimentadas; determinístico e qualitativo; metas em sequência com conhecimento mantido.

| Trabalho | Fatoração do estado | Oculto: como é tratado | O que muda o conhecimento | Níveis / ponte | Relação com o HKNP |
|---|---|---|---|---|---|
| CFF, CLG, POND (hoffmann2005, albore2009, bryce2006); To et al. (to2011) | Única, proposicional | Belief state completo, ramifica em cada observação; plano/política offline | Efeitos e sensoriamento das ações | Nenhum | É o baseline do exp. B: completo, mas custo exponencial no número de fatos escondidos |
| K0 / K_i (palacios2009); aproximação-0 (son2001) | Única | Literais K (Kp, K¬p), correto e incompleto; K_i completo com largura ≤ i | Efeitos das ações | Nenhum | Origem da nossa representação Π = (Π⁺, Π⁻) e da garantia de correção (já citado no Background) |
| K-replanner (bonet2011); SDR (brafman2012) | Única | Online: assume valores convenientes para o desconhecido (otimista, ou amostra um estado) e replaneja quando a observação contradiz | Sensoriamento após cada ação | Nenhum | Vizinho mais próximo no laço planejar–executar–replanejar. Diferença: eles apostam em valores; o HKNP só usa o que sabe e explora quando falta |
| PKS (petrick2002) | Única, bases de conhecimento | Planeja no nível do conhecimento (fatos sabidos), sem estados possíveis | Ações e ações de sensoriamento | Nenhum | Mesma ideia de planejar sobre o que se sabe. Diferença: no HKNP o conhecimento muda por observação passiva + regras, não por efeitos epistêmicos das ações |
| Filtragem lógica (amir2003); belief tracking (bonet2014) | Única | Rastreamento exato (ou aproximado) do conjunto de estados possíveis | Ação conhecida + observação | Nenhum | Alternativa exata às regras de atualização; nossas regras são uma versão local, correta e incompleta |
| MOMDP (ong2010) | x totalmente observável + y parcialmente observável | Crença probabilística só sobre y | Observação (probabilística) | Nenhum (fatoração, não hierarquia) | Mesma divisão do estado que a nossa. Diferença: probabilístico, resolvido sobre crenças; sem níveis nem pontos de contato |
| HiP-MDP (doshivelez2016) | Estado + parâmetro escondido estático | Inferência probabilística do parâmetro | Interação | Nenhum | Paralelo aos fatos estáticos escondidos (conteúdo das fontes); visão estatística, não lógica |
| BHPN (kaelbling2013) | Geométrico + simbólico, em espaço de crença | Fluentes de crença probabilísticos; planeja em crença e replaneja | Ações de observação | Hierárquico (HPN): refinamento de operadores abstratos | Hierarquia + incerteza mais próxima em robótica. Diferença: crença probabilística e modelo geométrico dado; nós: conhecimento qualitativo, rotas aprendidas |
| TAMP (garrett2020) | Simbólico + geométrico | Totalmente observável | — | Dois níveis ligados por restrições/streams | Mesma separação em dois níveis; não trata informação escondida |
| Opções (sutton1999) | — | — | — | Macro-ações temporais | A rota + ativação de um ponto de contato funciona como uma opção, mas é planejada, não aprendida |
| POHRL (rozek2024) | Abstrato simbólico + baixo nível RL | Predicados desconhecidos com valores possíveis conhecidos; plano abstrato divide o POMDP em semi-POMDPs | Revelação durante a execução | Dois níveis (plano + RL) | Trabalho mais próximo do modelo de interação. **Só lemos o resumo**: comparação deve ser cautelosa |
| Policy sketches / craft world (andreas2017); Malmo, MineRL, Crafter (johnson2016malmo, guss2019minerl, hafner2022crafter) | Observação completa ou pixels | Sem teoria simbólica escondida | — | Hierarquia aprendida (sketches) | Mesmo tipo de domínio (fabricação); tratados com RL. Forja mantém a estrutura de forma determinística e comparável |

## Leitura da tabela

- Ninguém da tabela combina as três coisas: estado dividido em parte observável e parte escondida,
  planejamento só com o que se sabe (sem crença), e dois níveis ligados só por pontos de contato.
  As peças existem separadas: a divisão do estado no MOMDP, o planejamento com o que se sabe no
  PKS/K0, a hierarquia no BHPN/TAMP.
- Os mais relevantes para o texto: (1) contingente offline e replanejadores online, porque é contra
  eles que o exp. B compara e é deles que vem a ideia de replanejar; (2) PKS e K0, pela
  representação do conhecimento; (3) MOMDP e BHPN, pela divisão do estado e pela hierarquia sob
  incerteza; (4) POHRL, como vizinho mais próximo, com cautela.
- Os benchmarks de fabricação entram numa frase só, para situar o Forja.
