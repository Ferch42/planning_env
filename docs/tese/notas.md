# Notas para a tese

Pontos que ficaram implícitos ou fora do artigo e que valem ser discutidos na tese.

## Observar os efeitos dos próprios operadores

No framework, a função de atualização da base de conhecimento recebe só a observação,
$\Delta(\Pi, w)$, e não a ação executada. A premissa de consistência
($\Pi \subseteq \bar\sigma \Rightarrow \delta_R(\Pi, \Omega(x', \sigma')) \subseteq \bar\sigma'$)
exige então, implicitamente, que os efeitos dos operadores do agente sejam observados: se o agente
sabe "tenho 0 madeiras" e coleta madeira, só a observação do inventário permite corrigir o fato
antigo; sem ela, a base guardaria um fato que o operador tornou falso.

Na Forja isso vale porque o inventário é sempre observado.

Alternativa para discutir: dar a ação à atualização, $\Delta(\Pi, a, w)$, para que as regras
apliquem os efeitos conhecidos dos operadores mesmo quando não são observados. Muda a assinatura de
$\Delta$, as regras e o laço principal do HKNP.
