# Pendências para a submissão (ICAPS 2027)

Prazo do artigo: **14/12/2026, 23:59 UTC-12**. Resumo: 07/12 (conferir se título e resumo
foram cadastrados no EasyChair; depois disso só ajustes menores).

## Não esquecer

- [ ] **Introdução**: substituir o "Bla bla bla" (o call permite desk reject por falta de clareza).
- [ ] **Páginas**: 8 páginas + referências, template AAAI-27. Nada além de referências (e da
      declaração ética opcional) na página 9. Compilar e conferir.
- [ ] **Duplo-cego**: sem nomes, afiliação ou agradecimentos identificáveis; trabalho próprio
      (qualificação) citado na terceira pessoa.
- [x] **Reprodutibilidade** (feito, exceto link e commit) (no corpo do artigo, seção experimental):
  - hardware e SO (rodou em Intel Xeon 2.1 GHz, 4 núcleos, Linux, Python 3.11);
  - limites de tempo e memória por instância: contingente 6 GB e 4 h; agentes limitados a
    200 mil passos (falta no texto);
  - como as instâncias são geradas (sementes 0–9, metas) e onde obtê-las;
  - versão (commit) do código;
  - aleatoriedade: número de rodadas e dispersão (já temos: medianas e IQR sobre 10 mundos).
- [ ] **Disponibilidade**: frase com link anônimo para o código (recomendado).
- [ ] **Referências**: verificar as 31 entradas do `references.bib` (citação inexistente dá desk
      reject); em especial `rozek2024`, lida só pelo resumo. Tirar o comentário "to be verified"
      de `related.tex`.
- [ ] **Declaração ética** (opcional): pode ir nas páginas de referências.
- [ ] **Material suplementar** (opcional): até 100 MB, anônimo, entregue até o prazo do artigo.
