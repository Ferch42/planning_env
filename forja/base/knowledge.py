"""Base de conhecimento Π = (Π+, Π−) e regras de atualização Υ (qualificação, Def. 14).

Uma regra ρ = (Γkb, Γobs, Γnew) é aplicável a (Π, ψ) se Γkb ⊆ Π e Γobs ⊆ ψ.
Δ aplica todas as regras aplicáveis; aqui repetimos até o ponto fixo, para que
regras que dependem do resultado de outras (ex.: "exatamente um" depois da cópia)
sejam aplicadas no mesmo passo.

Famílias de regras do Forja-base:
  R1 cópia        ({}, {l}, {l})                 para todo literal de ponto
  R2 carga        ({}, {qtd(i,k)}, {qtd(i,k), ¬qtd(i,k') k'≠k})   (idem carga(L))
  R3 exatamente um ({o}, {}, {¬o' para as outras opções do ponto})
  R4 exclusão     ({¬o' para as outras 4 opções}, {}, {o})
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Tuple

from .domain import ITEMS, OPTIONS, Params, carga, option_prop, points, qtd

Theory = Tuple[FrozenSet, FrozenSet]
EMPTY: Theory = (frozenset(), frozenset())


@dataclass(frozen=True)
class Rule:
    name: str
    kb_pos: FrozenSet = frozenset()
    kb_neg: FrozenSet = frozenset()
    obs_pos: FrozenSet = frozenset()
    obs_neg: FrozenSet = frozenset()
    new_pos: FrozenSet = frozenset()
    new_neg: FrozenSet = frozenset()


def build_rules(params: Params, use_inference: bool = True) -> List[Rule]:
    F = frozenset
    rules: List[Rule] = []
    cap = params.capacity
    for p in range(len(points(params))):
        opts = [option_prop(p, o) for o in OPTIONS]
        for l in opts:                                            # R1
            rules.append(Rule(f"copia+{l}", obs_pos=F([l]), new_pos=F([l])))
            rules.append(Rule(f"copia-{l}", obs_neg=F([l]), new_neg=F([l])))
        if not use_inference:
            continue
        for l in opts:
            others = F(o for o in opts if o != l)
            rules.append(Rule(f"um:{l}", kb_pos=F([l]), new_neg=others))      # R3
            rules.append(Rule(f"exclui:{l}", kb_neg=others, new_pos=F([l])))  # R4
    for i in ITEMS:                                               # R2
        for k in range(cap + 1):
            rules.append(Rule(f"qtd:{i}={k}", obs_pos=F([qtd(i, k)]), new_pos=F([qtd(i, k)]),
                              new_neg=F(qtd(i, k2) for k2 in range(cap + 1) if k2 != k)))
    for L in range(cap + 1):
        rules.append(Rule(f"carga={L}", obs_pos=F([carga(L)]), new_pos=F([carga(L)]),
                          new_neg=F(carga(L2) for L2 in range(cap + 1) if L2 != L)))
    return rules


class Updater:
    """Δ(Π, ψ, Υ), com as regras indexadas pelos literais de que dependem."""

    def __init__(self, rules: List[Rule]):
        self.rules = rules
        self.by_obs_pos: Dict = {}
        self.by_obs_neg: Dict = {}
        self.kb_rules: List[Rule] = []
        for r in rules:
            if r.obs_pos:
                self.by_obs_pos.setdefault(next(iter(r.obs_pos)), []).append(r)
            elif r.obs_neg:
                self.by_obs_neg.setdefault(next(iter(r.obs_neg)), []).append(r)
            else:
                self.kb_rules.append(r)
        self.by_kb: Dict = {}
        for r in self.kb_rules:
            for l in r.kb_pos:
                self.by_kb.setdefault(("+", l), []).append(r)
            for l in r.kb_neg:
                self.by_kb.setdefault(("-", l), []).append(r)

    @staticmethod
    def _applicable(r: Rule, pos, neg, obs_pos, obs_neg) -> bool:
        return (r.kb_pos <= pos and r.kb_neg <= neg and r.obs_pos <= obs_pos and r.obs_neg <= obs_neg)

    def delta(self, pi: Theory, obs: Theory) -> Theory:
        pos, neg = set(pi[0]), set(pi[1])
        obs_pos, obs_neg = obs
        cand = []
        for l in obs_pos:
            cand += self.by_obs_pos.get(l, [])
        for l in obs_neg:
            cand += self.by_obs_neg.get(l, [])
        cand += [r for l in pos for r in self.by_kb.get(("+", l), [])]
        cand += [r for l in neg for r in self.by_kb.get(("-", l), [])]
        while True:
            add_pos, add_neg = set(), set()
            for r in cand:
                if self._applicable(r, pos, neg, obs_pos, obs_neg):
                    add_pos |= r.new_pos
                    add_neg |= r.new_neg
            assert not (add_pos & add_neg), "regras com efeitos conflitantes"
            new_pos = (pos - add_neg) | add_pos
            new_neg = (neg - add_pos) | add_neg
            if new_pos == pos and new_neg == neg:
                return frozenset(pos), frozenset(neg)
            fresh = (new_pos - pos, new_neg - neg)
            pos, neg = new_pos, new_neg
            cand = [r for l in fresh[0] for r in self.by_kb.get(("+", l), [])] + \
                   [r for l in fresh[1] for r in self.by_kb.get(("-", l), [])]


def consistent(pi: Theory, c: set) -> bool:
    """Π ⊆ c: tudo que Π afirma é verdadeiro no mundo."""
    return pi[0] <= c and not (pi[1] & c)
