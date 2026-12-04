"""Contingent formulation of Forja-base and an AND/OR planner for strong policies.

Contingent problem P = <F, I, O, Sens, G> (Bonet & Geffner 2011; Palacios & Geffner 2009):
  F    : has(p,t), empty(p), qty(i,k), load(L), at(place)
  I    : known position and load; for every point p,
         oneof(has(p,wood), has(p,stone), ..., has(p,fiber), empty(p))
         (+ optional generator guarantee: for each resource t, the clause
          has(0,t) v ... v has(15,t), an invariant that K0 / Pi cannot represent)
  O    : go(q)        cost = distance; the map is known in this formulation
         collect(p)   CONDITIONAL action: has(p,t) & qty(t,k) & load(L<cap) |> qty(t,k+1), load(L+1)
         craft(r)     at the workshop
  Sens : passive sensing through the field of view: on arriving at q, observe the content
         of every point within distance r of q (as Phi)
  G    : qty(g, k >= 1)

Solution: a strong policy (a tree-shaped plan) that reaches G in EVERY world consistent with I.
plan() returns the policy with minimum worst-case cost; plan_any() returns some strong policy
(greedy depth-first). The search is AND/OR over belief states b = (place, load, dom), where
dom[p] is the set of contents point p may still have. Points are independent (the guarantee
is checked by matching resources to distinct points), so this belief is EXACT.

When the agent collects at p it already sees p (radius >= 0), so in every branch the condition
of collect(p) is known when the action is applied: the conditional effect is never applied
"blindly" here, but it is what gives the action its semantics in the world.

Plan existence: with a known map and passive sensing the agent can visit every point, so a
strong policy exists iff the goal is achievable in every world consistent with I. Without the
generator guarantee, the world "every unknown point is empty" is consistent and lacks the
resources, so there is no strong policy (proved by h = inf at the root). With it, there is one.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .domain import OPTIONS, PRODUCTS, RECIPES, RESOURCES, Params, points, start, workshop

INF = float("inf")
NOPT = len(OPTIONS)                         # madeira, pedra, ferro, carvao, vazio
FULL = (1 << NOPT) - 1
RIDX = {t: i for i, t in enumerate(RESOURCES)}
VAZIO_BIT = 1 << (NOPT - 1)
ITEMS = RESOURCES + PRODUCTS
IIDX = {i: k for k, i in enumerate(ITEMS)}


def popcount(m):
    return bin(m).count("1")


def bits(m):
    return [i for i in range(NOPT) if m >> i & 1]


def needed_resources(goal: str) -> List[frozenset]:
    """Conjuntos alternativos de recursos brutos que bastam para fabricar o item (receitas OU)."""
    if goal in RESOURCES:
        return [frozenset([goal])]
    alts = []
    for r in RECIPES:
        if r.output != goal:
            continue
        parts = [needed_resources(i) for i, _ in r.inputs]
        for combo in itertools.product(*parts):
            alts.append(frozenset().union(*combo))
    return alts


def relevant_resources(goal: str) -> frozenset:
    return frozenset().union(*needed_resources(goal))


@dataclass
class CPlanResult:
    exists: Optional[bool]          # True, False (provado) ou None (estourou o limite)
    cost: float                     # custo no pior caso
    expanded: int
    seconds: float
    policy_nodes: int = 0           # nós OR da política (tamanho do plano em árvore)
    policy: Dict = field(default_factory=dict)
    generated: int = 0              # nós gerados (filhos AND/OR criados)
    states: int = 0                 # estados de crença distintos guardados (memória)


class ContingentForja:
    def __init__(self, params: Params, guarantee: bool = True, require=RESOURCES):
        self.P = params
        self.guarantee = guarantee
        self.require = tuple(require)        # resources the generator guarantees
        self.pts = points(params)
        self.ws = workshop(params)
        self.places = self.pts + [self.ws]
        self.n = len(self.pts)
        self.vis = [[p for p, pp in enumerate(self.pts)
                     if max(abs(pp[0] - q[0]), abs(pp[1] - q[1])) <= params.radius] for q in self.places]
        self.vis_start = [p for p, pp in enumerate(self.pts)
                          if max(abs(pp[0] - start(params)[0]), abs(pp[1] - start(params)[1])) <= params.radius]

    # ---- distância (mapa conhecido, sem obstáculos)
    @staticmethod
    def dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # ---- consistência da crença com a garantia do gerador (emparelhamento recurso -> ponto distinto)
    def consistent(self, dom) -> bool:
        if any(d == 0 for d in dom):
            return False
        if not self.guarantee:
            return True
        cand = [[p for p in range(self.n) if dom[p] >> RIDX[r] & 1] for r in self.require]
        used = set()

        def match(k):
            if k == len(cand):
                return True
            for p in cand[k]:
                if p not in used:
                    used.add(p)
                    if match(k + 1):
                        return True
                    used.discard(p)
            return False
        return match(0)

    def observe(self, dom, visible) -> List[tuple]:
        """Ramos AND: um por combinação de conteúdos dos pontos visíveis ainda incertos."""
        unk = [p for p in visible if popcount(dom[p]) > 1]
        if not unk:
            return [dom]
        outs = []
        for combo in itertools.product(*[bits(dom[p]) for p in unk]):
            d = list(dom)
            for p, b in zip(unk, combo):
                d[p] = 1 << b
            d = tuple(d)
            if self.consistent(d):
                outs.append(d)
        return outs

    def initial_beliefs(self, world_content=None):
        """Crença inicial: tudo possível; os pontos visíveis do início já são observados.
        Devolve a lista de crenças possíveis (uma por observação inicial possível) ou,
        se world_content é dado, só a crença do mundo real."""
        dom = tuple([FULL] * self.n)
        if world_content is None:
            return self.observe(dom, self.vis_start)
        d = list(dom)
        for p in self.vis_start:
            o = world_content[p]
            d[p] = 1 << (OPTIONS.index(o))
        return [tuple(d)]

    # ---- heurística admissível; ∞ = beco sem saída provado
    def h(self, place, inv, dom, goal):
        if inv[IIDX[goal]] > 0:
            return 0
        held = {ITEMS[i] for i in range(len(ITEMS)) if inv[i] > 0}
        # recursos garantidos em todo mundo consistente: os já vistos e, com a garantia, todos
        avail = set(held)
        for t in RESOURCES:
            if (self.guarantee and t in self.require) or any(dom[p] == 1 << RIDX[t] for p in range(self.n)):
                avail.add(t)
        if not self._achievable(goal, avail):
            return INF                                   # beco sem saída: não há plano forte
        pos = self.places[place] if place is not None else start(self.P)
        # precisa terminar na oficina fabricando algo (metas são produtos)
        if held & set(RESOURCES) or held & set(PRODUCTS):
            return self.dist(pos, self.ws) + 1
        rel = relevant_resources(goal)
        best = INF
        for p in range(self.n):
            if any(dom[p] >> RIDX[t] & 1 for t in rel):
                best = min(best, self.dist(pos, self.pts[p]) + 1 + self.dist(self.pts[p], self.ws) + 1)
        return best

    def _achievable(self, goal, avail):
        if goal in avail:
            return True
        for r in RECIPES:
            if r.output == goal and all(self._achievable(i, avail) for i, _ in r.inputs):
                return True
        return False

    # ---- ações aplicáveis num nó OR
    def actions(self, place, inv, dom, goal):
        cap = self.P.capacity
        load = sum(inv)
        rel = relevant_resources(goal)
        acts = []
        pos = self.places[place] if place is not None else start(self.P)
        for q, qpos in enumerate(self.places):
            if q == place:
                continue
            if q < self.n:
                d = dom[q]
                if d == VAZIO_BIT:
                    continue                                  # sabidamente vazio
                if not any(d >> RIDX[t] & 1 for t in rel):
                    continue                                  # só recursos irrelevantes
            acts.append(("ir", q, self.dist(pos, qpos)))
        if place is not None and place < self.n and load < cap:
            d = dom[place]
            if popcount(d) == 1 and d != VAZIO_BIT:
                t = RESOURCES[bits(d)[0]]
                if t in rel:
                    acts.append(("coletar", place, 1))
        if place == self.n:
            for r in RECIPES:
                if all(inv[IIDX[i]] >= k for i, k in r.inputs):
                    acts.append(("fabricar", r, 1))
        return acts

    def succ(self, place, inv, dom, act):
        kind, arg, _ = act
        if kind == "ir":
            return [(arg, inv, d) for d in self.observe(dom, self.vis[arg])]
        inv = list(inv)
        if kind == "coletar":
            t = RESOURCES[bits(dom[arg])[0]]           # efeito condicional: tem(p,t) ▷ +t
            inv[IIDX[t]] += 1
        else:
            for i, k in arg.inputs:
                inv[IIDX[i]] -= k
            inv[IIDX[arg.output]] += 1
        return [(place, tuple(inv), dom)]

    # ---- AND/OR com aprofundamento iterativo no custo (política forte ótima no pior caso)
    def plan(self, dom0, goal, limit=500_000, timeout=60.0, place=None, inv=None) -> CPlanResult:
        """place/inv: start state (default: the start cell, empty load). Used to chain goals."""
        t0 = time.time()
        inv0 = tuple(inv) if inv is not None else tuple([0] * len(ITEMS))
        root = (place, inv0, dom0)
        solved: Dict = {}
        lb: Dict = {}
        best_act: Dict = {}
        self._exp = 0
        self._gen = 0

        def H(s):
            return self.h(s[0], s[1], s[2], goal)

        def solve(s, bound):
            if s[1][IIDX[goal]] > 0:
                return 0
            if s in solved:
                return solved[s]
            hs = max(H(s), lb.get(s, 0))
            if hs > bound:
                return hs
            self._exp += 1
            if self._exp > limit or time.time() - t0 > timeout:
                raise TimeoutError
            best = INF
            acts = self.actions(*s, goal)
            acts.sort(key=lambda a: a[2])
            for a in acts:
                ca = a[2]
                if ca + 0 > bound:
                    best = min(best, ca)
                    continue
                kids = self.succ(*s, a)
                self._gen += len(kids)
                # pior ramo primeiro: os mais pessimistas (mais incerteza restante)
                worst = 0
                for k in kids:
                    v = solve(k, bound - ca)
                    worst = max(worst, v)
                    if ca + worst > bound:
                        break
                val = ca + worst
                if val < best:
                    best = val
                    if val <= bound:
                        best_act[s] = a
            if best <= bound:
                solved[s] = best
            else:
                lb[s] = best
            return best

        if H(root) == INF:
            return CPlanResult(False, INF, 0, time.time() - t0, generated=self._gen, states=len(solved) + len(lb))
        bound = H(root)
        try:
            while True:
                v = solve(root, bound)
                if v <= bound:
                    break
                if v == INF:
                    return CPlanResult(False, INF, self._exp, time.time() - t0, generated=self._gen, states=len(solved) + len(lb))
                bound = v
        except TimeoutError:
            return CPlanResult(None, INF, self._exp, time.time() - t0, generated=self._gen, states=len(solved) + len(lb))
        # tamanho da política: nós OR alcançáveis seguindo best_act
        seen, stack = set(), [root]
        while stack:
            s = stack.pop()
            if s in seen or s[1][IIDX[goal]] > 0:
                continue
            seen.add(s)
            stack += self.succ(*s, best_act[s])
        return CPlanResult(True, v, self._exp, time.time() - t0, len(seen), best_act, generated=self._gen, states=len(solved) + len(lb))

    # ---- política forte qualquer (não ótima): DFS gulosa, todos os ramos resolvidos
    def plan_any(self, dom0, goal, limit=2_000_000, timeout=120.0) -> CPlanResult:
        """Escolhe, em cada nó OR, a ação de menor (custo + h) cujos ramos AND têm todos
        solução; só tenta a próxima ação se algum ramo falhar. É o que um planejador
        contingente/FOND faz para achar uma política forte sem otimizar o pior caso."""
        t0 = time.time()
        root = (None, tuple([0] * len(ITEMS)), dom0)
        val: Dict = {}
        best_act: Dict = {}
        depth: Dict = {}                 # estados no caminho atual -> profundidade
        self._exp = 0
        self._gen = 0
        NOCYC = 1 << 60

        def solve(s):
            """Devolve (custo, low): low é a menor profundidade de um ancestral no caminho
            atingido por um ciclo dentro desta subárvore. Uma falha só é memorizada quando
            não depende de ancestrais (low >= profundidade de s), como no Tarjan."""
            if s[1][IIDX[goal]] > 0:
                return 0, NOCYC
            if s in val:
                return val[s], NOCYC
            if s in depth:
                return INF, depth[s]
            if self.h(*s, goal) == INF:
                return INF, NOCYC
            self._exp += 1
            if self._exp > limit or time.time() - t0 > timeout:
                raise TimeoutError
            d = depth[s] = len(depth)
            acts = self.actions(*s, goal)
            def key(a):
                kids = self.succ(*s, a)
                self._gen += len(kids)
                return a[2] + min(self.h(*k, goal) for k in kids) if kids else INF
            acts.sort(key=key)
            res, low = INF, NOCYC
            for a in acts:
                worst, alow = 0, NOCYC
                for k in self.succ(*s, a):
                    v, l = solve(k)
                    alow = min(alow, l)
                    worst = max(worst, v)
                    if worst == INF:
                        break
                if worst < INF:
                    res = a[2] + worst
                    best_act[s] = a
                    break
                low = min(low, alow)
            del depth[s]
            if res < INF:
                val[s] = res
                return res, NOCYC
            if low >= d:
                val[s] = INF                 # falha genuína: não depende do caminho
                return INF, NOCYC
            return INF, low

        if self.h(*root, goal) == INF:
            return CPlanResult(False, INF, 0, time.time() - t0, generated=self._gen, states=len(val))
        try:
            v = solve(root)[0]
        except TimeoutError:
            return CPlanResult(None, INF, self._exp, time.time() - t0, generated=self._gen, states=len(val))
        if v == INF:
            return CPlanResult(False, INF, self._exp, time.time() - t0, generated=self._gen, states=len(val))
        seen, stack = set(), [root]
        while stack:
            s = stack.pop()
            if s in seen or s[1][IIDX[goal]] > 0:
                continue
            seen.add(s)
            stack += self.succ(*s, best_act[s])
        return CPlanResult(True, v, self._exp, time.time() - t0, len(seen), best_act, generated=self._gen, states=len(val))

    # ---- executa a política no mundo real
    def execute(self, res: CPlanResult, dom0, goal, content) -> int:
        return self.execute_state(res, dom0, goal, content)[0]

    def execute_state(self, res: CPlanResult, dom0, goal, content, place=None, inv=None):
        """Runs the policy in the real world; returns (steps, final state (place, inv, dom))."""
        inv = tuple(inv) if inv is not None else tuple([0] * len(ITEMS))
        s, steps = (place, inv, dom0), 0
        real = [1 << OPTIONS.index(o) for o in content]
        while s[1][IIDX[goal]] == 0:
            a = res.policy[s]
            steps += a[2]
            kids = self.succ(*s, a)
            if a[0] == "ir":
                vis = self.vis[a[1]]
                kids = [k for k in kids if all(k[2][p] == real[p] for p in vis)]
            assert len(kids) == 1
            s = kids[0]
        return steps, s
