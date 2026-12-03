"""Busca de planos sobre (x, Π).

Hierárquica (proposta da qualificação, seção 5.2.3): os nós são (x, Π) e cada
expansão é um evento (xe, ae, x'e, ωe) com ωe aplicável a Π. O trecho até xe vem
da "rotina de construção de operador": uma BFS no grafo de transições conhecidas
H (só movimentos; movimentos nunca disparam eventos neste domínio).

Achatada: os mesmos nós (x, Π), expandidos ação primitiva por ação primitiva.

Diferença em relação à qualificação: em vez de BFS pelo número de eventos, usamos
custo uniforme (Dijkstra) pelo número de passos, nas duas buscas. As duas devolvem
planos de custo mínimo em passos, dado o conhecimento Π e o grafo H.
"""
from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

from .domain import ITEMS, Op, Pos, qtd

Theory = Tuple[frozenset, frozenset]
Graph = Dict[Pos, Dict[str, Pos]]            # H: x -> {a: x'}


def applicable(op: Op, pi: Theory) -> bool:
    return op.pre_pos <= pi[0] and op.pre_neg <= pi[1]


def apply_op(op: Op, pi: Theory) -> Theory:
    """δΓ(Π, ω): Π+ = (Π+ − eff−) ∪ eff+;  Π− = (Π− − eff+) ∪ eff−."""
    return ((pi[0] - op.eff_neg) | op.eff_pos, (pi[1] - op.eff_pos) | op.eff_neg)


def goal_item(item: str, capacity: int) -> Callable[[Theory], bool]:
    """Meta: o agente sabe que carrega ao menos uma unidade do item."""
    targets = frozenset(qtd(item, k) for k in range(1, capacity + 1))
    return lambda pi: bool(pi[0] & targets)


def bfs_paths(graph: Graph, src: Pos) -> Dict[Pos, Tuple[Pos, str]]:
    """Árvore de BFS em H a partir de src: destino -> (antecessor, ação)."""
    parent: Dict[Pos, Tuple[Pos, str]] = {src: (None, None)}
    q = deque([src])
    while q:
        u = q.popleft()
        for a, v in graph.get(u, {}).items():
            if v not in parent:
                parent[v] = (u, a)
                q.append(v)
    return parent


def path_to(parent, dst) -> List[str]:
    acts = []
    while parent[dst][0] is not None:
        u, a = parent[dst]
        acts.append(a)
        dst = u
    return acts[::-1]


@dataclass
class Result:
    actions: Optional[List[str]]
    cost: Optional[int]
    expanded: int
    generated: int
    seconds: float
    complete: bool = True
    final_pi: Optional[Tuple[frozenset, frozenset]] = None   # Π of the goal node (holds the assumptions, if any)


def _key(x, pi):
    return (x, pi[0], pi[1])


class EventIndex:
    """Índice dos operadores aterrados para achar rápido o aplicável.

    Para cada transição de evento (xe, ae), os operadores são agrupados pelos itens
    de carga que aparecem na pré-condição; dentro do grupo, a chave é a quantidade
    de cada um desses itens e a carga total. Só acelera o teste Γpre ⊆ Π: o
    operador devolvido ainda é conferido por applicable().
    """

    def __init__(self, ops: Dict[Tuple[Pos, str], List[Op]]):
        self.at: Dict[Pos, List[Tuple[str, list]]] = {}
        for (xe, ae), lst in ops.items():
            groups: Dict[tuple, Dict[tuple, List[Op]]] = {}
            for op in lst:
                inv = sorted((q[1], q[2]) for q in op.pre_pos if q[0] == "qty")
                L = next(q[1] for q in op.pre_pos if q[0] == "load")
                sig = tuple(i for i, _ in inv)
                groups.setdefault(sig, {}).setdefault(tuple(k for _, k in inv) + (L,), []).append(op)
            self.at.setdefault(xe, []).append((ae, list(groups.items())))

    @staticmethod
    def inventory(pi: Theory):
        kd, L = {}, None
        for q in pi[0]:
            if q[0] == "qty":
                kd[q[1]] = q[2]
            elif q[0] == "load":
                L = q[1]
        return kd, L

    def applicable_at(self, xe: Pos, pi: Theory, kd, L):
        for ae, groups in self.at.get(xe, ()):
            for sig, table in groups:
                key = tuple(kd.get(i) for i in sig) + (L,)
                for op in table.get(key, ()):
                    if applicable(op, pi):
                        yield ae, op


_INDEX_CACHE: Dict[int, EventIndex] = {}


def event_index(ops) -> EventIndex:
    idx = _INDEX_CACHE.get(id(ops))
    if idx is None:
        idx = _INDEX_CACHE[id(ops)] = EventIndex(ops)
    return idx


def search(x0: Pos, pi0: Theory, goal: Callable[[Theory], bool], ops: Dict[Tuple[Pos, str], List[Op]],
           graph: Graph, mode: str = "hier", limit: int = 2_000_000,
           bfs_cache: Optional[Dict[Pos, dict]] = None, assume: bool = False) -> Result:
    """bfs_cache: árvores de BFS em H por origem; pode ser reaproveitado entre
    chamadas enquanto H não muda (TX não depende de c).

    assume=True gives the K-replanner of Bonet & Geffner (2011) on this domain: at a
    collection point whose content Π does not know, the search may *assume* any
    resource t with has(p, t) ∉ Π− (zero cost). The assumption enters the search
    state (has(p, t) in Π+, the other options of p in Π−), so one point gets a single
    content along a plan. The plan is optimistic; the agent checks the assumptions
    while executing and replans when an observation contradicts one."""
    t0 = time.time()
    tie = itertools.count()
    index = event_index(ops)
    positions = list(index.at)
    if bfs_cache is None:
        bfs_cache = {}

    assumable = {}
    if assume:
        from .domain import OPTIONS, RESOURCES, option_prop
        for (xe, ae), lst in ops.items():
            for op in lst:
                if op.name.startswith("collect("):
                    p = int(op.name[8:op.name.index(",")])
                    assumable[xe] = (p, [option_prop(p, o) for o in OPTIONS],
                                     [option_prop(p, t) for t in RESOURCES])
                    break

    def assumptions(xe, pi):
        """Optimistic versions of Π at point xe, one per resource still possible there."""
        p, opts, res = assumable[xe]
        if any(o in pi[0] for o in opts):
            return []
        out = []
        for q in res:
            if q not in pi[1]:
                out.append((pi[0] | {q}, pi[1] | frozenset(o for o in opts if o != q)))
        return out

    start = (x0, pi0)
    best = {_key(*start): 0}
    back = {_key(*start): None}
    heap = [(0, next(tie), start)]
    expanded = generated = 0

    def push(node, cost, prev_key, acts):
        nonlocal generated
        k = _key(*node)
        if cost < best.get(k, 1 << 60):
            best[k] = cost
            back[k] = (prev_key, acts)
            heapq.heappush(heap, (cost, next(tie), node))
            generated += 1

    while heap:
        cost, _, (x, pi) = heapq.heappop(heap)
        k = _key(x, pi)
        if cost > best[k]:
            continue
        if goal(pi):
            acts = []
            while back[k] is not None:
                k, a = back[k]
                acts = a + acts
            return Result(acts, cost, expanded, generated, time.time() - t0, final_pi=pi)
        expanded += 1
        if generated > limit:
            return Result(None, None, expanded, generated, time.time() - t0, complete=False)

        kd, L = EventIndex.inventory(pi)
        if mode == "hier":
            if x not in bfs_cache:
                bfs_cache[x] = bfs_paths(graph, x)
            parent = bfs_cache[x]
            for xe in positions:
                if xe not in parent:
                    continue
                route = None
                for ae, op in index.applicable_at(xe, pi, kd, L):
                    if route is None:
                        route = path_to(parent, xe)
                    push((xe, apply_op(op, pi)), cost + len(route) + 1, k, route + [ae])
                if assume and xe in assumable:
                    for pa in assumptions(xe, pi):
                        for ae, op in index.applicable_at(xe, pa, kd, L):
                            if route is None:
                                route = path_to(parent, xe)
                            push((xe, apply_op(op, pa)), cost + len(route) + 1, k, route + [ae])
        else:  # achatada
            for a, x2 in graph.get(x, {}).items():
                push((x2, pi), cost + 1, k, [a])
            for ae, op in index.applicable_at(x, pi, kd, L):
                push((x, apply_op(op, pi)), cost + 1, k, [ae])
    return Result(None, None, expanded, generated, time.time() - t0)
