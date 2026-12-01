"""Tamanho do problema flat do Forja, medido por busca em largura.

Estado flat (mundo conhecido): (posição, objetos restantes, mãos, estações).
Com o mundo escondido, o problema flat do mundo é este vezes os mundos
possíveis, e o flat do agente troca o mundo pelo conhecimento Π.

Uso:  python -m forja.flat
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from typing import Dict, FrozenSet, Iterable, Optional, Tuple

from .recipes import RESOURCES, STATIONS, RecipeBook, Recipe
from itertools import product

from .world import DOMINANT, OBJECT_TYPES, TERRAIN_NAMES, World, WorldParams, generate, layout

MOVES = ((-1, 0), (1, 0), (0, 1), (0, -1))
State = Tuple[Tuple[int, int], FrozenSet, Tuple, FrozenSet]


def mini_book(outputs: Iterable[str]) -> RecipeBook:
    keep = set(outputs)
    return RecipeBook([r for r in RecipeBook().recipes if (r.name or r.output) in keep or r.output in keep])


def successors(world: World, s: State, book: RecipeBook, capacity: int):
    pos, objs, inv_t, st = s
    inv = Counter(dict(inv_t))
    load = sum(inv.values())
    n = world.size
    for di, dj in MOVES:                                     # mover
        p = (pos[0] + di, pos[1] + dj)
        if 0 <= p[0] < n and 0 <= p[1] < n and world.passable(p):
            yield (p, objs, inv_t, st)
    objmap = dict(objs)
    if pos in objmap and load < capacity:                    # pegar
        o = objmap[pos]
        tool = RESOURCES.get(o)
        if not tool or inv[tool] > 0:
            inv2 = inv.copy(); inv2[o] += 1
            yield (pos, frozenset((c, t) for c, t in objs if c != pos), _norm(inv2), st)
    near = {name for (c, name) in st if abs(c[0] - pos[0]) <= 1 and abs(c[1] - pos[1]) <= 1}
    for r in book.recipes:                                   # fabricar
        if r.station and r.station not in near:
            continue
        if any(inv[a] < k for a, k in r.inputs):
            continue
        if load - sum(k for _, k in r.inputs) + r.qty > capacity:
            continue
        inv2 = inv.copy()
        for a, k in r.inputs:
            inv2[a] -= k
        inv2[r.output] += r.qty
        yield (pos, objs, _norm(inv2), st)
    for name in STATIONS:                                    # colocar estação
        if inv[name] > 0 and all(c != pos for c, _ in st):
            inv2 = inv.copy(); inv2[name] -= 1
            yield (pos, objs, _norm(inv2), st | {(pos, name)})


def _norm(inv: Counter) -> Tuple:
    return tuple(sorted((k, v) for k, v in inv.items() if v > 0))


def reachable(world: World, book: RecipeBook, capacity: int, limit: int = 2_000_000,
              goal: Optional[str] = None) -> Dict:
    s0: State = (world.start, frozenset(world.objects.items()), (), frozenset())
    seen = {s0}
    q = deque([(s0, 0)])
    goal_depth = None
    t0 = time.time()
    while q:
        s, d = q.popleft()
        if goal and goal_depth is None and dict(s[2]).get(goal, 0) > 0:
            goal_depth = d
        for s2 in successors(world, s, book, capacity):
            if s2 not in seen:
                seen.add(s2)
                if len(seen) > limit:
                    return {"estados": f"> {limit:,}", "completo": False,
                            "meta_em": goal_depth, "seg": round(time.time() - t0, 1)}
                q.append((s2, d + 1))
    return {"estados": len(seen), "completo": True, "meta_em": goal_depth,
            "seg": round(time.time() - t0, 1)}


def log10_worlds(world: World) -> float:
    """log10 dos mundos possíveis a priori (terreno e quantidades por quadrante)."""
    total = 0.0
    for q in world.regions():
        water = world.facts[("agua", *q)]
        n = 0
        for t in DOMINANT:
            prod = 1
            for o in world.params.object_types:
                lo, hi = world.allowed(TERRAIN_NAMES[t], water, o)
                prod *= hi - lo + 1
            n += prod
        total += math.log10(n)
    return total


def possible_layouts(params: WorldParams, q, world: World):
    """Conteúdos possíveis de um quadrante não visitado (Υ, sem olhar vizinhos)."""
    outs = {}
    for t in DOMINANT:
        for water in (False,):          # configurações pequenas não têm rios
            rngs = [range(world.allowed(TERRAIN_NAMES[t], water, o)[0],
                          world.allowed(TERRAIN_NAMES[t], water, o)[1] + 1) for o in OBJECT_TYPES]
            for combo in product(*rngs):
                lay = layout(params, q, dict(zip(OBJECT_TYPES, combo)))
                outs[frozenset(lay.items())] = lay
    return list(outs.values())


def agent_reachable(world: World, book: RecipeBook, capacity: int, limit: int = 2_000_000,
                    goal: Optional[str] = None) -> Dict:
    """Flat do agente: FOND sobre (posição, mãos, estações, objetos conhecidos, visitados).

    Entrar num quadrante novo é não determinístico: um sucessor por conteúdo
    possível (o oneof). Percepção simplificada: só o quadrante onde se entra.
    """
    params = world.params
    lays = {q: possible_layouts(params, q, world) for q in world.regions()}
    q0 = world.region_of(world.start)
    starts = [(world.start, frozenset(l.items()), (), frozenset(), frozenset([q0])) for l in lays[q0]]
    seen = set(starts)
    dq = deque(starts)
    branch_points = 0
    t0 = time.time()
    while dq:
        pos, objs, inv_t, st, vis = dq.popleft()
        for (p2, objs2, inv2, st2) in successors(world, (pos, objs, inv_t, st), book, capacity):
            q = world.region_of(p2)
            if q in vis:
                outs = [(p2, objs2, inv2, st2, vis)]
            else:
                branch_points += 1
                outs = [(p2, objs2 | frozenset(l.items()), inv2, st2, vis | {q}) for l in lays[q]]
            for s2 in outs:
                if s2 not in seen:
                    seen.add(s2)
                    if len(seen) > limit:
                        return {"estados": f"> {limit:,}", "completo": False,
                                "seg": round(time.time() - t0, 1), "iniciais": len(starts)}
                    dq.append(s2)
    return {"estados": len(seen), "completo": True, "seg": round(time.time() - t0, 1),
            "iniciais": len(starts)}


def _p(size, region, types, mx):
    return WorldParams(size=size, region=region, n_rivers=0, min_rock=1, min_iron_total=0,
                       object_types=types, max_count=mx, fixed_slots=True)


MW, MWP = ("madeira", "pedra"), ("madeira", "pedra", "ferro")
CONFIGS = {
    # nome: (parâmetros, capacidade, receitas, meta)
    "P0 6×6 / 2×2": (_p(6, 3, MW, 2), 4, ["tabua", "bancada"], "bancada"),
    "P1 8×8 / 2×2": (_p(8, 4, MW, 2), 6, ["tabua", "bancada", "picareta"], "picareta"),
    "P2 8×8 / 2×2 +ferro": (_p(8, 4, MWP, 2), 6, ["tabua", "bancada", "picareta"], "picareta"),
    "P3 10×10 / 2×2": (_p(10, 5, MWP, 2), 6, ["tabua", "bancada", "picareta"], "picareta"),
    "P4 12×12 / 3×3": (_p(12, 4, MWP, 2), 6, ["tabua", "bancada", "picareta"], "picareta"),
}


def main(limit=3_000_000):
    for name, (params, cap, outs, goal) in CONFIGS.items():
        book = mini_book(outs)
        w = generate(params, seed=0)
        r = reachable(w, book, cap, goal=goal, limit=limit)
        a = agent_reachable(w, book, cap, goal=goal, limit=limit)
        print(f"{name}: {len(w.objects)} objetos (semente 0), carga {cap}, "
              f"{len(book.recipes)} receitas, meta {goal}; mundos a priori 10^{log10_worlds(w):.1f}")
        print(f"   flat, mundo conhecido : {r['estados']} estados ({r['seg']} s), meta a {r['meta_em']} passos")
        print(f"   flat do agente (FOND) : {a['estados']} estados ({a['seg']} s), {a['iniciais']} estados iniciais")


if __name__ == "__main__":
    main()
