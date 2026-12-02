"""Ambiente aberto Env = (CS, X, A, TS, TX, Φ) do domínio Forja-base."""
from __future__ import annotations

from typing import Optional, Tuple

from .domain import (ITEMS, MOVES, Op, Params, World, build_operators, carga, inventory_props,
                     move, point_props, points, qtd, start)

Theory = Tuple[frozenset, frozenset]


def applicable_complete(op: Op, c: set) -> bool:
    return op.pre_pos <= c and not (op.pre_neg & c)


class Env:
    def __init__(self, world: World, ops=None):
        self.world = world
        self.params: Params = world.params
        self.ops = ops if ops is not None else build_operators(self.params)
        self.pts = points(self.params)
        self.reset()

    def reset(self):
        self.c = self.world.true_props()
        self.x = start(self.params)
        return self.x, self.observe()

    # Φ(c, x) ⊆ c: conteúdo dos pontos dentro do raio + carga inteira
    def observe(self) -> Theory:
        r = self.params.radius
        props = []
        for p, pos in enumerate(self.pts):
            if max(abs(pos[0] - self.x[0]), abs(pos[1] - self.x[1])) <= r:
                props += point_props(p)
        props += inventory_props(self.params)
        pos = frozenset(q for q in props if q in self.c)
        neg = frozenset(q for q in props if q not in self.c)
        return pos, neg

    def step(self, a: str) -> Tuple[Tuple[int, int], Theory, Optional[Op]]:
        """x' = TX(x, a); c' = TS(c, x, a) = δΓ(c, ωe) se (x, a) é um evento com ω aplicável."""
        fired = None
        if a in MOVES:
            self.x = move(self.params, self.x, a)
        else:
            for op in self.ops.get((self.x, a), ()):
                if applicable_complete(op, self.c):
                    self.c = (self.c - op.eff_neg) | op.eff_pos
                    fired = op
                    break
        return self.x, self.observe(), fired

    def deliver(self, item: str) -> None:
        """Entrega do item da meta (fronteira entre metas): retira uma unidade da carga."""
        k = next(k for k in range(1, self.params.capacity + 1) if qtd(item, k) in self.c)
        L = next(L for L in range(self.params.capacity + 1) if carga(L) in self.c)
        self.c = (self.c - {qtd(item, k), carga(L)}) | {qtd(item, k - 1), carga(L - 1)}

    def inventory(self):
        return {i: k for (_, i, k) in (q for q in self.c if q[0] == "qtd") if k > 0}
