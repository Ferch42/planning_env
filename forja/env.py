"""Ambiente Forja: os dois níveis do framework.

Nível numérico (x): posição na grade, movimento célula a célula.
Nível simbólico: inventário, estações colocadas, e o conhecimento Π sobre os
fatos escondidos das regiões.

Eventos (a ponte entre os níveis): entrar(r), coletar(recurso), fabricar(receita),
colocar(item). Fora dos eventos, só x muda.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .knowledge import Knowledge
from .recipes import PLACEABLE, RESOURCES, STATIONS, Recipe, RecipeBook
from .world import AGUA, PONTE, World

MOVES = {"N": (-1, 0), "S": (1, 0), "L": (0, 1), "O": (0, -1)}


@dataclass
class Event:
    t: int
    kind: str
    arg: str
    pos: Tuple[int, int]


@dataclass
class ForjaEnv:
    world: World
    view: int = 4                      # raio de visão (Chebyshev)
    use_rules: bool = True
    book: RecipeBook = field(default_factory=RecipeBook)

    def __post_init__(self):
        self.terrain = self.world.terrain.copy()   # pontes alteram o terreno
        self.pos = self.world.start
        self.inv: Counter = Counter()
        self.stations: Dict[Tuple[int, int], str] = {}
        self.kb = Knowledge(self.world, use_rules=self.use_rules)
        self.t = 0
        self.events: List[Event] = []
        self.region = self.world.region_of(self.pos)
        self._emit("entrar", f"{self.region}")
        self.kb.enter_region(self.region)
        self._look()

    # -- observação ---------------------------------------------------------
    def visible_cells(self):
        i, j, v, n = *self.pos, self.view, self.world.size
        return [(a, b) for a in range(max(i - v, 0), min(i + v + 1, n))
                for b in range(max(j - v, 0), min(j + v + 1, n))]

    def _look(self):
        self.kb.observe_cells(self.visible_cells())

    def _emit(self, kind, arg):
        self.events.append(Event(self.t, kind, arg, self.pos))

    # -- ações --------------------------------------------------------------
    def passable(self, p) -> bool:
        n = self.world.size
        return 0 <= p[0] < n and 0 <= p[1] < n and self.terrain[p] != AGUA

    def move(self, d: str) -> bool:
        di, dj = MOVES[d]
        nxt = (self.pos[0] + di, self.pos[1] + dj)
        self.t += 1
        if not self.passable(nxt):
            return False
        self.pos = nxt
        reg = self.world.region_of(nxt)
        if reg != self.region:
            self.region = reg
            self._emit("entrar", f"{reg}")
            self.kb.enter_region(reg)
        self._look()
        return True

    def collect(self) -> Optional[str]:
        """Coleta o recurso da célula atual (recursos não se esgotam)."""
        self.t += 1
        res = self.world.resource[self.pos]
        if not res:
            return None
        tool = RESOURCES[res]
        if tool and self.inv[tool] == 0:
            return None
        self.inv[res] += 1
        self._emit("coletar", res)
        return res

    def near_station(self, name: str) -> bool:
        i, j = self.pos
        return any(self.stations.get((i + a, j + b)) == name
                   for a in (-1, 0, 1) for b in (-1, 0, 1))

    def can_craft(self, r: Recipe) -> bool:
        if r.station and not self.near_station(r.station):
            return False
        return all(self.inv[n] >= k for n, k in r.inputs)

    def craft(self, r: Recipe) -> bool:
        self.t += 1
        if not self.can_craft(r):
            return False
        for n, k in r.inputs:
            self.inv[n] -= k
        self.inv[r.output] += r.qty
        self._emit("fabricar", r.name or r.output)
        return True

    def place(self, item: str, d: Optional[str] = None) -> bool:
        """Coloca estação na célula atual, ou ponte na água vizinha (direção d)."""
        self.t += 1
        if self.inv[item] == 0:
            return False
        if item in STATIONS:
            if self.pos in self.stations:
                return False
            self.stations[self.pos] = item
        elif item in PLACEABLE:
            di, dj = MOVES[d]
            p = (self.pos[0] + di, self.pos[1] + dj)
            n = self.world.size
            if not (0 <= p[0] < n and 0 <= p[1] < n) or self.terrain[p] != AGUA:
                return False
            self.terrain[p] = PONTE
        else:
            return False
        self.inv[item] -= 1
        self._emit("colocar", item)
        return True

    # -- resumo -------------------------------------------------------------
    def stats(self) -> Dict[str, float]:
        return {
            "passos": self.t,
            "eventos": len(self.events),
            "fatos_conhecidos": self.kb.known_count(),
            "fatos_total": len(self.kb.value),
            "celulas_vistas": int(self.kb.seen.sum()),
        }
