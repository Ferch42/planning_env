"""Conhecimento Π do agente (v1: quadrantes com objetos contáveis).

Para cada quadrante q, Π guarda:
  - o terreno dominante e se há água: V / F / ? (três valores);
  - para cada tipo de objeto, um intervalo [mín, máx] de quantidades possíveis.

Percepção: o agente vê por inteiro o quadrante onde está (terreno, água,
objetos e suas posições) e, dos quadrantes vizinhos, só o terreno e a água.

Regras Υ que o agente conhece (ver world.COUNT_RULES):
  U1  cada quadrante tem exatamente um terreno dominante
  U2  terreno (e água) limitam a faixa de cada tipo de objeto
  U3  o mapa tem pelo menos `min_iron_total` ferros no total
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .world import DOMINANT, OBJECT_TYPES, TERRAIN_NAMES, World, allowed_range

TERR = [TERRAIN_NAMES[t] for t in DOMINANT]
Q = Tuple[int, int]


class Knowledge:
    def __init__(self, world: World, use_rules: bool = True):
        self.world = world
        self.use_rules = use_rules
        self.terrain: Dict[Q, Dict[str, Optional[bool]]] = {
            q: {n: None for n in TERR} for q in world.regions()}
        self.water: Dict[Q, Optional[bool]] = {q: None for q in world.regions()}
        hi = {o: max(allowed_range(t, w, o)[1] for t in TERR for w in (True, False))
              for o in OBJECT_TYPES}
        # sem regras: o agente só sabe que a quantidade é ≥ 0 e ≤ o máximo global
        self.count: Dict[Q, Dict[str, List[int]]] = {
            q: {o: [0, hi[o]] for o in OBJECT_TYPES} for q in world.regions()}
        self.visited: set = set()
        self.objects: Dict[Tuple[int, int], str] = {}   # objetos conhecidos (células)
        self.close()

    # -- percepção ----------------------------------------------------------
    def perceive(self, q: Q) -> None:
        """Agente em q: vê q por inteiro e o terreno/água dos vizinhos."""
        w = self.world
        for x in [q] + w.neighbors_region(q):
            for n in TERR:
                self.terrain[x][n] = w.facts[(n, *x)]
            self.water[x] = w.facts[("agua", *x)]
        if q not in self.visited:
            self.visited.add(q)
            for c in w.region_cells(q):
                if c in w.objects:
                    self.objects[c] = w.objects[c]
            for o in OBJECT_TYPES:
                k = sum(1 for c in w.region_cells(q) if self.objects.get(c) == o)
                self.count[q][o] = [k, k]
        self.close()

    # -- dinâmica conhecida (o próprio agente mexe nos objetos) --------------
    def picked(self, cell, obj):
        q = self.world.region_of(cell)
        self.objects.pop(cell, None)
        self.count[q][obj] = [self.count[q][obj][0] - 1, self.count[q][obj][1] - 1]

    def dropped(self, cell, obj):
        q = self.world.region_of(cell)
        self.objects[cell] = obj
        self.count[q][obj] = [self.count[q][obj][0] + 1, self.count[q][obj][1] + 1]

    # -- regras Υ -----------------------------------------------------------
    def _terrains_possible(self, q) -> List[str]:
        tv = self.terrain[q]
        if any(v is True for v in tv.values()):
            return [n for n, v in tv.items() if v is True]
        return [n for n, v in tv.items() if v is not False]

    def close(self) -> None:
        if not self.use_rules:
            return
        w = self.world
        for q in w.regions():
            # U1
            poss = self._terrains_possible(q)
            if len(poss) == 1:
                for n in TERR:
                    self.terrain[q][n] = (n == poss[0])
            if q in self.visited:
                continue
            # U2: interseção das faixas permitidas pelos terrenos/água possíveis
            waters = [self.water[q]] if self.water[q] is not None else [True, False]
            for o in OBJECT_TYPES:
                rs = [allowed_range(t, wt, o) for t in poss for wt in waters]
                lo, hi = min(r[0] for r in rs), max(r[1] for r in rs)
                cur = self.count[q][o]
                self.count[q][o] = [max(cur[0], lo), min(cur[1], hi)]
        # U3: total mínimo de ferro (os quadrantes visitados já são exatos)
        need = w.params.min_iron_total
        his = {q: self.count[q]["ferro"][1] for q in w.regions()}
        total_hi = sum(his.values())
        for q in w.regions():
            if q in self.visited:
                continue
            lo_needed = need - (total_hi - his[q])
            if lo_needed > self.count[q]["ferro"][0]:
                self.count[q]["ferro"][0] = min(lo_needed, self.count[q]["ferro"][1])

    # -- consultas ----------------------------------------------------------
    def has(self, q: Q, obj: str) -> Optional[bool]:
        lo, hi = self.count[q][obj]
        return True if lo >= 1 else (False if hi == 0 else None)

    def log10_worlds(self) -> float:
        """log10 do número de mundos (contagens por quadrante) compatíveis com Π.

        Conta só as quantidades iniciais por quadrante não visitado; aproxima
        ignorando a restrição global U3.
        """
        total = 0.0
        for q in self.world.regions():
            if q in self.visited:
                continue
            poss = self._terrains_possible(q) if self.use_rules else TERR
            waters = [self.water[q]] if self.water[q] is not None else [True, False]
            n = 0
            for t in poss:
                for wt in waters:
                    prod = 1
                    for o in OBJECT_TYPES:
                        lo, hi = self.count[q][o]
                        if self.use_rules:
                            a, b = allowed_range(t, wt, o)
                            lo, hi = max(lo, a), min(hi, b)
                        prod *= max(0, hi - lo + 1)
                    n += prod
            total += math.log10(max(n, 1))
        return total

    def consistent_with(self, world: World, current: Dict[Q, Dict[str, int]]) -> bool:
        """Π nunca contradiz o mundo: terreno, água e contagens atuais."""
        for q in world.regions():
            for n in TERR:
                v = self.terrain[q][n]
                if v is not None and v != world.facts[(n, *q)]:
                    return False
            if self.water[q] is not None and self.water[q] != world.facts[("agua", *q)]:
                return False
            for o in OBJECT_TYPES:
                lo, hi = self.count[q][o]
                if not lo <= current[q][o] <= hi:
                    return False
        return True
