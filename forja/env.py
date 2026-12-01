"""Ambiente Forja (v1): dois níveis, quadrantes, objetos e carga limitada.

Nível numérico (x): posição na grade, movimento célula a célula.
Nível simbólico: objetos nos quadrantes (contáveis, se esgotam), o que o agente
segura (no máximo `capacity` unidades), estações colocadas e o conhecimento Π.

Eventos (a ponte entre os níveis): entrar(q), pegar(objeto), largar(objeto),
fabricar(receita), colocar(item). Fora dos eventos, só x muda.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .knowledge import Knowledge
from .recipes import PLACEABLE, RESOURCES, STATIONS, Recipe, RecipeBook
from .world import AGUA, OBJECT_TYPES, PONTE, World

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
    capacity: int = 6                  # unidades que o agente consegue segurar
    use_rules: bool = True
    book: RecipeBook = field(default_factory=RecipeBook)

    def __post_init__(self):
        self.terrain = self.world.terrain.copy()          # pontes alteram o terreno
        self.objects: Dict[Tuple[int, int], str] = dict(self.world.objects)
        self.pos = self.world.start
        self.hold: Counter = Counter()
        self.stations: Dict[Tuple[int, int], str] = {}
        self.kb = Knowledge(self.world, use_rules=self.use_rules)
        self.t = 0
        self.events: List[Event] = []
        self.region = self.world.region_of(self.pos)
        self._emit("entrar", str(self.region))
        self.kb.perceive(self.region)

    def _emit(self, kind, arg):
        self.events.append(Event(self.t, kind, arg, self.pos))

    @property
    def load(self) -> int:
        return sum(self.hold.values())

    # -- movimento (nível numérico) ------------------------------------------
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
        q = self.world.region_of(nxt)
        if q != self.region:
            self.region = q
            self._emit("entrar", str(q))
            self.kb.perceive(q)
        return True

    # -- objetos (nível simbólico) -------------------------------------------
    def pick(self) -> Optional[str]:
        """Pega o objeto da célula atual, se couber e se houver a ferramenta."""
        self.t += 1
        obj = self.objects.get(self.pos)
        if obj is None or self.load >= self.capacity:
            return None
        tool = RESOURCES.get(obj)
        if tool and self.hold[tool] == 0:
            return None
        del self.objects[self.pos]
        self.hold[obj] += 1
        self.kb.picked(self.pos, obj)
        self._emit("pegar", obj)
        return obj

    def drop(self, obj: str) -> bool:
        """Larga um objeto na célula atual (vira objeto do quadrante)."""
        self.t += 1
        if self.hold[obj] == 0 or self.pos in self.objects or obj not in OBJECT_TYPES:
            return False
        self.hold[obj] -= 1
        self.objects[self.pos] = obj
        self.kb.dropped(self.pos, obj)
        self._emit("largar", obj)
        return True

    def near_station(self, name: str) -> bool:
        i, j = self.pos
        return any(self.stations.get((i + a, j + b)) == name
                   for a in (-1, 0, 1) for b in (-1, 0, 1))

    def can_craft(self, r: Recipe) -> bool:
        if r.station and not self.near_station(r.station):
            return False
        if not all(self.hold[n] >= k for n, k in r.inputs):
            return False
        used = sum(k for _, k in r.inputs)
        return self.load - used + r.qty <= self.capacity

    def craft(self, r: Recipe) -> bool:
        self.t += 1
        if not self.can_craft(r):
            return False
        for n, k in r.inputs:
            self.hold[n] -= k
        self.hold[r.output] += r.qty
        self._emit("fabricar", r.name or r.output)
        return True

    def place(self, item: str, d: Optional[str] = None) -> bool:
        """Coloca estação na célula atual, ou ponte na água vizinha (direção d)."""
        self.t += 1
        if self.hold[item] == 0:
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
        self.hold[item] -= 1
        self._emit("colocar", item)
        return True

    # -- resumo -------------------------------------------------------------
    def current_counts(self):
        c = {q: {o: 0 for o in OBJECT_TYPES} for q in self.world.regions()}
        for cell, o in self.objects.items():
            c[self.world.region_of(cell)][o] += 1
        return c

    def stats(self) -> Dict[str, float]:
        return {
            "passos": self.t,
            "eventos": len(self.events),
            "quadrantes_visitados": len(self.kb.visited),
            "log10_mundos": round(self.kb.log10_worlds(), 1),
            "carga": self.load,
        }
