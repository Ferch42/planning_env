"""Gerador de mundos do domínio Forja (v1: quadrantes com objetos).

O mapa (padrão 100×100) é dividido em quadrantes (padrão 20×20 células → 5×5
quadrantes). Cada quadrante tem um terreno dominante e uma quantidade
escondida de objetos de cada tipo, espalhados em células. O gerador segue a
tabela de regras Υ abaixo, que o agente conhece. O agente não conhece o mapa.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# Terrenos das células
CAMPO, FLORESTA, ROCHA, AREIA, AGUA, PONTE = range(6)
TERRAIN_NAMES = ["campo", "floresta", "rocha", "areia", "agua", "ponte"]
DOMINANT = (CAMPO, FLORESTA, ROCHA)          # terrenos possíveis de um quadrante
PASSABLE = {CAMPO, FLORESTA, ROCHA, AREIA, PONTE}

OBJECT_TYPES = ("madeira", "fibra", "pedra", "argila", "carvao", "ferro")

# Regras Υ: faixa [mín, máx] de cada tipo de objeto por terreno dominante.
# Argila depende de água no quadrante (linha "agua"), não do terreno.
COUNT_RULES: Dict[str, Dict[str, Tuple[int, int]]] = {
    "campo":    {"madeira": (0, 2), "fibra": (3, 6), "pedra": (0, 2),
                 "carvao": (0, 0), "ferro": (0, 0)},
    "floresta": {"madeira": (4, 8), "fibra": (0, 3), "pedra": (0, 1),
                 "carvao": (0, 0), "ferro": (0, 0)},
    "rocha":    {"madeira": (0, 1), "fibra": (0, 0), "pedra": (4, 8),
                 "carvao": (0, 3), "ferro": (0, 3)},
}
CLAY_RULE = {True: (1, 4), False: (0, 0)}    # argila | tem água?


@dataclass
class WorldParams:
    size: int = 100                 # lado da grade
    region: int = 20                # lado de um quadrante
    p_terrain: Tuple[float, float, float] = (0.4, 0.35, 0.25)  # campo, floresta, rocha
    purity: float = 0.85
    smooth_iters: int = 1
    n_rivers: int = 2
    river_width: int = 1
    p_sand: float = 0.7
    min_rock: int = 3               # mínimo de quadrantes de rocha
    min_iron_total: int = 3         # mínimo de ferro no mapa inteiro
    object_types: Tuple[str, ...] = ("madeira", "fibra", "pedra", "argila", "carvao", "ferro")
    max_count: int = 99             # teto das quantidades por tipo e quadrante
    fixed_slots: bool = False       # posições dos objetos fixas (dadas as quantidades)

    @property
    def n_regions_side(self) -> int:
        return self.size // self.region


@dataclass
class World:
    params: WorldParams
    seed: int
    terrain: np.ndarray                         # (size, size) int
    region_terrain: np.ndarray                  # (R, R) int
    objects: Dict[Tuple[int, int], str] = field(default_factory=dict)  # célula → tipo
    facts: Dict[Tuple, object] = field(default_factory=dict)
    start: Tuple[int, int] = (0, 0)

    @property
    def size(self) -> int:
        return self.params.size

    def region_of(self, pos):
        r = self.params.region
        return pos[0] // r, pos[1] // r

    def region_cells(self, reg):
        r = self.params.region
        i0, j0 = reg[0] * r, reg[1] * r
        return [(i, j) for i in range(i0, i0 + r) for j in range(j0, j0 + r)]

    def regions(self):
        R = self.params.n_regions_side
        return [(a, b) for a in range(R) for b in range(R)]

    def neighbors_region(self, reg):
        R = self.params.n_regions_side
        a, b = reg
        return [(a + da, b + db) for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= a + da < R and 0 <= b + db < R]

    def passable(self, pos) -> bool:
        i, j = pos
        return 0 <= i < self.size and 0 <= j < self.size and self.terrain[i, j] in PASSABLE

    def counts(self, reg) -> Dict[str, int]:
        return {t: self.facts[("qtd", t, *reg)] for t in OBJECT_TYPES}

    def allowed(self, terrain_name: str, has_water: bool, obj: str) -> Tuple[int, int]:
        """Υ com os parâmetros desta família de mundos (tipos ativos, teto)."""
        if obj not in self.params.object_types:
            return (0, 0)
        lo, hi = allowed_range(terrain_name, has_water, obj)
        m = self.params.max_count
        return (min(lo, m), min(hi, m))

    def terrain_name(self, reg) -> str:
        return TERRAIN_NAMES[int(self.region_terrain[reg])]


def fixed_start(params: WorldParams) -> Tuple[int, int]:
    return (params.size // 2, params.size // 2)


def slot_order(params: WorldParams, q) -> List[Tuple[int, int]]:
    """Ordem fixa (independente da semente) das células de um quadrante."""
    r, R = params.region, params.n_regions_side
    cells = [(i, j) for i in range(q[0] * r, q[0] * r + r) for j in range(q[1] * r, q[1] * r + r)
             if (i, j) != fixed_start(params)]
    perm = np.random.default_rng(10_000 + q[0] * R + q[1]).permutation(len(cells))
    return [cells[int(k)] for k in perm]


def layout(params: WorldParams, q, counts: Dict[str, int]) -> Dict[Tuple[int, int], str]:
    """Posições dos objetos de um quadrante quando `fixed_slots` está ligado."""
    order, out, k = slot_order(params, q), {}, 0
    for obj in OBJECT_TYPES:
        for _ in range(counts.get(obj, 0)):
            out[order[k]] = obj
            k += 1
    return out


def allowed_range(terrain_name: str, has_water: bool, obj: str) -> Tuple[int, int]:
    """Υ: faixa possível da quantidade de `obj` num quadrante."""
    if obj == "argila":
        return CLAY_RULE[has_water]
    return COUNT_RULES[terrain_name][obj]


# --------------------------------------------------------------------------
def generate(params: WorldParams = WorldParams(), seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    N, R, r = params.size, params.n_regions_side, params.region

    # 1. Terreno dominante por quadrante, com suavização
    reg = rng.choice(DOMINANT, size=(R, R), p=params.p_terrain)
    for _ in range(params.smooth_iters):
        new = reg.copy()
        for a in range(R):
            for b in range(R):
                win = reg[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2].ravel()
                vals, cnt = np.unique(win, return_counts=True)
                top = vals[cnt == cnt.max()]
                if reg[a, b] not in top:
                    new[a, b] = rng.choice(top)
        reg = new
    while (reg == ROCHA).sum() < params.min_rock:
        a, b = (int(v) for v in rng.integers(R, size=2))
        reg[a, b] = ROCHA

    # 2. Células
    terrain = np.repeat(np.repeat(reg, r, axis=0), r, axis=1).astype(int)
    noise = rng.random((N, N)) > params.purity
    terrain[noise] = rng.choice(DOMINANT, size=int(noise.sum()), p=params.p_terrain)

    # 3. Rios
    for k in range(params.n_rivers):
        vertical = (k % 2 == 0)
        pos = int(rng.integers(N // 5, 4 * N // 5))
        for t in range(N):
            for w in range(params.river_width):
                c = min(max(pos + w, 0), N - 1)
                if vertical:
                    terrain[t, c] = AGUA
                else:
                    terrain[c, t] = AGUA
            pos += int(rng.choice([-1, 0, 0, 1]))
            pos = min(max(pos, 1), N - 2)

    # 4. Margens de areia
    water = terrain == AGUA
    near = np.zeros_like(water)
    near[1:, :] |= water[:-1, :]; near[:-1, :] |= water[1:, :]
    near[:, 1:] |= water[:, :-1]; near[:, :-1] |= water[:, 1:]
    terrain[near & ~water & (rng.random((N, N)) < params.p_sand)] = AREIA

    world = World(params, seed, terrain, reg)

    # 5. Fatos escondidos e objetos, seguindo Υ
    for q in world.regions():
        cells = world.region_cells(q)
        tname = TERRAIN_NAMES[int(reg[q])]
        has_water = any(terrain[c] == AGUA for c in cells)
        for t in DOMINANT:
            world.facts[(TERRAIN_NAMES[t], *q)] = bool(reg[q] == t)
        world.facts[("agua", *q)] = has_water
        free = [c for c in cells if terrain[c] in PASSABLE]
        rng.shuffle(free)
        sand = [c for c in free if terrain[c] == AREIA]
        for obj in OBJECT_TYPES:
            lo, hi = world.allowed(tname, has_water, obj)
            n = int(rng.integers(lo, hi + 1))
            pool = sand if obj == "argila" and sand else free
            placed = 0
            for c in pool:
                if placed == n:
                    break
                if c not in world.objects:
                    world.objects[c] = obj
                    placed += 1
            world.facts[("qtd", obj, *q)] = placed

    # 6. Garante ferro suficiente para os itens de metal
    rock_q = [q for q in world.regions() if reg[q] == ROCHA]
    while sum(world.facts[("qtd", "ferro", *q)] for q in world.regions()) < params.min_iron_total:
        q = rock_q[int(rng.integers(len(rock_q)))]
        if world.facts[("qtd", "ferro", *q)] >= world.allowed("rocha", False, "ferro")[1]:
            continue
        free = [c for c in world.region_cells(q) if terrain[c] in PASSABLE and c not in world.objects]
        if not free:
            continue
        world.objects[free[int(rng.integers(len(free)))]] = "ferro"
        world.facts[("qtd", "ferro", *q)] += 1

    if params.fixed_slots:
        assert params.n_rivers == 0, "fixed_slots exige mapa sem rios"
        world.objects = {}
        for q in world.regions():
            world.objects.update(layout(params, q, {o: world.facts[("qtd", o, *q)] for o in OBJECT_TYPES}))
        world.start = fixed_start(params)
        return world

    # 7. Início perto do centro, em campo ou floresta
    cand = [(i, j) for i in range(N) for j in range(N)
            if terrain[i, j] in (CAMPO, FLORESTA) and (i, j) not in world.objects]
    cand.sort(key=lambda c: abs(c[0] - N // 2) + abs(c[1] - N // 2))
    world.start = cand[int(rng.integers(min(20, len(cand))))]
    return world
