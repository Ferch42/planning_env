"""Gerador de mundos do domínio Forja.

Um mundo é uma grade (padrão 100×100) dividida em regiões (padrão 10×10 células).
Cada região tem um terreno dominante e fatos simbólicos escondidos (tem ferro?
tem carvão? tem argila? tem água?). O gerador segue regras fixas, que o agente
conhece (as regras Υ, ver knowledge.py); o agente não conhece o mapa sorteado.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# Terrenos das células
CAMPO, FLORESTA, ROCHA, AREIA, AGUA, PONTE = range(6)
TERRAIN_NAMES = ["campo", "floresta", "rocha", "areia", "agua", "ponte"]
DOMINANT = (CAMPO, FLORESTA, ROCHA)          # terrenos possíveis de uma região
PASSABLE = {CAMPO, FLORESTA, ROCHA, AREIA, PONTE}

# Recursos por célula (camada separada do terreno)
NONE_RES = ""
BASE_RESOURCE = {CAMPO: "fibra", FLORESTA: "madeira", ROCHA: "pedra"}


@dataclass
class WorldParams:
    size: int = 100                 # lado da grade
    region: int = 10                # lado de uma região
    p_terrain: Tuple[float, float, float] = (0.45, 0.35, 0.20)  # campo, floresta, rocha
    purity: float = 0.85            # fração de células com o terreno dominante
    smooth_iters: int = 2           # suavização do mapa de regiões
    n_rivers: int = 2
    river_width: int = 1
    p_sand: float = 0.7             # margem de rio vira areia
    p_iron: float = 0.35            # P(ferro | região de rocha)
    p_coal: float = 0.5             # P(carvão | região de rocha)
    p_clay: float = 0.5             # P(argila | região com areia)
    vein_cells: Tuple[int, int] = (3, 6)
    min_rock: int = 4               # mínimo de regiões de rocha
    min_iron: int = 1               # mínimo de regiões com ferro

    @property
    def n_regions_side(self) -> int:
        return self.size // self.region


@dataclass
class World:
    params: WorldParams
    seed: int
    terrain: np.ndarray                    # (size, size) int
    resource: np.ndarray                   # (size, size) object (str)
    region_terrain: np.ndarray             # (R, R) int, dominante
    facts: Dict[Tuple[str, int, int], bool] = field(default_factory=dict)
    start: Tuple[int, int] = (0, 0)        # (linha, coluna)

    # -- utilidades -------------------------------------------------------
    @property
    def size(self) -> int:
        return self.params.size

    def region_of(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        r = self.params.region
        return pos[0] // r, pos[1] // r

    def region_cells(self, reg: Tuple[int, int]):
        r = self.params.region
        i0, j0 = reg[0] * r, reg[1] * r
        return [(i, j) for i in range(i0, i0 + r) for j in range(j0, j0 + r)]

    def regions(self) -> List[Tuple[int, int]]:
        R = self.params.n_regions_side
        return [(a, b) for a in range(R) for b in range(R)]

    def neighbors_region(self, reg):
        R = self.params.n_regions_side
        a, b = reg
        out = []
        for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if 0 <= a + da < R and 0 <= b + db < R:
                out.append((a + da, b + db))
        return out

    def passable(self, pos) -> bool:
        i, j = pos
        return 0 <= i < self.size and 0 <= j < self.size and self.terrain[i, j] in PASSABLE

    def hidden_fact_names(self) -> List[Tuple[str, int, int]]:
        return sorted(self.facts)


# --------------------------------------------------------------------------
def generate(params: WorldParams = WorldParams(), seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    N, R, r = params.size, params.n_regions_side, params.region

    # 1. Terreno dominante por região, com suavização (vizinhança 3×3, maioria)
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
    # garante um mínimo de regiões de rocha (senão não há ferro no mundo)
    while (reg == ROCHA).sum() < params.min_rock:
        a, b = (int(v) for v in rng.integers(R, size=2))
        reg[a, b] = ROCHA

    # 2. Células: dominante com prob. purity, senão um terreno qualquer
    terrain = np.repeat(np.repeat(reg, r, axis=0), r, axis=1).astype(int)
    noise = rng.random((N, N)) > params.purity
    terrain[noise] = rng.choice(DOMINANT, size=int(noise.sum()), p=params.p_terrain)

    # 3. Rios: passeios aleatórios de uma borda à oposta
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
    bank = near & ~water & (rng.random((N, N)) < params.p_sand)
    terrain[bank] = AREIA

    # 5. Recursos base por célula
    resource = np.full((N, N), NONE_RES, dtype=object)
    for t, res in BASE_RESOURCE.items():
        resource[terrain == t] = res

    world = World(params, seed, terrain, resource, reg)

    # 6. Fatos escondidos por região + veios
    lo, hi = params.vein_cells
    rock_regions = [x for x in world.regions() if reg[x] == ROCHA]
    forced_iron = set()
    k = len(rock_regions)
    for idx in rng.permutation(k)[:params.min_iron]:
        forced_iron.add(rock_regions[int(idx)])
    for (a, b) in world.regions():
        cells = world.region_cells((a, b))
        rock = [c for c in cells if terrain[c] == ROCHA]
        sand = [c for c in cells if terrain[c] == AREIA]
        is_rock = reg[a, b] == ROCHA and len(rock) > 0
        iron = bool(is_rock and ((a, b) in forced_iron or rng.random() < params.p_iron))
        coal = bool(is_rock and rng.random() < params.p_coal)
        clay = bool(len(sand) > 0 and rng.random() < params.p_clay)
        world.facts[("ferro", a, b)] = iron
        world.facts[("carvao", a, b)] = coal
        world.facts[("argila", a, b)] = clay
        world.facts[("agua", a, b)] = any(terrain[c] == AGUA for c in cells)
        for t in DOMINANT:
            world.facts[(TERRAIN_NAMES[t], a, b)] = bool(reg[a, b] == t)
        for name, flag in (("ferro", iron), ("carvao", coal)):
            if flag:
                n = int(rng.integers(lo, hi + 1))
                center = rock[int(rng.integers(len(rock)))]
                rock_sorted = sorted(rock, key=lambda c: abs(c[0] - center[0]) + abs(c[1] - center[1]))
                free = [c for c in rock_sorted if resource[c] == "pedra"]
                for c in free[:n]:
                    resource[c] = name
                if not free:   # sem espaço para o veio: o fato passa a ser falso
                    world.facts[(name, a, b)] = False
        if clay:
            for c in sand:
                if rng.random() < 0.6:
                    resource[c] = "argila"
            if not any(resource[c] == "argila" for c in sand):
                resource[sand[0]] = "argila"

    # 7. Posição inicial: célula de campo ou floresta perto do centro
    cand = [(i, j) for i in range(N) for j in range(N)
            if terrain[i, j] in (CAMPO, FLORESTA)]
    cand.sort(key=lambda c: abs(c[0] - N // 2) + abs(c[1] - N // 2))
    world.start = cand[int(rng.integers(min(20, len(cand))))]
    return world
