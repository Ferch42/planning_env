"""Forja: the environment, the simulator and the interface the planners use.

World
  Grid n x n (4-connected, no obstacles), the agent starts at (0,0), the workshop is at the centre.
  N collection points at fixed cells (4 per 6x6 region). Each point holds one resource or nothing,
  drawn uniformly; the content never changes and a point never runs out.
  The agent carries at most `capacity` items in total.
  Actions (all deterministic, cost 1): the moves N S E W; collect (on a point: +1 of its resource);
  craft:<recipe> and discard:<item> (at the workshop).
  Observation after every step: the content of every point within Chebyshev distance `radius`,
  and the inventory.
  Goal: hold one unit of a goal item; it is then delivered (removed) and the next goal starts.

Recipe book (two levels, several build paths per goal):
  plank <- wood      rope <- fiber      ingot <- iron
  ladder        <- 2 plank | 2 rope | plank + rope
  stone_pickaxe <- stone + plank | stone + rope
  iron_pickaxe  <- ingot + plank | ingot + rope
  furnace       <- 2 stone | 2 ingot
  lantern       <- ingot + rope | stone + rope

Compact state (the same encoding for every planner)
  cell  int, i * n + j
  inv   int, 3 bits per item (count of ITEMS[k] in bits 3k..3k+2)
  dom   int, 5 bits per point: bit c of point p is set while content CONTENTS[c] is still possible
        there. Knowing has(p,t) = only bit t set; knowing not has(p,t) = bit t cleared. This is the
        K-literal knowledge of the paper; "exactly one content per point" holds by construction.
"""
from __future__ import annotations

import itertools
import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

INF = float("inf")

# ---------------------------------------------------------------------------- items and recipes
RESOURCES = ("wood", "stone", "iron", "fiber")
INTERMEDIATES = ("plank", "rope", "ingot")
GOALS = ("ladder", "stone_pickaxe", "iron_pickaxe", "furnace", "lantern")
ITEMS = RESOURCES + INTERMEDIATES + GOALS
IDX = {i: k for k, i in enumerate(ITEMS)}
CONTENTS = RESOURCES + (None,)                 # possible content of a point; None = empty
NC = len(CONTENTS)
FULL_POINT = (1 << NC) - 1
MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


@dataclass(frozen=True)
class Recipe:
    name: str
    output: str
    inputs: Tuple[Tuple[str, int], ...]


RECIPES = (
    Recipe("plank", "plank", (("wood", 1),)),
    Recipe("rope", "rope", (("fiber", 1),)),
    Recipe("ingot", "ingot", (("iron", 1),)),
    Recipe("ladder_plank", "ladder", (("plank", 2),)),
    Recipe("ladder_rope", "ladder", (("rope", 2),)),
    Recipe("ladder_mixed", "ladder", (("plank", 1), ("rope", 1))),
    Recipe("stone_pickaxe_plank", "stone_pickaxe", (("stone", 1), ("plank", 1))),
    Recipe("stone_pickaxe_rope", "stone_pickaxe", (("stone", 1), ("rope", 1))),
    Recipe("iron_pickaxe_plank", "iron_pickaxe", (("ingot", 1), ("plank", 1))),
    Recipe("iron_pickaxe_rope", "iron_pickaxe", (("ingot", 1), ("rope", 1))),
    Recipe("furnace_stone", "furnace", (("stone", 2),)),
    Recipe("furnace_ingot", "furnace", (("ingot", 2),)),
    Recipe("lantern_ingot", "lantern", (("ingot", 1), ("rope", 1))),
    Recipe("lantern_stone", "lantern", (("stone", 1), ("rope", 1))),
)
RECIPE = {r.name: r for r in RECIPES}


def _raw_options(item: str) -> List[frozenset]:
    """Sets of resources that suffice to make `item` (points never run out, so counts do not matter)."""
    if item in RESOURCES:
        return [frozenset([item])]
    out = []
    for r in RECIPES:
        if r.output == item:
            for combo in itertools.product(*[_raw_options(i) for i, _ in r.inputs]):
                out.append(frozenset().union(*combo))
    return out


# goal -> minimal resource sets that suffice, as bit masks over RESOURCES
_OPTS = {g: set(_raw_options(g)) for g in GOALS}
GOAL_OPTIONS = {g: [sum(1 << RESOURCES.index(t) for t in o) for o in opts if not any(p < o for p in opts)]
                for g, opts in _OPTS.items()}


def achievable(goal: str, resource_mask: int) -> bool:
    """Can the goal be made from the resources in the mask (one bit per RESOURCES entry)?"""
    return any(m & resource_mask == m for m in GOAL_OPTIONS[goal])


def world_resources(content) -> int:
    return sum(1 << RESOURCES.index(c) for c in set(content) if c is not None)


# ---------------------------------------------------------------------------- inventory encoding
def count(inv: int, item: str) -> int:
    return (inv >> (3 * IDX[item])) & 7


def add(inv: int, item: str, k: int = 1) -> int:
    return inv + (k << (3 * IDX[item]))


def load(inv: int) -> int:
    total = 0
    while inv:
        total += inv & 7
        inv >>= 3
    return total


def inv_dict(inv: int) -> Dict[str, int]:
    return {i: count(inv, i) for i in ITEMS if count(inv, i)}


# ---------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class Params:
    size: int = 13          # side of the grid (odd: the workshop sits at the exact centre)
    region: int = 6         # side of a region
    radius: int = 2         # field of view (Chebyshev distance)
    capacity: int = 4       # maximum load (at most 7: 3 bits per item)
    n_points: int = 0       # 0 = all points; otherwise the first N, spread over the regions


OFFSETS = ((1, 1), (1, 4), (4, 1), (4, 4))       # collection points inside each 6x6 region
START = (0, 0)


def points(P: Params) -> List[Tuple[int, int]]:
    R = P.size // P.region
    extra = P.size - R * P.region                  # with an odd side, a corridor in the middle
    origin = lambda a: a * P.region + (extra if a >= R / 2 else 0)
    f = P.region / 6
    pts = [(origin(a) + round(di * f), origin(b) + round(dj * f))
           for a in range(R) for b in range(R) for di, dj in OFFSETS]
    if P.n_points:
        k = len(OFFSETS)
        order = [r * k + i for i in range(k) for r in range(R * R)]   # 1st of each region, then 2nd...
        pts = [pts[j] for j in order][:P.n_points]
    return pts


def workshop(P: Params) -> Tuple[int, int]:
    return (P.size // 2, P.size // 2)


def move(P: Params, x, a):
    di, dj = MOVES[a]
    i, j = x[0] + di, x[1] + dj
    return (i, j) if 0 <= i < P.size and 0 <= j < P.size else x


def cheb(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


# ---------------------------------------------------------------------------- world generator
def generate(P: Params, seed: int, goal: Optional[str] = None) -> List[Optional[str]]:
    """Content of every point, drawn uniformly from CONTENTS. With `goal`, drawn again until the
    goal is achievable; without it, until at least one goal item is achievable."""
    rng = random.Random(seed)
    n = len(points(P))
    while True:
        content = [rng.choice(CONTENTS) for _ in range(n)]
        res = world_resources(content)
        if achievable(goal, res) if goal else any(achievable(g, res) for g in GOALS):
            return content


def goal_sequence(content, seed: int, length: int) -> List[str]:
    """Goals drawn uniformly among the goal items achievable in this world."""
    rng = random.Random(seed)
    possible = [g for g in GOALS if achievable(g, world_resources(content))]
    return [rng.choice(possible) for _ in range(length)]


# ---------------------------------------------------------------------------- simulator
class Sim:
    """The real world: true content of the points, the agent's cell and inventory."""

    def __init__(self, P: Params, content: List[Optional[str]]):
        self.P, self.content = P, list(content)
        self.pts = points(P)
        self.at_point = {q: p for p, q in enumerate(self.pts)}
        self.ws = workshop(P)
        self.x = START
        self.inv = 0

    def observe(self) -> Dict[int, Optional[str]]:
        return {p: self.content[p] for p, q in enumerate(self.pts) if cheb(q, self.x) <= self.P.radius}

    def step(self, a: str) -> Dict[int, Optional[str]]:
        if a in MOVES:
            self.x = move(self.P, self.x, a)
        elif a == "collect":
            p = self.at_point.get(self.x)
            if p is not None and self.content[p] is not None and load(self.inv) < self.P.capacity:
                self.inv = add(self.inv, self.content[p])
        elif a.startswith("craft:") and self.x == self.ws:
            r = RECIPE[a[6:]]
            if all(count(self.inv, i) >= k for i, k in r.inputs):
                for i, k in r.inputs:
                    self.inv = add(self.inv, i, -k)
                self.inv = add(self.inv, r.output)
        elif a.startswith("discard:") and self.x == self.ws:
            if count(self.inv, a[8:]) > 0:
                self.inv = add(self.inv, a[8:], -1)
        return self.observe()

    def deliver(self, goal: str) -> None:
        self.inv = add(self.inv, goal, -1)


# ---------------------------------------------------------------------------- planner interface
class Model:
    """What the planners may use: the map, the recipes, the places of contact, and how knowledge
    changes. Never the content of the points. Places of contact: the points 0..n-1 and the
    workshop n. Cells are ints (i * size + j).

    guarantee=True (contingent only): the planner knows that the current goal is achievable in
    the world, so a belief is kept only if some world agrees with it and makes the goal achievable.
    """

    def __init__(self, P: Params, guarantee: bool = False):
        self.P, self.guarantee = P, guarantee
        n = P.size
        self.pts = points(P)
        self.n = len(self.pts)
        self.WS = self.n
        self.cell_xy = [(i, j) for i in range(n) for j in range(n)]
        self.cid = lambda xy: xy[0] * n + xy[1]
        self.place_cell = [self.cid(q) for q in self.pts] + [self.cid(workshop(P))]
        self.place_at = {c: k for k, c in enumerate(self.place_cell)}
        self.start = self.cid(START)
        self.next = [[(a, self.cid(move(P, xy, a))) for a in MOVES if move(P, xy, a) != xy]
                     for xy in self.cell_xy]
        self.visible = [[p for p, q in enumerate(self.pts) if cheb(q, xy) <= P.radius] for xy in self.cell_xy]
        self.full = sum(FULL_POINT << (NC * p) for p in range(self.n))
        self.ws_cell = self.cid(workshop(P))
        self.known_places = None                      # None: every place of contact is known a priori
        self.H = None                                 # None: the map is given; else {cell: [(move, cell')]} experienced
        self.nav_expanded = 0                         # BFS expansions for routes (planning effort)
        self._bfs: Dict[int, dict] = {}
        self._consistent: Dict[Tuple[int, str], bool] = {}

    # ---- discovery of places of contact by perception (optional)
    def place_ok(self, e: int) -> bool:
        return self.known_places is None or e in self.known_places

    def see(self, cell: int) -> bool:
        """Perceive the places of contact within the field of view of `cell`: the points and the
        workshop within Chebyshev distance `radius`. Returns True if a new place was discovered."""
        if self.known_places is None:
            return False
        new = set(self.visible[cell])
        if cheb(self.cell_xy[cell], self.cell_xy[self.ws_cell]) <= self.P.radius:
            new.add(self.WS)
        added = new - self.known_places
        self.known_places |= added
        return bool(added)

    # ---- navigation: over the whole map, or over the buffer H of experienced transitions
    def neighbors(self, u: int):
        return self.next[u] if self.H is None else self.H.get(u, ())

    def map_states(self) -> int:
        """Number of navigational states in H (sources or targets of stored transitions)."""
        if self.H is None:
            return len(self.cell_xy)
        return len(set(self.H) | {v for e in self.H.values() for _, v in e})

    def add_transition(self, u: int, m: str, v: int) -> bool:
        """Store an experienced move in H. Returns True if H grew (cached route searches are
        then discarded, since they were computed over a smaller H)."""
        if self.H is None or u == v or (m, v) in self.H.get(u, ()):
            return False
        self.H.setdefault(u, []).append((m, v))
        self._bfs = {}
        return True

    def route(self, a: int, b: int) -> Optional[List[str]]:
        """Shortest route from cell a to cell b. Breadth-first search from a that stops as soon
        as b is reached; it is kept and resumed if another destination is asked from a.
        Every cell taken from the queue counts in nav_expanded. None if b cannot be reached."""
        if a not in self._bfs:
            self._bfs[a] = ({a: None}, deque([a]))
        parent, q = self._bfs[a]
        while b not in parent:
            if not q:
                return None
            u = q.popleft()
            self.nav_expanded += 1
            for m, v in self.neighbors(u):
                if v not in parent:
                    parent[v] = (u, m)
                    q.append(v)
        acts = []
        while parent[b] is not None:
            b, m = parent[b]
            acts.append(m)
        return acts[::-1]

    # ---- knowledge
    @staticmethod
    def field(dom: int, p: int) -> int:
        return (dom >> (NC * p)) & FULL_POINT

    def known_content(self, dom: int, p: int):
        """CONTENTS index if the content of p is known, else None."""
        f = self.field(dom, p)
        return f.bit_length() - 1 if f & (f - 1) == 0 else None

    def update(self, dom: int, obs: Dict[int, Optional[str]]) -> int:
        for p, o in obs.items():
            dom = (dom & ~(FULL_POINT << (NC * p))) | ((1 << CONTENTS.index(o)) << (NC * p))
        return dom

    def initial(self, obs) -> int:
        return self.update(self.full, obs)

    def known(self, dom: int) -> int:
        return sum(self.known_content(dom, p) is not None for p in range(self.n))

    def consistent(self, dom: int, goal: str) -> bool:
        """Some world agrees with dom (and, with the guarantee, makes the goal achievable)."""
        if not self.guarantee:
            return True
        key = (dom, goal)
        if key not in self._consistent:
            self._consistent[key] = any(self._covers(dom, m) for m in GOAL_OPTIONS[goal])
        return self._consistent[key]

    def _covers(self, dom: int, mask: int) -> bool:
        """Distinct points can hold the resources in mask (a point has one content)."""
        need = [r for r in range(len(RESOURCES)) if mask >> r & 1]
        cand = [[p for p in range(self.n) if self.field(dom, p) >> r & 1] for r in need]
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

    def outcomes(self, dom: int, cell: int, goal: str) -> List[int]:
        """Knowledge after arriving at cell, one per possible observation (the AND branches)."""
        unknown = [p for p in self.visible[cell] if self.known_content(dom, p) is None]
        outs = []
        for combo in itertools.product(*[[c for c in range(NC) if self.field(dom, p) >> c & 1] for p in unknown]):
            d = dom
            for p, c in zip(unknown, combo):
                d = (d & ~(FULL_POINT << (NC * p))) | ((1 << c) << (NC * p))
            if self.consistent(d, goal):
                outs.append(d)
        return outs

    # ---- high-level actions (the same set for every planner; no pruning)
    def high_actions(self, place: Optional[int], inv: int, dom: int) -> List[Tuple[str, int]]:
        """(primitive action, inventory after) for every action applicable at the place with what
        is KNOWN: collect needs the content of the point known."""
        out = []
        if place is None:
            return out
        if place < self.n:
            c = self.known_content(dom, place)
            if c is not None and CONTENTS[c] is not None and load(inv) < self.P.capacity:
                out.append(("collect", add(inv, CONTENTS[c])))
        else:
            for r in RECIPES:
                if all(count(inv, i) >= k for i, k in r.inputs):
                    new = inv
                    for i, k in r.inputs:
                        new = add(new, i, -k)
                    out.append(("craft:" + r.name, add(new, r.output)))
            for i in ITEMS:
                if count(inv, i):
                    out.append(("discard:" + i, add(inv, i, -1)))
        return out
