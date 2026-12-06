"""Forja: the simulator and the interface the planners use.

The world (grid, collection points, recipes, generator) is the one in forja/base/domain.py,
imported unchanged. This file adds two things:

  Sim    the simulator the agent acts in: primitive actions and observations.
  Model  what a planner is allowed to use: the map, the recipes, the places of contact,
         and how knowledge changes. It never sees the content of the points.

Knowledge (the K-literals of the paper, in set form):
  dom[p]  the contents still possible at point p.  K has(p,t)  <=>  dom[p] == {t};
          K not has(p,t)  <=>  t not in dom[p].  "Exactly one content per point" and
          "exclusion" (the update rules R) hold by construction.
  inv     the quantity of every item carried, a tuple indexed like ITEMS (always observed).
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

from ..base.domain import (GOAL_ITEMS, GOAL_REQUIRE, ITEMS, MOVES, OPTIONS, PRODUCTS, RECIPES,
                           RESOURCES, Params, generate, move, points, start, workshop)

INF = float("inf")
IDX = {i: k for k, i in enumerate(ITEMS)}
Pos = Tuple[int, int]


def cheb(a: Pos, b: Pos) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def load(inv) -> int:
    return sum(inv)


def craftable(inv, r, cap) -> bool:
    return all(inv[IDX[i]] >= k for i, k in r.inputs) and inv[IDX[r.output]] < cap


def apply_high(inv, act) -> tuple:
    """Effect of a high-level action on the inventory."""
    inv = list(inv)
    if act[0] == "collect":
        inv[IDX[act[2]]] += 1
    elif act[0] == "craft":
        for i, k in act[1].inputs:
            inv[IDX[i]] -= k
        inv[IDX[act[1].output]] += 1
    elif act[0] == "discard":
        inv[IDX[act[1]]] -= 1
    return tuple(inv)


def primitive(act) -> str:
    """The simulator action that executes a high-level action."""
    if act[0] == "collect":
        return "collect"
    if act[0] == "craft":
        return "craft:" + act[1].name
    return "discard:" + act[1]


def relevant_items(goal: str) -> frozenset:
    """The goal and every item that appears in some recipe tree of it."""
    out, todo = set(), [goal]
    while todo:
        i = todo.pop()
        if i in out:
            continue
        out.add(i)
        for r in RECIPES:
            if r.output == i:
                todo += [j for j, _ in r.inputs]
    return frozenset(out)


def achievable(goal: str, avail: set) -> bool:
    """Can the goal be crafted from items in `avail`, ignoring quantities and capacity?"""
    if goal in avail:
        return True
    return any(r.output == goal and all(achievable(i, avail) for i, _ in r.inputs) for r in RECIPES)


# ---------------------------------------------------------------------------- simulator
class Sim:
    """The real world: true content of the points, the agent's cell and load."""

    def __init__(self, P: Params, content: List[Optional[str]]):
        self.P, self.content = P, list(content)
        self.pts = points(P)
        self.at_point = {q: p for p, q in enumerate(self.pts)}
        self.ws = workshop(P)
        self.x = start(P)
        self.inv = [0] * len(ITEMS)

    def observe(self) -> Dict[int, Optional[str]]:
        """Content of every point within Chebyshev distance radius."""
        return {p: self.content[p] for p, q in enumerate(self.pts) if cheb(q, self.x) <= self.P.radius}

    def step(self, a: str) -> Dict[int, Optional[str]]:
        cap = self.P.capacity
        if a in MOVES:
            self.x = move(self.P, self.x, a)
        elif a == "collect":
            p = self.at_point.get(self.x)
            if p is not None and self.content[p] is not None and load(self.inv) < cap:
                self.inv[IDX[self.content[p]]] += 1
        elif a.startswith("craft:") and self.x == self.ws:
            r = next(r for r in RECIPES if r.name == a[6:])
            if craftable(self.inv, r, cap):
                self.inv = list(apply_high(self.inv, ("craft", r)))
        elif a.startswith("discard:") and self.x == self.ws:
            i = a[8:]
            if self.inv[IDX[i]] > 0:
                self.inv[IDX[i]] -= 1
        return self.observe()

    def deliver(self, goal: str) -> None:
        self.inv[IDX[goal]] -= 1


# ---------------------------------------------------------------------------- planner interface
class Model:
    """What planners may use. Places of contact: the points (0..n-1) and the workshop (n).

    guarantee: whether the planner may use the generator guarantee ("every resource in
    `require` is at some point"). Only the contingent planner uses it.
    """

    def __init__(self, P: Params, require=RESOURCES, guarantee=False):
        self.P = P
        self.pts = points(P)
        self.n = len(self.pts)
        self.WS = self.n
        self.cell = self.pts + [workshop(P)]               # place -> cell
        self.place_at = {c: k for k, c in enumerate(self.cell)}
        self.require, self.guarantee = tuple(require), guarantee
        self.nav_expanded = 0                               # BFS expansions, counted as planning effort
        self._bfs: Dict[Pos, Dict[Pos, Tuple[Pos, str]]] = {}

    # ---- navigation (the map is known)
    def _tree(self, src: Pos):
        if src not in self._bfs:
            parent = {src: (None, None)}
            q = deque([src])
            while q:
                u = q.popleft()
                self.nav_expanded += 1
                for a in MOVES:
                    v = move(self.P, u, a)
                    if v not in parent:
                        parent[v] = (u, a)
                        q.append(v)
            self._bfs[src] = parent
        return self._bfs[src]

    def route(self, a: Pos, b: Pos) -> List[str]:
        parent, acts = self._tree(a), []
        while parent[b][0] is not None:
            b, m = parent[b][0], parent[b][1]
            acts.append(m)
        return acts[::-1]

    def dist(self, a: Pos, b: Pos) -> int:
        return len(self.route(a, b))

    def visible(self, c: Pos) -> List[int]:
        return [p for p, q in enumerate(self.pts) if cheb(q, c) <= self.P.radius]

    # ---- knowledge
    def initial(self, obs) -> tuple:
        return self.update(tuple([frozenset(OPTIONS)] * self.n), obs)

    @staticmethod
    def update(dom, obs) -> tuple:
        d = list(dom)
        for p, o in obs.items():
            d[p] = frozenset([o])
        return tuple(d)

    def known(self, dom) -> int:
        return sum(len(d) == 1 for d in dom)

    def consistent(self, dom) -> bool:
        """Some world agrees with dom and the generator guarantee (distinct point per resource)."""
        if any(not d for d in dom):
            return False
        if not self.guarantee:
            return True
        cand = [[p for p in range(self.n) if t in dom[p]] for t in self.require]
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

    def outcomes(self, dom, c: Pos) -> List[tuple]:
        """Knowledge after arriving at cell c, one per possible observation (the AND branches)."""
        unk = [p for p in self.visible(c) if len(dom[p]) > 1]
        outs = []
        for combo in _product([sorted(dom[p], key=str) for p in unk]):
            d = list(dom)
            for p, o in zip(unk, combo):
                d[p] = frozenset([o])
            d = tuple(d)
            if self.consistent(d):
                outs.append(d)
        return outs

    # ---- high-level actions (same set and same relevance pruning for every planner)
    def high_actions(self, place: int, inv, dom, goal: str) -> list:
        cap, rel, acts = self.P.capacity, relevant_items(goal), []
        if place is None:
            return acts
        if place < self.n:
            d = dom[place]
            if len(d) == 1:
                t = next(iter(d))
                if t is not None and t in rel and load(inv) < cap:
                    acts.append(("collect", place, t))
        else:
            for r in RECIPES:
                if r.output in rel and craftable(inv, r, cap):
                    acts.append(("craft", r))
            for i in ITEMS:
                if inv[IDX[i]] > 0:
                    acts.append(("discard", i))
        return acts

    # ---- heuristic (admissible, the same for every planner)
    def h(self, c: Pos, inv, dom, goal: str, possible: bool) -> float:
        """Lower bound on the cost to hold the goal from cell c.

        possible=False (plans over what is known): a resource counts only if some point is
        known to hold it. possible=True (contingent): also points that may hold it, and the
        resources the guarantee promises. INF = the goal cannot be reached.
        """
        if inv[IDX[goal]] > 0:
            return 0
        held = {i for i in ITEMS if inv[IDX[i]] > 0}
        usable = [p for p in range(self.n) if (len(dom[p]) == 1 or possible)]
        avail = held | {t for p in usable for t in dom[p] if t is not None}
        if possible and self.guarantee:
            avail |= set(self.require)
        if not achievable(goal, avail):
            return INF
        ws = self.cell[self.WS]
        if held:
            return manhattan(c, ws) + 1
        rel = relevant_items(goal)
        best = INF
        for p in usable:
            if any(t in rel for t in dom[p]):
                best = min(best, manhattan(c, self.pts[p]) + 1 + manhattan(self.pts[p], ws) + 1)
        return best


def _product(lists):
    if not lists:
        yield ()
        return
    for x in lists[0]:
        for rest in _product(lists[1:]):
            yield (x,) + rest
