"""The three planners. All of them use the same Model and the same high-level actions, and
none uses a heuristic (blind, cost-optimal search); they differ only in what a search node is.

  hknp        OR search (uniform cost) over (cell, inv). From a node, it jumps straight to any place of
              contact where a high-level action is applicable with what is KNOWN; the jump
              costs the route length (BFS, counted in nav_expanded) plus 1.
  flat        OR search (uniform cost) over (cell, inv), one primitive action at a time: the four moves,
              and the high-level action of the cell when it is a place of contact.
  contingent  AND/OR search over (cell, inv, dom) for a strong policy with the best worst-case
              cost (iterative deepening on the cost bound), with the same primitive actions as
              flat; after every move it branches (AND) on every possible observation.

Planning effort = nodes expanded by the search (+ BFS expansions for the routes, reported apart).
"""
from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..base.domain import MOVES, move
from .world import IDX, INF, Model, apply_high, primitive


@dataclass
class Plan:
    actions: Optional[List[str]]     # primitive actions; None = no plan with what is known
    cost: float
    expanded: int                    # search nodes expanded
    nav: int                         # BFS expansions spent on routes during this call
    seconds: float


def uniform_cost(start, succ, is_goal):
    """Dijkstra with a closed set. succ(s) -> [(cost, action list, s')]. Returns (actions, cost, expanded)."""
    tie = itertools.count()
    g = {start: 0}
    back = {start: None}
    heap = [(0, next(tie), start)]
    expanded = 0
    while heap:
        cost, _, s = heapq.heappop(heap)
        if cost > g[s]:
            continue                                   # stale entry
        if is_goal(s):
            acts = []
            while back[s] is not None:
                s, a = back[s]
                acts = a + acts
            return acts, cost, expanded
        expanded += 1
        for c, a, s2 in succ(s):
            n = cost + c
            if n < g.get(s2, INF):
                g[s2], back[s2] = n, (s, a)
                heapq.heappush(heap, (n, next(tie), s2))
    return None, INF, expanded


def _or_plan(M: Model, x0, inv0, goal, succ) -> Plan:
    t0, nav0 = time.time(), M.nav_expanded
    acts, cost, exp = uniform_cost((x0, tuple(inv0)), succ, lambda s: s[1][IDX[goal]] > 0)
    return Plan(acts, cost, exp, M.nav_expanded - nav0, time.time() - t0)


def hknp(M: Model, x0, inv0, dom, goal) -> Plan:
    def succ(s):
        x, inv = s
        out = []
        for e, c in enumerate(M.cell):
            acts = M.high_actions(e, inv, dom)
            route = M.route(x, c) if acts else None
            for a in acts:
                out.append((len(route) + 1, route + [primitive(a)], (c, apply_high(inv, a))))
        return out
    return _or_plan(M, x0, inv0, goal, succ)


def flat(M: Model, x0, inv0, dom, goal) -> Plan:
    def succ(s):
        x, inv = s
        out = []
        for m in MOVES:
            x2 = move(M.P, x, m)
            if x2 != x:
                out.append((1, [m], (x2, inv)))
        e = M.place_at.get(x)
        if e is not None:
            for a in M.high_actions(e, inv, dom):
                out.append((1, [primitive(a)], (x, apply_high(inv, a))))
        return out
    return _or_plan(M, x0, inv0, goal, succ)


# ---------------------------------------------------------------------------- contingent
@dataclass
class Policy:
    exists: Optional[bool]           # True; None = stopped by a limit
    cost: float                      # worst-case cost
    expanded: int                    # OR nodes expanded, re-expansions of later iterations included
    states: int                      # distinct belief states stored
    seconds: float
    act: Dict = field(default_factory=dict)          # OR node -> chosen action


def contingent(M: Model, x0, inv0, dom0, goal, limit=0, timeout=INF) -> Policy:
    """Strong policy with minimum worst-case cost, over the same primitive actions as flat.

    OR node (cell, inv, dom). Actions: the four moves (cost 1) and the high-level actions of the
    cell (cost 1). After a move the agent observes every point within the radius of the new
    cell: one AND child per possible observation consistent with the generator guarantee.
    Iterative deepening on the cost bound, starting at 0 (no heuristic): each iteration searches
    again from the root with the smallest cost that exceeded the previous bound."""
    t0 = time.time()
    solved, lb, best_act = {}, {}, {}
    count = [0]

    def options(s):
        """[(action, children)] for an OR node."""
        x, inv, dom = s
        out = []
        for m in MOVES:
            x2 = move(M.P, x, m)
            if x2 != x:
                out.append((m, [(x2, inv, d) for d in M.outcomes(dom, x2)]))
        e = M.place_at.get(x)
        if e is not None:
            for a in M.high_actions(e, inv, dom):
                out.append((primitive(a), [(x, apply_high(inv, a), dom)]))
        return out

    def solve(s, bound):
        if s[1][IDX[goal]] > 0:
            return 0
        if s in solved:
            return solved[s]
        if lb.get(s, 0) > bound:
            return lb[s]
        if bound < 1:
            lb[s] = 1                                   # every action costs 1
            return 1
        count[0] += 1
        if (limit and count[0] > limit) or time.time() - t0 > timeout:
            raise TimeoutError
        best = INF
        for a, kids in options(s):
            worst = 0
            for k in kids:
                worst = max(worst, solve(k, bound - 1))
                if 1 + worst > bound:
                    break
            if 1 + worst < best:
                best = 1 + worst
                if best <= bound:
                    best_act[s] = a
        (solved if best <= bound else lb)[s] = best
        return best

    root = (x0, tuple(inv0), dom0)
    done = lambda e, v: Policy(e, v, count[0], len(solved) + len(lb), time.time() - t0, best_act)
    bound = 0
    try:
        while True:
            v = solve(root, bound)
            if v <= bound:
                return done(True, v)
            bound = v
    except TimeoutError:
        return done(None, INF)


def execute_policy(M: Model, pol: Policy, s, goal, content):
    """Follows the policy in the real world. Returns (steps, final state)."""
    steps = 0
    while s[1][IDX[goal]] == 0:
        a = pol.act[s]
        x, inv, dom = s
        if a in MOVES:
            x = move(M.P, x, a)
            dom = M.update(dom, {p: content[p] for p in M.visible(x)})
        else:
            e = M.place_at[x]
            act = next(h for h in M.high_actions(e, inv, dom) if primitive(h) == a)
            inv = apply_high(inv, act)
        s = (x, inv, dom)
        steps += 1
    return steps, s
