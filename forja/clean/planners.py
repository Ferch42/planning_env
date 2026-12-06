"""The three planners. All of them use the same Model, the same high-level actions and the
same admissible heuristic; they differ only in what a search node is.

  hknp        OR search (A*) over (cell, inv). From a node, it jumps straight to any place of
              contact where a high-level action is applicable with what is KNOWN; the jump
              costs the route length (BFS, counted in nav_expanded) plus 1.
  flat        OR search (A*) over (cell, inv), one primitive action at a time: the four moves,
              and the high-level action of the cell when it is a place of contact.
  contingent  AND/OR search over (place, inv, dom) for a strong policy with the best worst-case
              cost (iterative deepening on the cost bound). go(q) jumps to a place of contact
              like hknp does, and branches (AND) on every possible observation at arrival.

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


def astar(start, succ, h, is_goal):
    """A* with a closed set. succ(s) -> [(cost, action list, s')]. Returns (actions, cost, expanded)."""
    tie = itertools.count()
    g = {start: 0}
    back = {start: None}
    heap = [(h(start), next(tie), 0, start)]
    expanded = 0
    while heap:
        f, _, cost, s = heapq.heappop(heap)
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
                hs = h(s2)
                if hs == INF:
                    continue
                g[s2], back[s2] = n, (s, a)
                heapq.heappush(heap, (n + hs, next(tie), n, s2))
    return None, INF, expanded


def _or_plan(M: Model, x0, inv0, dom, goal, succ) -> Plan:
    t0, nav0 = time.time(), M.nav_expanded
    h = lambda s: M.h(s[0], s[1], dom, goal, possible=False)
    start = (x0, tuple(inv0))
    if h(start) == INF:                                # nothing known suffices: no plan
        return Plan(None, INF, 0, M.nav_expanded - nav0, time.time() - t0)
    acts, cost, exp = astar(start, succ, h, lambda s: s[1][IDX[goal]] > 0)
    return Plan(acts, cost, exp, M.nav_expanded - nav0, time.time() - t0)


def hknp(M: Model, x0, inv0, dom, goal) -> Plan:
    def succ(s):
        x, inv = s
        out = []
        for e, c in enumerate(M.cell):
            acts = M.high_actions(e, inv, dom, goal)
            route = M.route(x, c) if acts else None
            for a in acts:
                out.append((len(route) + 1, route + [primitive(a)], (c, apply_high(inv, a))))
        return out
    return _or_plan(M, x0, inv0, dom, goal, succ)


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
            for a in M.high_actions(e, inv, dom, goal):
                out.append((1, [primitive(a)], (x, apply_high(inv, a))))
        return out
    return _or_plan(M, x0, inv0, dom, goal, succ)


# ---------------------------------------------------------------------------- contingent
@dataclass
class Policy:
    exists: Optional[bool]           # True; False = proved impossible; None = stopped by a limit
    cost: float                      # worst-case cost
    expanded: int                    # OR nodes expanded, re-expansions of later iterations included
    states: int                      # distinct belief states stored
    nav: int
    seconds: float
    act: Dict = field(default_factory=dict)          # OR node -> chosen action


def contingent(M: Model, place, inv0, dom0, goal, limit=0, timeout=INF) -> Policy:
    """Strong policy with minimum worst-case cost. place None = the start cell."""
    from ..base.domain import start
    t0, nav0 = time.time(), M.nav_expanded
    cell = lambda pl: M.cell[pl] if pl is not None else start(M.P)
    solved, lb, best_act = {}, {}, {}
    count = [0]

    def actions(s):
        pl, inv, dom = s
        rel_possible = lambda q: q == M.WS or any(t is not None and t in _rel(goal) for t in dom[q])
        out = [("go", q) for q in range(M.n + 1) if q != pl and rel_possible(q)]
        return out + M.high_actions(pl, inv, dom, goal)

    def cost(s, a):
        return M.dist(cell(s[0]), M.cell[a[1]]) if a[0] == "go" else 1

    def children(s, a):
        pl, inv, dom = s
        if a[0] == "go":
            return [(a[1], inv, d) for d in M.outcomes(dom, M.cell[a[1]])]
        return [(pl, apply_high(inv, a), dom)]

    def H(s):
        return M.h(cell(s[0]), s[1], s[2], goal, possible=True)

    def solve(s, bound):
        if s[1][IDX[goal]] > 0:
            return 0
        if s in solved:
            return solved[s]
        hs = max(H(s), lb.get(s, 0))
        if hs > bound:
            return hs
        count[0] += 1
        if (limit and count[0] > limit) or time.time() - t0 > timeout:
            raise TimeoutError
        best = INF
        for c, a in sorted(((cost(s, a), a) for a in actions(s)), key=lambda t: t[0]):
            if c > bound:
                best = min(best, c)
                continue
            worst = 0
            for k in children(s, a):
                worst = max(worst, solve(k, bound - c))
                if c + worst > bound:
                    break
            if c + worst < best:
                best = c + worst
                if best <= bound:
                    best_act[s] = a
        (solved if best <= bound else lb)[s] = best
        return best

    root = (place, tuple(inv0), dom0)
    done = lambda e, v: Policy(e, v, count[0], len(solved) + len(lb), M.nav_expanded - nav0, time.time() - t0, best_act)
    bound = H(root)
    if bound == INF:
        return done(False, INF)
    try:
        while True:
            v = solve(root, bound)
            if v <= bound:
                return done(True, v)
            if v == INF:
                return done(False, INF)
            bound = v
    except TimeoutError:
        return done(None, INF)


def execute_policy(M: Model, pol: Policy, s, goal, content):
    """Follows the policy in the real world. Returns (steps, final state)."""
    from ..base.domain import start
    steps = 0
    while s[1][IDX[goal]] == 0:
        a = pol.act[s]
        pl, inv, dom = s
        if a[0] == "go":
            c = M.cell[a[1]]
            steps += M.dist(M.cell[pl] if pl is not None else start(M.P), c)
            obs = {p: content[p] for p in M.visible(c)}
            s = (a[1], inv, M.update(dom, obs))
        else:
            steps += 1
            s = (pl, apply_high(inv, a), dom)
    return steps, s


_REL = {}


def _rel(goal):
    if goal not in _REL:
        from .world import relevant_items
        _REL[goal] = relevant_items(goal)
    return _REL[goal]
