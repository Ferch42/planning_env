"""The three planners. They use the same Model, the same actions and the same compact state, no
heuristic and no pruning (blind search). They differ only in what a node is:

  hknp        breadth-first search over (cell, inv), as in the qualification: from a node it jumps
              straight to any place of contact where an action is applicable with what is KNOWN;
              the route (BFS, counted in nav) is only concatenated to the plan, its length is not
              passed up. The plan has the fewest operators, not the fewest steps.
  hknp_ucs    the same two levels with uniform cost (a jump costs the route length plus 1): it
              finds plans of minimum length. Used only for the Optimal agent (full knowledge).
  flat        OR search (uniform cost) over (cell, inv), one primitive action at a time: the four
              moves, and the actions of the cell when it is a place of contact.
  contingent  AND/OR search over (cell, inv, dom) for a strong policy with the best worst-case
              cost, with the same primitive actions as flat. After every move it branches (AND)
              on every possible observation. Iterative deepening on the cost bound.

hknp and flat plan with the knowledge `dom` as it is (unknown points cannot be collected from);
contingent reasons about every world consistent with it.
Planning effort = nodes expanded by the search (+ BFS expansions for routes, kept apart as nav).
"""
from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .world import INF, MOVES, Model, count


@dataclass
class Plan:
    actions: Optional[List[str]]     # primitive actions; None = no plan with what is known
    cost: float
    expanded: int                    # search nodes expanded
    nav: int                         # BFS expansions spent on routes during this call
    seconds: float


def uniform_cost(start, succ, is_goal):
    """Dijkstra. succ(s) -> [(cost, actions, s')]. Returns (actions, cost, expanded)."""
    tie = itertools.count()
    g, back = {start: 0}, {start: None}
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


def _plan(M: Model, cell, inv, goal, succ) -> Plan:
    t0, nav0 = time.time(), M.nav_expanded
    acts, cost, exp = uniform_cost((cell, inv), succ, lambda s: count(s[1], goal) > 0)
    return Plan(acts, cost, exp, M.nav_expanded - nav0, time.time() - t0)


def _high_succ(M: Model, x, inv, dom):
    out = []
    for e, c in enumerate(M.place_cell):
        if not M.place_ok(e):
            continue
        acts = M.high_actions(e, inv, dom)
        if acts:
            route = M.route(x, c)
            if route is None:
                continue
            out += [(route + [a], (c, inv2)) for a, inv2 in acts]
    return out


def hknp(M: Model, cell: int, inv: int, dom: int, goal: str) -> Plan:
    """Breadth-first search over (cell, inv) whose edges are contact points (Algorithms 2-3)."""
    t0, nav0 = time.time(), M.nav_expanded
    start = (cell, inv)
    back, q, expanded = {start: None}, deque([start]), 0
    while q:
        s = q.popleft()
        if count(s[1], goal) > 0:
            acts = []
            while back[s] is not None:
                s, a = back[s]
                acts = a + acts
            return Plan(acts, len(acts), expanded, M.nav_expanded - nav0, time.time() - t0)
        expanded += 1
        for a, s2 in _high_succ(M, s[0], s[1], dom):
            if s2 not in back:
                back[s2] = (s, a)
                q.append(s2)
    return Plan(None, INF, expanded, M.nav_expanded - nav0, time.time() - t0)


def hknp_ucs(M: Model, cell: int, inv: int, dom: int, goal: str) -> Plan:
    def succ(s):
        return [(len(a), a, s2) for a, s2 in _high_succ(M, s[0], s[1], dom)]
    return _plan(M, cell, inv, goal, succ)


def flat(M: Model, cell: int, inv: int, dom: int, goal: str) -> Plan:
    def succ(s):
        x, inv = s
        out = [(1, [m], (x2, inv)) for m, x2 in M.next[x]]
        e = M.place_at.get(x)
        e = e if e is not None and M.place_ok(e) else None
        out += [(1, [a], (x, inv2)) for a, inv2 in M.high_actions(e, inv, dom)]
        return out
    return _plan(M, cell, inv, goal, succ)


# ---------------------------------------------------------------------------- contingent
@dataclass
class Policy:
    exists: Optional[bool]           # True; None = stopped by the time limit
    cost: float                      # worst-case cost
    expanded: int                    # OR nodes expanded, re-expansions of later iterations included
    states: int                      # distinct belief states stored
    seconds: float
    act: Dict = field(default_factory=dict)          # OR node -> chosen action


def key(cell: int, inv: int, dom: int) -> int:
    """One int per OR node (cell: 10 bits, inv: 36 bits, dom: the rest)."""
    return cell | inv << 10 | dom << 46


def contingent(M: Model, cell: int, inv: int, dom: int, goal: str, timeout=INF) -> Policy:
    """Strong policy with minimum worst-case cost. M must have guarantee=True."""
    t0 = time.time()
    solved, lb, best_act = {}, {}, {}
    expanded = [0]

    def options(x, inv, dom):
        out = [(m, [(x2, inv, d) for d in M.outcomes(dom, x2, goal)]) for m, x2 in M.next[x]]
        out += [(a, [(x, inv2, dom)]) for a, inv2 in M.high_actions(M.place_at.get(x), inv, dom)]
        return out

    def solve(x, inv, dom, bound):
        if count(inv, goal) > 0:
            return 0
        k = key(x, inv, dom)
        if k in solved:
            return solved[k]
        if lb.get(k, 1) > bound:                       # every action costs 1
            return lb.get(k, 1)
        expanded[0] += 1
        if time.time() - t0 > timeout:
            raise TimeoutError
        best = INF
        for a, kids in options(x, inv, dom):
            worst = 0
            for kid in kids:
                worst = max(worst, solve(*kid, bound - 1))
                if 1 + worst > bound:
                    break
            if 1 + worst < best:
                best = 1 + worst
                if best <= bound:
                    best_act[k] = a
        (solved if best <= bound else lb)[k] = best
        return best

    done = lambda e, v: Policy(e, v, expanded[0], len(solved) + len(lb), time.time() - t0, best_act)
    bound = 0
    try:
        while True:
            v = solve(cell, inv, dom, bound)
            if v <= bound:
                return done(True, v)
            bound = v
    except TimeoutError:
        return done(None, INF)


def execute_policy(M: Model, pol: Policy, cell, inv, dom, goal, content):
    """Follows the policy in the real world. Returns (steps, cell, inv, dom)."""
    steps = 0
    while count(inv, goal) == 0:
        a = pol.act[key(cell, inv, dom)]
        if a in MOVES:
            cell = dict(M.next[cell])[a]
            dom = M.update(dom, {p: content[p] for p in M.visible[cell]})
        else:
            inv = dict(M.high_actions(M.place_at[cell], inv, dom))[a]
        steps += 1
    return steps, cell, inv, dom
