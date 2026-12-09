"""The agent loop (HKNP, flat and oracle share it; only the planner changes).

  for each goal:
      while the goal is not held:
          if there is no plan and knowledge changed since the last try: plan
          if there is a plan: execute its next action
          else: explore (the move least tried from this cell, ties at random)
          observe and update knowledge
      deliver the goal item

Options: memory=False forgets knowledge and move counts at every goal; oracle=True starts
knowing the content of every point.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import List

from .planners import flat, hknp, hknp_ucs
from .world import CONTENTS, MOVES, Model, Params, Sim, count

PLANNERS = {"hknp": hknp, "flat": flat, "hknp_ucs": hknp_ucs}


@dataclass
class GoalRecord:
    goal: str
    steps: int           # simulator steps until the goal is held
    explore: int         # of those, exploratory
    calls: int           # planner calls
    expanded: int        # search nodes expanded, summed over the calls
    nav: int             # BFS expansions for routes, summed over the calls
    seconds: float
    known: int           # points whose content is known when the goal is reached


def run(P: Params, content, goals: List[str], planner="hknp", memory=True, oracle=False,
        seed=0, max_steps=50_000, discover=False):
    sim, M, rng = Sim(P, content), Model(P), random.Random(seed)
    plan_fn = PLANNERS[planner]
    tried = {}

    def fresh_knowledge():
        if oracle:
            return M.update(M.full, dict(enumerate(content)))
        return M.initial(sim.observe())

    def fresh_places():
        if discover and not oracle:
            M.known_places = set()
            M.see(M.cid(sim.x))

    fresh_places()
    dom = fresh_knowledge()
    records, total = [], 0
    for g in goals:
        rec = GoalRecord(g, 0, 0, 0, 0, 0, 0.0, 0)
        plan, changed = None, True
        while count(sim.inv, g) == 0:
            if total >= max_steps:
                return records, False
            x = M.cid(sim.x)
            if plan is None and changed:
                r = plan_fn(M, x, sim.inv, dom, g)
                rec.calls += 1
                rec.expanded += r.expanded
                rec.nav += r.nav
                rec.seconds += r.seconds
                plan = deque(r.actions) if r.actions is not None else None
                changed = False
            if plan:
                a = plan.popleft()
                plan = plan or None
            else:
                a = min(MOVES, key=lambda m: (tried.get((x, m), 0), rng.random()))
                rec.explore += 1
            if a in MOVES:
                tried[(x, a)] = tried.get((x, a), 0) + 1
            dom2 = M.update(dom, sim.step(a))
            changed |= dom2 != dom
            changed |= M.see(M.cid(sim.x))
            dom = dom2
            rec.steps += 1
            total += 1
        rec.known = M.known(dom)
        records.append(rec)
        sim.deliver(g)
        if not memory:
            dom, tried = fresh_knowledge(), {}
            fresh_places()
    return records, True
