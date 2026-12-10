"""The agent loop (HKNP, flat and oracle share it; only the planner changes).

  for each goal (as in the qualification, Algorithm 5):
      while the goal is not held:
          plan with what is known
          if a plan is found: execute it, observing and updating knowledge after every action
          else: execute T_MAX exploratory actions (count-based: the action of A least tried at the
                current cell, with no filter, ties at random), observing and updating knowledge after every action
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
from .world import CONTENTS, ITEMS, MOVES, RECIPES, Model, Params, Sim, count

T_MAX = 20                                    # exploratory steps after a failed planning call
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
    map_states: int = 0  # navigational states in the buffer H when the goal is reached (all if the map is given)


def run(P: Params, content, goals: List[str], planner="hknp", memory=True, oracle=False,
        seed=0, max_steps=200_000, discover=False, explore_steps=None, learn_map=False,
        explore_every=None, explore_len=0):
    """Main loop of the qualification (Algorithm 5): plan; if a plan is found, execute it;
    otherwise execute `explore_steps` exploratory actions; repeat. No caching of failed calls.
    The only change from the qualification: exploration is count-based (the action executed the fewest
    times from the current cell, ties at random) instead of random."""
    T = T_MAX if explore_steps is None else explore_steps
    sim, M, rng = Sim(P, content), Model(P), random.Random(seed)
    plan_fn = PLANNERS[planner]
    moves = list(MOVES)
    all_actions = moves + ["collect"] + ["craft:" + r.name for r in RECIPES] + ["discard:" + i for i in ITEMS]
    tried = {}

    def fresh_knowledge():
        if oracle:
            return M.update(M.full, dict(enumerate(content)))
        return M.initial(sim.observe())

    def fresh_places():
        if discover and not oracle:
            M.known_places = set()
            M.see(M.cid(sim.x))

    def act(a, rec):
        nonlocal dom, total
        x0 = M.cid(sim.x)
        dom = M.update(dom, sim.step(a))
        if a in MOVES:
            M.add_transition(x0, a, M.cid(sim.x))
        M.see(M.cid(sim.x))
        rec.steps += 1
        total += 1

    if learn_map and not oracle:
        M.H = {}                                     # HKNP starts without the map and builds H
    fresh_places()
    dom = fresh_knowledge()
    records, total = [], 0
    for gi, g in enumerate(goals):
        rec = GoalRecord(g, 0, 0, 0, 0, 0, 0.0, 0)
        if explore_every and gi > 0 and gi % explore_every == 0:
            for _ in range(explore_len):             # periodic exploration, even if a plan exists
                x = M.cid(sim.x)
                a = min(all_actions, key=lambda m: (tried.get((x, m), 0), rng.random()))
                tried[(x, a)] = tried.get((x, a), 0) + 1
                act(a, rec)
                rec.explore += 1
        while count(sim.inv, g) == 0:
            if total >= max_steps:
                return records, False
            r = plan_fn(M, M.cid(sim.x), sim.inv, dom, g)
            rec.calls += 1
            rec.expanded += r.expanded
            rec.nav += r.nav
            rec.seconds += r.seconds
            if r.actions is not None:
                for a in r.actions:
                    act(a, rec)
            else:
                for _ in range(T):
                    x = M.cid(sim.x)
                    a = min(all_actions, key=lambda m: (tried.get((x, m), 0), rng.random()))
                    tried[(x, a)] = tried.get((x, a), 0) + 1
                    act(a, rec)
                    rec.explore += 1
        rec.known = M.known(dom)
        rec.map_states = M.map_states()
        records.append(rec)
        sim.deliver(g)
        if not memory:
            dom, tried = fresh_knowledge(), {}
            fresh_places()
    return records, True
