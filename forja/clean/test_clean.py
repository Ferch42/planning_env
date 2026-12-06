"""Checks of the clean version against the original implementation (forja/base).

Usage: python -m forja.clean.test_clean
"""
from __future__ import annotations

import random

from ..base.domain import GOAL_ITEMS, GOAL_REQUIRE, ITEMS, Params, actions, all_props, build_operators, generate, move, MOVES
from ..base.env import Env
from ..base.planner import goal_item, search
from .agent import run
from .planners import contingent, execute_policy, flat, hknp
from .world import IDX, Model, Sim


def test_sim_matches_old_env(seeds=range(5), steps=3000):
    """Same actions -> same cell, same inventory, same observed contents."""
    P = Params(size=13)
    ops = build_operators(P)
    for s in seeds:
        w = generate(P, s)
        old, new = Env(w, ops), Sim(P, w.content)
        rng = random.Random(s)
        for _ in range(steps):
            a = rng.choice(actions(P))
            _, obs, _ = old.step(a)
            o = new.step(a)
            assert old.x == new.x
            inv_old = old.inventory()
            assert {i: new.inv[IDX[i]] for i in ITEMS if new.inv[IDX[i]]} == inv_old, (s, a)
            seen = {q[1] for q in obs[0] if q[0] in ("has", "empty")}
            assert seen == set(o), (s, a)


def test_hknp_equals_flat_and_old(seeds=range(3)):
    """Full knowledge: hknp and flat find the same cost, equal to the original planner's."""
    for N in (6, 16):
        P = Params(size=13, n_points=N)
        ops = build_operators(P)
        for s in seeds:
            w = generate(P, s)
            M = Model(P)
            dom = tuple(frozenset([o]) for o in w.content)
            env = Env(w, ops)
            x0, _ = env.reset()
            pi = (frozenset(env.c), frozenset(q for q in all_props(P) if q not in env.c))
            G = {(i, j): {a: move(P, (i, j), a) for a in MOVES} for i in range(P.size) for j in range(P.size)}
            for g in GOAL_ITEMS:
                a, b = hknp(M, x0, [0] * len(ITEMS), dom, g), flat(M, x0, [0] * len(ITEMS), dom, g)
                ref = search(x0, pi, goal_item(g, P.capacity), ops, G, "hier", limit=50_000_000)
                assert a.cost == b.cost == ref.cost, (N, s, g, a.cost, b.cost, ref.cost)
                sim = Sim(P, w.content)                 # the plan really reaches the goal
                for act in a.actions:
                    sim.step(act)
                assert sim.inv[IDX[g]] > 0


def test_contingent(seeds=range(3), Ns=(2, 3)):
    """With every content known, the contingent cost equals flat's; with hidden content the
    worst case is at least the cost of knowing everything, and the policy reaches the goal."""
    for N in Ns:
        P = Params(size=13, n_points=N)
        for s in seeds:
            for g in GOAL_ITEMS:
                req = GOAL_REQUIRE[g]
                w = generate(P, s, req)
                M = Model(P, require=req, guarantee=True)
                x0, inv0 = (0, 0), tuple([0] * len(ITEMS))
                full = tuple(frozenset([o]) for o in w.content)
                assert contingent(M, x0, inv0, full, g).cost == flat(M, x0, inv0, full, g).cost
                dom = M.initial({p: w.content[p] for p in M.visible(x0)})
                pol = contingent(M, x0, inv0, dom, g)
                assert pol.exists and pol.cost >= flat(M, x0, inv0, full, g).cost
                steps, fin = execute_policy(M, pol, (x0, inv0, dom), g, w.content)
                assert fin[1][IDX[g]] > 0 and steps <= pol.cost


def test_agent_reaches_goals(seeds=range(3)):
    P = Params(size=13, n_points=6)
    for s in seeds:
        w = generate(P, s)
        for planner in ("hknp", "flat"):
            recs, ok = run(P, w.content, list(GOAL_ITEMS), planner=planner, seed=s)
            assert ok and len(recs) == len(GOAL_ITEMS)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
