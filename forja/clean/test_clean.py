"""Checks of the clean version.  Usage: python -m forja.clean.test_clean"""
from __future__ import annotations

import itertools
import random

from .agent import run
from .planners import contingent, execute_policy, flat, hknp, hknp_ucs
from .world import (CONTENTS, GOALS, ITEMS, MOVES, RECIPES, Model, Params, Sim, achievable, count,
                    generate, goal_sequence, load, points, workshop, world_resources)


def test_recipes_in_sim():
    """Crafting at the workshop consumes the inputs and adds the output, exactly as the book says."""
    P = Params(size=13, n_points=4)
    for r in RECIPES:
        sim = Sim(P, [None] * 4)
        sim.x = workshop(P)
        for i, k in r.inputs:                                    # give the inputs by hand
            for _ in range(k):
                sim.inv += 1 << (3 * ITEMS.index(i))
        before = load(sim.inv)
        sim.step("craft:" + r.name)
        assert count(sim.inv, r.output) == 1, r
        assert all(count(sim.inv, i) == 0 for i, _ in r.inputs), r
        assert load(sim.inv) == before - sum(k for _, k in r.inputs) + 1


def test_collect_and_capacity():
    P = Params(size=13, n_points=4)
    sim = Sim(P, ["wood", None, None, None])
    sim.x = points(P)[0]
    for _ in range(6):
        sim.step("collect")
    assert count(sim.inv, "wood") == P.capacity


def test_full_knowledge_same_cost():
    """Every content known: hknp_ucs, flat and contingent find the same (optimal) cost; hknp (BFS)
    finds a plan iff they do, never shorter, and its plan really reaches the goal in the simulator."""
    for N in (2, 4):
        P = Params(size=13, n_points=N)
        for s in range(3):
            for g in GOALS:
                content = generate(P, s, g)
                M = Model(P, guarantee=True)
                dom = M.update(M.full, dict(enumerate(content)))
                a, b = hknp(M, M.start, 0, dom, g), flat(M, M.start, 0, dom, g)
                u = hknp_ucs(M, M.start, 0, dom, g)
                c = contingent(M, M.start, 0, dom, g)
                assert u.cost == b.cost == c.cost, (N, s, g, u.cost, b.cost, c.cost)
                assert a.actions is not None and a.cost >= b.cost
                sim = Sim(P, content)
                for act in a.actions:
                    sim.step(act)
                assert count(sim.inv, g) > 0


def test_contingent_policy_works_in_every_world():
    """The policy reaches the goal in EVERY world consistent with the start, within its worst case."""
    for N in (2, 3):
        P = Params(size=13, n_points=N)
        M = Model(P, guarantee=True)
        start_vis = M.visible[M.start]
        for g in GOALS:
            content = generate(P, 0, g)
            dom = M.initial({p: content[p] for p in start_vis})
            pol = contingent(M, M.start, 0, dom, g)
            assert pol.exists
            for w in itertools.product(CONTENTS, repeat=N):
                if any(w[p] != content[p] for p in start_vis) or not achievable(g, world_resources(w)):
                    continue
                steps, *_ = execute_policy(M, pol, M.start, 0, dom, g, list(w))
                assert steps <= pol.cost, (N, g, w)


def test_agent_reaches_goals():
    P = Params(size=13, n_points=5)
    for s in range(3):
        content = generate(P, s)
        goals = goal_sequence(content, s, 10)
        for planner in ("hknp", "flat"):
            recs, ok = run(P, content, goals, planner=planner, seed=s)
            assert ok and len(recs) == len(goals)
        recs, ok = run(P, content, goals, planner="hknp", seed=s, learn_map=True)
        assert ok and len(recs) == len(goals)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
