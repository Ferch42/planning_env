"""New experiments A, B, C (map known in all; ours = hierarchical search + count-based exploration).

A  separation: one planning call with full knowledge, hierarchical vs flat. Same plan cost, fewer nodes.
     varies grid size n (N = 6 points) and number of collection points N (n = 13).
B  single goal, growing number of hidden points N: flat, ours, contingent (optimal strong policy), oracle.
D  long sequence (20 goals) in the same world: ours (count-based exploration) with and without memory,
     and the oracle; does ours converge to the oracle as knowledge accumulates?
C  five goals in sequence in the same world: ours with memory, ours without memory, flat with memory,
     contingent recomputed at every goal from what it already knows.

Machine-independent budget: the contingent search may expand at most LIMIT nodes; above that the
instance counts as unsolved and its node count is a lower bound.

Usage: python -m forja.base.run_exps A|B|C [--seeds 10] [--procs 4] [--resume]
Writes results/exp{A,B,C}.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

from .agent import Agent
from .contingent import IIDX, ContingentForja
from .domain import GOAL_ITEMS, MOVES, Params, all_props, build_operators, generate, move
from .env import Env
from .planner import goal_item, search

HERE = os.path.dirname(__file__)
LIMIT = 2_000_000          # contingent: max expansions per search
WALL = 3600.0              # safety net only, reported separately
A_SIZES = (13, 19, 25, 31)
A_NS = (6, 8, 12, 16)
B_NS = (6, 7, 8, 9, 10)
C_N = 6
C_ORDERS = 3


def full_graph(P):
    n = P.size
    return {(i, j): {a: move(P, (i, j), a) for a in MOVES} for i in range(n) for j in range(n)}


# ------------------------------------------------------------------ A
def job_A(args):
    size, N, s, g = args
    P = Params(size=size, n_points=N)
    env = Env(generate(P, s), build_operators(P))
    x0, _ = env.reset()
    pi = (frozenset(env.c), frozenset(q for q in all_props(P) if q not in env.c))
    G = full_graph(P)
    row = dict(size=size, N=N, seed=s, goal=g)
    for mode, name in (("hier", "ours"), ("flat", "flat")):
        r = search(x0, pi, goal_item(g, P.capacity), env.ops, G, mode, limit=50_000_000)
        row[name] = dict(cost=r.cost, expanded=r.expanded, generated=r.generated, seconds=round(r.seconds, 3))
    assert row["ours"]["cost"] == row["flat"]["cost"], row
    return row


def jobs_A(seeds):
    out = [(n, 6, s, g) for n in A_SIZES for s in range(seeds) for g in GOAL_ITEMS]
    out += [(13, N, s, g) for N in A_NS if N != 6 for s in range(seeds) for g in GOAL_ITEMS]
    return out


# ------------------------------------------------------------------ agents
def run_agent(P, s, goals, **kw):
    t0 = time.time()
    res = Agent(P, seed=s, know_map=True, **kw).run(Env(generate(P, s), build_operators(P)), goals, max_steps=50_000)
    return [dict(goal=r.goal, steps=r.steps, explore=r.explore_steps, calls=r.plan_calls,
                 expanded=r.expanded, generated=r.generated, plan_seconds=round(r.plan_seconds, 3),
                 known_points=r.known_points)
            for r in res.records], res.finished, round(time.time() - t0, 3)


def contingent_sequence(P, s, goals):
    """Contingent planner chained over goals: after each goal it keeps its own knowledge,
    position and load, and plans the next goal from there."""
    w = generate(P, s)
    C = ContingentForja(P, guarantee=True)
    dom, place, inv = C.initial_beliefs(w.content)[0], None, None
    out = []
    for g in goals:
        r = C.plan(dom, g, limit=LIMIT, timeout=WALL, place=place, inv=inv)
        rec = dict(goal=g, solved=r.exists, worst=r.cost if r.exists else None, policy=r.policy_nodes,
                   expanded=r.expanded, generated=r.generated, seconds=round(r.seconds, 3))
        if r.exists is None:
            rec["stopped_by"] = "nodes" if r.expanded > LIMIT else "wall"
        if not r.exists:
            out.append(rec)
            break                                    # cannot continue the sequence
        steps, (place, inv, dom) = C.execute_state(r, dom, g, w.content, place, inv)
        rec["steps"] = steps
        inv = list(inv)
        inv[IIDX[g]] -= 1                            # the goal item is delivered, as in the agent
        out.append(rec)
    return out


# ------------------------------------------------------------------ B
def job_B(args):
    N, s, g = args
    sys.setrecursionlimit(1_000_000)
    P = Params(size=13, n_points=N)
    row = dict(N=N, seed=s, goal=g)
    for name, kw in (("ours", dict(mode="hier")), ("flat", dict(mode="flat")), ("oracle", dict(mode="hier", oracle=True))):
        recs, fin, secs = run_agent(P, s, [g], **kw)
        row[name] = dict(recs[0], finished=fin, seconds=secs)
    row["contingent"] = contingent_sequence(P, s, [g])[0]
    return row


def jobs_B(seeds):
    return [(N, s, g) for N in B_NS for s in range(seeds) for g in GOAL_ITEMS]


# ------------------------------------------------------------------ C
def orders():
    rng = random.Random(7)
    out = []
    for _ in range(C_ORDERS):
        o = list(GOAL_ITEMS)
        rng.shuffle(o)
        out.append(o)
    return out


def job_C(args):
    o, s = args
    sys.setrecursionlimit(1_000_000)
    goals = orders()[o]
    P = Params(size=13, n_points=C_N)
    row = dict(order=o, goals=goals, seed=s)
    for name, kw in (("ours", dict(mode="hier")), ("ours-no-memory", dict(mode="hier", memory=False)),
                     ("flat", dict(mode="flat"))):
        recs, fin, secs = run_agent(P, s, goals, **kw)
        row[name] = dict(records=recs, finished=fin, seconds=secs)
    row["contingent"] = dict(records=contingent_sequence(P, s, goals))
    return row


def jobs_C(seeds):
    return [(o, s) for o in range(C_ORDERS) for s in range(seeds)]


# ------------------------------------------------------------------ D
D_NS = (6, 10)
D_GOALS = 20


def job_D(args):
    N, s = args
    rng = random.Random(1000 + s)
    goals = [rng.choice(GOAL_ITEMS) for _ in range(D_GOALS)]
    P = Params(size=13, n_points=N)
    row = dict(N=N, seed=s, goals=goals)
    for name, kw in (("ours", dict(mode="hier")), ("ours-no-memory", dict(mode="hier", memory=False)),
                     ("oracle", dict(mode="hier", oracle=True))):
        recs, fin, secs = run_agent(P, s, goals, **kw)
        row[name] = dict(records=recs, finished=fin, seconds=secs)
    return row


def jobs_D(seeds):
    return [(N, s) for N in D_NS for s in range(seeds)]


# ------------------------------------------------------------------ main
EXPS = {"A": (job_A, jobs_A, ("size", "N", "seed", "goal")),
        "B": (job_B, jobs_B, ("N", "seed", "goal")),
        "C": (job_C, jobs_C, ("order", "seed")),
        "D": (job_D, jobs_D, ("N", "seed"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["A", "B", "C", "D"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    job, mk, key = EXPS[a.exp]
    jobs = mk(a.seeds)
    out = os.path.join(HERE, "results", f"exp{a.exp}.json")
    meta = dict(exp=a.exp, seeds=a.seeds, limit=LIMIT, map_known=True, exploration="count")
    rows = []
    if a.resume and os.path.exists(out):
        rows = json.load(open(out))["rows"]
        done = {tuple(r[k] for k in key) for r in rows}
        jobs = [j for j in jobs if tuple(j[:len(key)]) not in done]
    total, t0 = len(rows) + len(jobs), time.time()
    with Pool(a.procs, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(job, jobs):
            rows.append(row)
            rows.sort(key=lambda r: tuple(str(r[k]) for k in key))
            with open(out, "w") as f:
                json.dump(dict(meta=meta, rows=rows), f, ensure_ascii=False)
            print(f"[{len(rows)}/{total} {time.time() - t0:.0f}s]", {k: row[k] for k in key}, flush=True)


if __name__ == "__main__":
    main()
