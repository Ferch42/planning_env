"""Experiments A, B and C.

Common to all: 13x13 grid unless stated, radius 2, capacity 4, start (0,0), workshop at the centre,
map known, 10 seeds (world s = generate(P, s, require)), the 5 goal items.
Planning effort = search nodes expanded (+ BFS expansions for routes, stored apart as "nav").

A  Separation. Content of every point known; ONE planning call from the start.
   hknp vs flat, same cost required. Grid 13/19/25/31 with N = 6, and N = 8/12/16 on 13x13.
   The world guarantees all 6 resources.
B  Growing hidden part. One goal per instance, N = 2..8 points. hknp, flat and oracle run the
   agent loop; contingent computes one strong policy over the primitive actions (only for the
   N given in --contingent-ns) and executes it.
   The world guarantees only the resources of the goal's cheapest recipe (GOAL_REQUIRE).
C  Sequence of 20 goals in the same world, N = 5, goals drawn with Random(1000 + seed).
   hknp, hknp without memory, flat, oracle; contingent re-plans each goal from what it knows.
   The world guarantees the resources of the cheapest recipe of every goal item
   (wood, stone, iron, coal), so every goal of the sequence is achievable.

Usage: python -m forja.clean.experiments A|B|C [--seeds 10] [--procs 4] [--resume]
       [--contingent-ns 2,3,4,5,6,7]
Writes forja/clean/results/exp{A,B,C}.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import resource
import time
from dataclasses import asdict
from multiprocessing import Pool

from ..base.domain import GOAL_ITEMS, GOAL_REQUIRE, ITEMS, RESOURCES, Params, generate, start
from .agent import run
from .planners import contingent, execute_policy, flat, hknp
from .world import IDX, INF, Model

HERE = os.path.dirname(__file__)
MEM_GB = 4.0                       # per-process memory cap (contingent only needs it)
WALL = 4 * 3600.0                  # per contingent search
CONTINGENT_NS = (2, 3, 4)


def cap_memory(gb=MEM_GB):
    lim = int(gb * 2**30)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))


def empty_inv():
    return tuple([0] * len(ITEMS))


def agent(P, content, goals, seed, **kw):
    t0 = time.time()
    recs, ok = run(P, content, goals, seed=seed, **kw)
    return dict(records=[asdict(r) for r in recs], finished=ok, seconds=round(time.time() - t0, 3))


def contingent_sequence(P, content, goals, require):
    """The contingent planner over a sequence of goals: it keeps its place, load and knowledge."""
    M = Model(P, require=require, guarantee=True)
    s = (start(P), empty_inv(), M.initial({p: content[p] for p in M.visible(start(P))}))
    out = []
    for g in goals:
        try:
            pol = contingent(M, s[0], s[1], s[2], g, timeout=WALL)
        except MemoryError:
            out.append(dict(goal=g, exists=None, stopped_by="memory"))
            break
        rec = dict(goal=g, exists=pol.exists, worst=pol.cost if pol.exists else None, expanded=pol.expanded,
                   states=pol.states, seconds=round(pol.seconds, 3))
        if not pol.exists:
            rec["stopped_by"] = "wall"
            out.append(rec)
            break
        rec["steps"], s = execute_policy(M, pol, s, g, content)
        inv = list(s[1])
        inv[IDX[g]] -= 1                                    # delivered, as in the agent loop
        s = (s[0], tuple(inv), s[2])
        out.append(rec)
    return out


# ---------------------------------------------------------------- A
def job_A(args):
    size, N, s, g = args
    P = Params(size=size, n_points=N)
    w = generate(P, s)
    dom = tuple(frozenset([o]) for o in w.content)
    row = dict(size=size, N=N, seed=s, goal=g)
    for name, fn in (("hknp", hknp), ("flat", flat)):
        r = fn(Model(P), start(P), empty_inv(), dom, g)
        row[name] = dict(cost=r.cost, expanded=r.expanded, nav=r.nav, seconds=round(r.seconds, 3))
    assert row["hknp"]["cost"] == row["flat"]["cost"], row
    return row


def jobs_A(seeds, args):
    out = [(n, 6, s, g) for n in (13, 19, 25, 31) for s in range(seeds) for g in GOAL_ITEMS]
    return out + [(13, N, s, g) for N in (8, 12, 16) for s in range(seeds) for g in GOAL_ITEMS]


# ---------------------------------------------------------------- B
def job_B(args):
    N, s, g, with_contingent = args
    cap_memory()
    P = Params(size=13, n_points=N)
    req = GOAL_REQUIRE[g]
    w = generate(P, s, req)
    row = dict(N=N, seed=s, goal=g, require=list(req))
    for name, kw in (("hknp", dict(planner="hknp")), ("flat", dict(planner="flat")),
                     ("oracle", dict(planner="hknp", oracle=True))):
        row[name] = agent(P, w.content, [g], s, **kw)
    if with_contingent:
        row["contingent"] = contingent_sequence(P, w.content, [g], req)[0]
    return row


def jobs_B(seeds, args):
    cns = {int(x) for x in args.contingent_ns.split(",")} if args.contingent_ns else set(CONTINGENT_NS)
    return [(N, s, g, N in cns) for N in range(2, 9) for s in range(seeds) for g in GOAL_ITEMS]


# ---------------------------------------------------------------- C
C_N = 5
C_REQUIRE = tuple(sorted({t for g in GOAL_ITEMS for t in GOAL_REQUIRE[g]}))


def goal_sequence(s, n=20):
    rng = random.Random(1000 + s)
    return [rng.choice(GOAL_ITEMS) for _ in range(n)]


def job_C(args):
    (s,) = args
    cap_memory(6.0)
    P = Params(size=13, n_points=C_N)
    w = generate(P, s, C_REQUIRE)
    goals = goal_sequence(s)
    row = dict(seed=s, goals=goals)
    for name, kw in (("hknp", dict(planner="hknp")), ("hknp-no-memory", dict(planner="hknp", memory=False)),
                     ("flat", dict(planner="flat")), ("oracle", dict(planner="hknp", oracle=True))):
        row[name] = agent(P, w.content, goals, s, **kw)
    row["contingent"] = dict(records=contingent_sequence(P, w.content, goals, C_REQUIRE))
    return row


def jobs_C(seeds, args):
    return [(s,) for s in range(seeds)]


# ---------------------------------------------------------------- runner
EXPS = {"A": (job_A, jobs_A, ("size", "N", "seed", "goal")),
        "B": (job_B, jobs_B, ("N", "seed", "goal")),
        "C": (job_C, jobs_C, ("seed",))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--contingent-ns", default="", help="B: values of N where the contingent planner runs")
    a = ap.parse_args()
    job, make, key = EXPS[a.exp]
    jobs = make(a.seeds, a)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"exp{a.exp}.json")
    rows = json.load(open(out))["rows"] if a.resume and os.path.exists(out) else []
    done = {tuple(r[k] for k in key) for r in rows}
    jobs = [j for j in jobs if tuple(j[:len(key)]) not in done]
    meta = dict(exp=a.exp, seeds=a.seeds, mem_gb=MEM_GB, wall=WALL)
    total, t0 = len(rows) + len(jobs), time.time()
    with Pool(a.procs, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(job, jobs):
            rows.append(row)
            rows.sort(key=lambda r: tuple(str(r[k]) for k in key))
            with open(out, "w") as f:
                json.dump(dict(meta=meta, rows=rows), f)
            print(f"[{len(rows)}/{total} {time.time() - t0:.0f}s]", {k: row[k] for k in key}, flush=True)


if __name__ == "__main__":
    main()
