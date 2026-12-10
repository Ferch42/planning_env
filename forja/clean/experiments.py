"""Experiments A, B and C.

Common to all: 13x13 grid unless stated, radius 2, capacity 4, start (0,0), workshop at the centre,
map known to Flat, Contingent and Optimal; HKNP builds it (buffer H) in B and C, 10 seeds. Worlds: generate(P, seed, goal) draws every point uniformly and draws again
until the goal is achievable. Planning effort = search nodes expanded; the BFS expansions for
routes are stored apart as "nav". No planner uses a heuristic or pruning.

A  Separation. Content of every point known; ONE planning call from the start, empty inventory.
   Both plan over the whole map. A_partial (not in the paper): HKNP plans over the buffer H built
   by its count-based exploration (rounds of 20 moves) until a plan exists over H; Flat over the
   whole map.
   hknp vs flat; flat finds the shortest plan, hknp (BFS) the one with fewest operators. Grid 13/19/25/31 with N = 6, and N = 4/8/16/32/64/100 on 31x31.
B  Growing hidden part. One goal per instance, N = 2..6 points. hknp, flat and oracle run the
   agent loop; contingent computes one strong policy (only for the N in --contingent-ns) and
   executes it. The contingent planner is told that the goal is achievable.
C  Sequence of 20 goals in the same world, 31x31 grid, N = 36 points (several sources of each
   resource, so knowing more keeps paying off). The world is drawn until some goal item is
   achievable; the goals are drawn among the achievable ones (Random(1000 + seed)).
   hknp, hknp without memory (forgets what it learned at every goal: the effect of learning),
   and the optimum (the agent knowing every content from the start, planning with hknp_ucs). Neither flat
   (same steps as hknp, only more planning) nor contingent (optimal in the worst case, learns
   nothing across goals, and does not fit at this size) is run here.

Usage: python -m forja.clean.experiments A|B|B_agents|C [--seeds 10] [--procs 4] [--resume]
       (B_agents: B without the contingent planner, written to expB_agents.json)
       [--contingent-ns 2,3,4,5]
Writes forja/clean/results/exp{A,B,C}.json.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from dataclasses import asdict
from multiprocessing import Pool

from .agent import run
from .planners import contingent, execute_policy, flat, hknp
import random

from .world import GOALS, MOVES, Model, Params, Sim, add, generate, goal_sequence

HERE = os.path.dirname(__file__)
MEM_GB = 6.0                       # per-process memory cap
WALL = 4 * 3600.0                  # per contingent search
CONTINGENT_NS = (2, 3, 4, 5, 6)
C_SIZE, C_N, C_GOALS = 31, 36, 20


def cap_memory(gb=MEM_GB):
    lim = int(gb * 2**30)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))


def agent(P, content, goals, seed, **kw):
    t0 = time.time()
    recs, ok = run(P, content, goals, seed=seed, **kw)
    return dict(records=[asdict(r) for r in recs], finished=ok, seconds=round(time.time() - t0, 3))


def contingent_sequence(P, content, goals):
    """The contingent planner over a sequence of goals: it keeps its cell, load and knowledge."""
    M = Model(P, guarantee=True)
    cell, inv = M.start, 0
    dom = M.initial({p: content[p] for p in M.visible[cell]})
    out = []
    for g in goals:
        try:
            pol = contingent(M, cell, inv, dom, g, timeout=WALL)
        except MemoryError:
            out.append(dict(goal=g, exists=None, stopped_by="memory"))
            break
        rec = dict(goal=g, exists=pol.exists, worst=pol.cost if pol.exists else None,
                   expanded=pol.expanded, states=pol.states, seconds=round(pol.seconds, 3))
        if not pol.exists:
            rec["stopped_by"] = "wall"
            out.append(rec)
            break
        rec["steps"], cell, inv, dom = execute_policy(M, pol, cell, inv, dom, g, content)
        inv = add(inv, g, -1)                                 # delivered, as in the agent loop
        out.append(rec)
    return out


# ---------------------------------------------------------------- A
def explored_buffer(P, content, seed, dom, goal, T=20):
    """The buffer H that HKNP builds with its count-based exploration, in rounds of T moves, until
    it can find a plan over H (used in experiment A: HKNP plans over this partial map, Flat over
    the whole map)."""
    M, sim, rng, tried = Model(P), Sim(P, content), random.Random(seed), {}
    M.H = {}
    while True:
        for _ in range(T):
            x = M.cid(sim.x)
            a = min(MOVES, key=lambda m: (tried.get((x, m), 0), rng.random()))
            tried[(x, a)] = tried.get((x, a), 0) + 1
            sim.step(a)
            M.add_transition(x, a, M.cid(sim.x))
        probe = Model(P)
        probe.H = M.H
        if hknp(probe, probe.start, 0, dom, goal).actions is not None:
            return M.H


def job_A(args, partial=False):
    size, N, s, g = args
    P = Params(size=size, n_points=N)
    content = generate(P, s, g)
    M0 = Model(P)
    dom = M0.update(M0.full, dict(enumerate(content)))
    row = dict(size=size, N=N, seed=s, goal=g)
    H = explored_buffer(P, content, s, dom, g) if partial else None
    for name, fn in (("hknp", hknp), ("flat", flat)):
        M = Model(P)
        if name == "hknp" and partial:
            M.H = H                                  # A_partial: HKNP over its explored H, Flat over the map
        r = fn(M, M.start, 0, dom, g)
        row[name] = dict(cost=r.cost, expanded=r.expanded, nav=r.nav, seconds=round(r.seconds, 3))
    if partial:
        row["map_states"] = len(set(H) | {v for e in H.values() for _, v in e})
    assert row["hknp"]["cost"] >= row["flat"]["cost"], row      # BFS: fewest operators, not steps
    return row


def job_A_partial(args):
    return job_A(args, partial=True)


def jobs_A(seeds, args):
    out = [(n, 6, s, g) for n in (13, 19, 25, 31) for s in range(seeds) for g in GOALS]
    return out + [(31, N, s, g) for N in (4, 8, 16, 32, 64, 100) for s in range(seeds) for g in GOALS]


# ---------------------------------------------------------------- B
def job_B(args):
    N, s, g, with_contingent = args
    cap_memory()
    P = Params(size=13, n_points=N)
    content = generate(P, s, g)
    row = dict(N=N, seed=s, goal=g, content=content)
    for name, kw in (("hknp", dict(planner="hknp", learn_map=True)), ("flat", dict(planner="flat")),
                     ("oracle", dict(planner="hknp_ucs", oracle=True))):
        row[name] = agent(P, content, [g], s, **kw)
    if with_contingent:
        row["contingent"] = contingent_sequence(P, content, [g])[0]
    return row


def job_B_agents(args):
    """Experiment B without the contingent planner (written to expB_agents.json)."""
    return job_B(args[:3] + (False,))


def jobs_B(seeds, args):
    cns = {int(x) for x in args.contingent_ns.split(",")} if args.contingent_ns else set(CONTINGENT_NS)
    return [(N, s, g, N in cns) for N in range(2, 7) for s in range(seeds) for g in GOALS]


# ---------------------------------------------------------------- C
def job_C(args):
    (s,) = args
    cap_memory()
    P = Params(size=C_SIZE, n_points=C_N)
    content = generate(P, s)
    goals = goal_sequence(content, 1000 + s, C_GOALS)
    row = dict(seed=s, content=content, goals=goals)
    for name, kw in (("hknp", dict(planner="hknp", learn_map=True)),
                     ("hknp-no-memory", dict(planner="hknp", memory=False, learn_map=True)),
                     ("optimal", dict(planner="hknp_ucs", oracle=True))):
        row[name] = agent(P, content, goals, s, **kw)
    return row


def jobs_C(seeds, args):
    return [(s,) for s in range(seeds)]


# ---------------------------------------------------------------- runner
EXPS = {"A": (job_A, jobs_A, ("size", "N", "seed", "goal")),
        "A_partial": (job_A_partial, jobs_A, ("size", "N", "seed", "goal")),
        "B": (job_B, jobs_B, ("N", "seed", "goal")),
        "B_agents": (job_B_agents, jobs_B, ("N", "seed", "goal")),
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
