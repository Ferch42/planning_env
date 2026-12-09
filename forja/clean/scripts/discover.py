"""Experiments B and C with places of contact discovered by perception (discover=True) instead of
given a priori. Same instances as experiments.py; writes results/expB_discover.json and
results/expC_discover.json.  Usage: python -m forja.clean.scripts.discover [--procs 4]"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

from ..experiments import C_GOALS, C_N, C_SIZE, agent
from ..world import GOALS, Params, generate, goal_sequence

HERE = os.path.dirname(os.path.dirname(__file__))


def job_B(args):
    N, s, g = args
    P = Params(size=13, n_points=N)
    content = generate(P, s, g)
    row = dict(N=N, seed=s, goal=g)
    for name, kw in (("hknp", dict(planner="hknp", discover=True)),
                     ("flat", dict(planner="flat", discover=True))):
        row[name] = agent(P, content, [g], s, **kw)
    return row


def job_C(args):
    (s,) = args
    P = Params(size=C_SIZE, n_points=C_N)
    content = generate(P, s)
    goals = goal_sequence(content, 1000 + s, C_GOALS)
    row = dict(seed=s, goals=goals)
    for name, kw in (("hknp", dict(planner="hknp", discover=True)),
                     ("hknp-no-memory", dict(planner="hknp", memory=False, discover=True))):
        row[name] = agent(P, content, goals, s, **kw)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        B = pool.map(job_B, [(N, s, g) for N in range(2, 7) for s in range(10) for g in GOALS])
        json.dump(dict(rows=B), open(os.path.join(HERE, "results", "expB_discover.json"), "w"))
        C = pool.map(job_C, [(s,) for s in range(10)])
        json.dump(dict(rows=C), open(os.path.join(HERE, "results", "expC_discover.json"), "w"))


if __name__ == "__main__":
    main()
