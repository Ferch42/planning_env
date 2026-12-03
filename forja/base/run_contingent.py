"""E3: contingent formulation vs the proposed agent and the K-replanner (known map).

For each number of points k, seed and goal (one goal, from the start):
  C-ótimo     strong policy with the best worst-case cost (with the generator guarantee)
  C-qualquer  any strong policy, greedy AND/OR DFS (with the guarantee)
  (Without the generator guarantee no strong policy exists: the world where every point is
   empty is consistent with I. This is argued analytically, not searched.)
  proposta / proposta-dirigida   the thesis agent (count / frontier-directed exploration), known map
  k-replanner same search with optimistic assumptions, replans when one is refuted
  oráculo     knows everything

Budgets are deterministic: each contingent search may expand at most LIMIT nodes. A wall-clock
limit exists only as a safety net and is reported separately ("wall"), so the solved counts do not
depend on machine load. No instance is skipped. Instances run in parallel, one per process.

Usage: python -m forja.base.run_contingent [--seeds 10] [--limit 20000000] [--procs 3] [--out file]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

from .agent import Agent
from .contingent import ContingentForja
from .domain import GOAL_ITEMS, Params, build_operators, generate
from .env import Env

KS = (6, 8, 10, 12, 16)
GOALS = GOAL_ITEMS
ARGS = None


def contingent(fn, d0, g, limit, wall):
    r = fn(d0, g, limit=limit, timeout=wall)
    out = dict(exists=r.exists, worst=r.cost if r.exists else None, policy=r.policy_nodes,
               expanded=r.expanded, generated=r.generated, states=r.states, seconds=round(r.seconds, 3))
    if r.exists is None:
        out["stopped_by"] = "nodes" if r.expanded > limit else "wall"
    return out, r


def run_instance(job):
    k, s, g, limit, wall, kre_limit = job
    sys.setrecursionlimit(1_000_000)
    P = Params(size=13, n_points=k)
    ops = build_operators(P)
    w = generate(P, s)
    row = dict(k=k, seed=s, goal=g)
    C = ContingentForja(P, guarantee=True)
    d0 = C.initial_beliefs(w.content)[0]
    for name, fn in (("C-ótimo", C.plan), ("C-qualquer", C.plan_any)):
        out, r = contingent(fn, d0, g, limit, wall)
        out["realized"] = C.execute(r, d0, g, w.content) if r.exists else None
        row[name] = out
    for name, kw in (("proposta", dict(know_map=True)),
                     ("proposta-dirigida", dict(know_map=True, explore="directed")),
                     ("k-replanner", dict(know_map=True, mode="kreplan", plan_limit=kre_limit)),
                     ("oráculo", dict(oracle=True))):
        t0 = time.time()
        a = Agent(P, seed=s, **kw)
        rec = a.run(Env(w, ops), [g], max_steps=50_000).records[0]
        row[name] = dict(steps=rec.steps, explore=rec.explore_steps, calls=rec.plan_calls,
                         expanded=rec.expanded, generated=rec.generated,
                         plan_seconds=round(rec.plan_seconds, 3), seconds=round(time.time() - t0, 3),
                         plan_at_start=rec.explore_steps == 0)
        if name == "k-replanner":
            row[name]["replans"] = getattr(a, "replans", 0)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--limit", type=int, default=20_000_000, help="max expansions per contingent search")
    ap.add_argument("--wall", type=float, default=3600.0, help="safety wall-clock limit per search (s)")
    ap.add_argument("--kre-limit", type=int, default=20_000_000, help="K-replanner node limit per plan call")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="skip instances already in --out (same budgets)")
    ap.add_argument("--ks", type=str, default=",".join(map(str, KS)))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "e3_contingente.json"))
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",")]
    jobs = [(k, s, g, a.limit, a.wall, a.kre_limit) for k in ks for g in GOALS for s in range(a.seeds)]
    jobs.sort(key=lambda j: j[0])                       # cheap instances first
    meta = dict(seeds=a.seeds, limit=a.limit, wall=a.wall, kre_limit=a.kre_limit, ks=ks, procs=a.procs)
    rows = []
    if a.resume and os.path.exists(a.out):
        old = json.load(open(a.out))
        if isinstance(old, dict) and old.get("meta", {}).get("limit") == a.limit and old["meta"].get("kre_limit") == a.kre_limit:
            rows = old["rows"]
            done = {(r["k"], r["seed"], r["goal"]) for r in rows}
            jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done]
            print(f"resuming: {len(rows)} done, {len(jobs)} to go", flush=True)
    total = len(rows) + len(jobs)
    t0 = time.time()
    with Pool(a.procs, maxtasksperchild=1) as pool:     # fresh process per instance: memory is returned
        for row in pool.imap_unordered(run_instance, jobs):
            rows.append(row)
            rows.sort(key=lambda r: (r["k"], GOALS.index(r["goal"]), r["seed"]))
            print(f"[{len(rows)}/{total} {time.time()-t0:.0f}s]", row["k"], row["goal"], row["seed"],
                  {m: (row[m]["exists"], row[m]["expanded"], row[m]["seconds"]) for m in ("C-ótimo", "C-qualquer")},
                  "ours", row["proposta-dirigida"]["steps"], "kre", row["k-replanner"]["steps"], flush=True)
            with open(a.out, "w") as f:
                json.dump(dict(meta=meta, rows=rows), f, ensure_ascii=False)


if __name__ == "__main__":
    main()
