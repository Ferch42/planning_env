"""Adds the K-replanner to E3 (known map). Usage: python -m forja.base.run_e3_kreplan [e3_contingente.json]"""
import json
import os
import sys
import time

from .agent import Agent
from .domain import Params, build_operators, generate
from .env import Env

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results", "e3_contingente.json")
rows = json.load(open(path))
cache = {}
for row in rows:
    k, s, g = row["k"], row["seed"], row["goal"]
    if k not in cache:
        P = Params(size=13, n_points=k)
        cache[k] = (P, build_operators(P))
    P, ops = cache[k]
    t0 = time.time()
    a = Agent(P, seed=s, mode="kreplan", know_map=True)
    rec = a.run(Env(generate(P, s), ops), [g], max_steps=50_000).records[0]
    row["k-replanner"] = dict(steps=rec.steps, explore=rec.explore_steps, calls=rec.plan_calls, expanded=rec.expanded,
                              generated=rec.generated, plan_seconds=round(rec.plan_seconds, 3),
                              seconds=round(time.time() - t0, 3), replans=getattr(a, "replans", 0))
    print(k, g, s, row["k-replanner"], flush=True)
    json.dump(rows, open(path, "w"), ensure_ascii=False)
print("ok", len(rows))
