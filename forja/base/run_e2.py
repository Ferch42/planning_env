"""E2: several goals in the same world. One variant per process, so variants run in parallel.

Usage: python -m forja.base.run_e2 <variant> [n_seeds]
Variants: hier, hier-directed, no-memory, random-explore, flat, oracle, kreplan, kreplan-map, hier-directed-map
Writes results/e2_<variant>.json with the per-goal records of every world.
"""
import json
import os
import random
import sys
import time

from .agent import Agent
from .domain import GOAL_ITEMS, Params, build_operators, generate
from .env import Env

VARIANTS = {
    "hier": dict(mode="hier"),
    "hier-directed": dict(mode="hier", explore="directed"),
    "no-memory": dict(mode="hier", memory=False),
    "random-explore": dict(mode="hier", explore="random"),
    "flat": dict(mode="flat"),
    "oracle": dict(mode="hier", oracle=True),
    # K-replanner (Bonet & Geffner 2011): optimistic assumptions on unknown point contents
    "kreplan": dict(mode="kreplan"),                                   # routes only over H, like ours
    "kreplan-map": dict(mode="kreplan", know_map=True),                # knows T_X (its natural setting)
    "hier-directed-map": dict(mode="hier", explore="directed", know_map=True),  # ours, same map knowledge
}


def main(name, n_seeds=10, size=13, n_goals=15, max_steps=30_000):
    P = Params(size=size)
    ops = build_operators(P)
    rng = random.Random(123)
    goals = [rng.choice(GOAL_ITEMS) for _ in range(n_goals)]
    out = dict(variant=name, goals=goals, size=size, worlds=[])
    path = os.path.join(os.path.dirname(__file__), "results", f"e2_{name}.json")
    for s in range(n_seeds):
        t0 = time.time()
        res = Agent(P, seed=s, **VARIANTS[name]).run(Env(generate(P, s), ops), goals, max_steps=max_steps)
        out["worlds"].append(dict(seed=s, finished=res.finished, seconds=round(time.time() - t0, 2),
                                  records=[dict(goal=r.goal, steps=r.steps, explore=r.explore_steps,
                                                calls=r.plan_calls, plan_seconds=round(r.plan_seconds, 3),
                                                generated=r.generated) for r in res.records]))
        json.dump(out, open(path, "w"))
        print(name, s, res.finished, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
