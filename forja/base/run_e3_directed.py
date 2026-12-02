"""Acrescenta ao E3 a proposta com exploração dirigida (mapa conhecido e mapa aprendido)."""
import json, os, sys
from .agent import Agent
from .domain import Params, build_operators, generate

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results", "e3_contingente.json")
rows = json.load(open(path))
cache = {}
for row in rows:
    k, s, g = row["k"], row["seed"], row["goal"]
    if k not in cache:
        P = Params(size=13, n_points=k); cache[k] = (P, build_operators(P))
    P, ops = cache[k]
    from .env import Env
    w = generate(P, s)
    for name, kw in (("proposta-dirigida", dict(know_map=True, explore="directed")),):
        rec = Agent(P, seed=s, **kw).run(Env(w, ops), [g], max_steps=50_000).records[0]
        row[name] = dict(steps=rec.steps, explore=rec.explore_steps, plan_seconds=round(rec.plan_seconds, 3))
json.dump(rows, open(path, "w"), ensure_ascii=False)
print("ok", len(rows))
