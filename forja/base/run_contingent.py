"""E3: formulação contingente contra a proposta, com o mapa conhecido.

Para cada número de pontos k, semente e meta (uma meta, a partir do início):
  C-ótimo    política forte de menor custo no pior caso (com a garantia do gerador)
  C-qualquer alguma política forte, busca gulosa (com a garantia)
  C-sem      existe política forte sem a garantia do gerador?
  proposta   agente da tese (planeja com o que Π sabe; senão explora), com o mapa conhecido
  oráculo    conhece tudo

Uso: python -m forja.base.run_contingent [saida.json]
"""
from __future__ import annotations

import json
import os
import sys
import time

from .agent import Agent
from .contingent import ContingentForja
from .domain import PRODUCTS, Params, build_operators, generate
from .env import Env

KS = (4, 6, 8, 10, 12, 16)
SEEDS = range(5)
GOALS = ("tabua", "ferr_pedra", "lingote", "ferr_ferro")
TIMEOUT = 20.0


def main(out):
    rows = []
    dead = set()                  # (método, meta) que estouraram em todas as sementes de algum k
    for k in KS:
        P = Params(size=13, n_points=k)
        ops = build_operators(P)
        for g in GOALS:
            per = {"C-ótimo": 0, "C-qualquer": 0}
            for s in SEEDS:
                w = generate(P, s)
                row = dict(k=k, seed=s, goal=g)
                C = ContingentForja(P, guarantee=True)
                d0 = C.initial_beliefs(w.content)[0]
                for name, fn in (("C-ótimo", C.plan), ("C-qualquer", C.plan_any)):
                    if (name, g) in dead:
                        row[name] = dict(exists=None, skipped=True)
                        continue
                    r = fn(d0, g, timeout=TIMEOUT)
                    row[name] = dict(exists=r.exists, worst=r.cost if r.exists else None, policy=r.policy_nodes,
                                     expanded=r.expanded, generated=r.generated, states=r.states,
                                     seconds=round(r.seconds, 3),
                                     realized=C.execute(r, d0, g, w.content) if r.exists else None)
                    if r.exists is None:
                        per[name] += 1
                Cn = ContingentForja(P, guarantee=False)
                rn = Cn.plan_any(Cn.initial_beliefs(w.content)[0], g, timeout=TIMEOUT)
                row["C-sem"] = dict(exists=rn.exists, seconds=round(rn.seconds, 3), expanded=rn.expanded,
                                    generated=rn.generated)
                for name, kw in (("proposta", dict(know_map=True)),
                                 ("proposta-dirigida", dict(know_map=True, explore="directed")),
                                 ("oráculo", dict(oracle=True))):
                    t0 = time.time()
                    res = Agent(P, seed=s, **kw).run(Env(w, ops), [g], max_steps=50_000)
                    rec = res.records[0]
                    row[name] = dict(steps=rec.steps, explore=rec.explore_steps, calls=rec.plan_calls,
                                     expanded=rec.expanded, generated=rec.generated,
                                     plan_seconds=round(rec.plan_seconds, 3), seconds=round(time.time() - t0, 3),
                                     plan_at_start=rec.explore_steps == 0)
                rows.append(row)
                print(k, g, s, {m: (row[m].get("exists"), row[m].get("policy"), row[m].get("seconds"))
                                for m in ("C-ótimo", "C-qualquer", "C-sem")},
                      "proposta", row["proposta"]["steps"], "oráculo", row["oráculo"]["steps"], flush=True)
            for name, n in per.items():
                if n == len(SEEDS):
                    dead.add((name, g))
            with open(out, "w") as f:
                json.dump(rows, f, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results", "e3_contingente.json"))
