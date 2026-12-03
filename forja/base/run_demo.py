"""Primeira rodada do E1 (tamanho) e do E2 (várias metas).  Uso: python -m forja.base.run_demo"""
from __future__ import annotations

import os
import random
import statistics as st
import time

from .agent import Agent
from .domain import GOAL_ITEMS, Params, build_operators, generate
from .env import Env
from .planner import goal_item, search

OUT = os.path.join(os.path.dirname(__file__), "results")


def e1(sizes=(13, 19, 25, 31), seeds=range(5), goal="iron_pickaxe", limit=1_500_000, fixed_points=False):
    """Mundo e mapa conhecidos (oráculo): custo de planejar a meta mais funda a partir do início.

    fixed_points=False: regiões 6x6, o número de pontos cresce com a área.
    fixed_points=True : sempre 2x2 regiões (16 pontos), só a grade cresce.
    """
    rows = []
    for n in sizes:
        P = Params(size=n, region=n // 2) if fixed_points else Params(size=n)
        ops = build_operators(P)
        for s in seeds:
            env = Env(generate(P, s), ops)
            ag = Agent(P, oracle=True)
            x, obs = env.reset()
            ag._reset_memory(env, obs)
            for mode in ("hier", "flat"):
                r = search(x, ag.pi, goal_item(goal, P.capacity), ops, ag.H, mode, limit)
                rows.append(dict(size=n, seed=s, mode=mode, expanded=r.expanded, generated=r.generated,
                                 seconds=r.seconds, cost=r.cost, complete=r.complete))
    return rows


def e2(size=13, seeds=range(10), n_goals=15, max_steps=30_000):
    P = Params(size=size)
    ops = build_operators(P)
    rng = random.Random(123)
    goals = [rng.choice(GOAL_ITEMS) for _ in range(n_goals)]
    variants = {
        "hier": dict(mode="hier"),
        "hier sem memória": dict(mode="hier", memory=False),
        "hier explor. aleatória": dict(mode="hier", explore="random"),
        "achatado": dict(mode="flat"),
        "oráculo": dict(mode="hier", oracle=True),
    }
    out = {}
    for name, kw in variants.items():
        runs = []
        t0 = time.time()
        for s in seeds:
            res = Agent(P, seed=s, **kw).run(Env(generate(P, s), ops), goals, max_steps=max_steps)
            runs.append(res)
        out[name] = (runs, time.time() - t0)
    return goals, out


def _print_e1(rows):
    for n in sorted({r["size"] for r in rows}):
        line = f"  grade {n:>2}:"
        for mode in ("hier", "flat"):
            rs = [r for r in rows if r["size"] == n and r["mode"] == mode]
            line += (f"  {mode}: {st.mean(r['generated'] for r in rs):>10,.0f} nós gerados,"
                     f" {st.mean(r['seconds'] for r in rs):6.2f} s"
                     f"{'' if all(r['complete'] for r in rs) else ' (estourou)'}")
        print(line)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows_dens = e1(sizes=(13, 19, 25, 31))
    rows_fixed = e1(sizes=(13, 19, 25, 31, 37), fixed_points=True)
    for rows, tag in ((rows_dens, "pontos proporcionais à área"), (rows_fixed, "16 pontos fixos")):
        print(f"E1: planejar 'iron_pickaxe' com o mundo conhecido, média de 5 mundos; {tag}")
        _print_e1(rows)

    print("\nE2: grade 13, 15 metas, 10 mundos")
    goals, out = e2()
    print("  metas:", " ".join(goals))
    for name, (runs, secs) in out.items():
        fin = sum(r.finished for r in runs)
        steps = [[rec.steps for rec in r.records] for r in runs]
        first = st.mean(s[0] for s in steps)
        later = st.mean(st.mean(s[5:]) for s in steps if len(s) > 5)
        expl = st.mean(sum(rec.explore_steps for rec in r.records) for r in runs)
        print(f"  {name:<24} terminou {fin}/10 | 1ª meta {first:7.1f} passos | metas 6-15 {later:6.1f} passos"
              f" | exploração total {expl:7.1f} | {secs:6.1f} s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        ax = axes[0]
        for rr, tag, ls in ((rows_dens, "pontos ∝ área", "--"), (rows_fixed, "16 pontos", "-")):
            for mode, lab in (("hier", "hierárquica"), ("flat", "achatada")):
                xs = sorted({r["size"] for r in rr})
                ys = [st.mean(r["generated"] for r in rr if r["size"] == n and r["mode"] == mode) for n in xs]
                ax.plot(xs, ys, marker="o", ls=ls, label=f"{lab}, {tag}")
        ax.set_yscale("log"); ax.set_xlabel("lado da grade"); ax.set_ylabel("nós gerados (log)")
        ax.set_title("E1: planejar com mundo conhecido"); ax.legend()
        ax = axes[1]
        for name, (runs, _) in out.items():
            cum = [st.mean(sum(r.records[i].steps for i in range(k + 1)) for r in runs if len(r.records) > k)
                   for k in range(len(goals))]
            ax.plot(range(1, len(goals) + 1), cum, marker=".", label=name)
        ax.set_xlabel("índice da meta"); ax.set_ylabel("passos acumulados"); ax.set_title("E2: grade 13, 10 mundos")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = os.path.join(OUT, "demo_e1_e2.png")
        fig.savefig(path, dpi=150)
        print("\nfigura:", path)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
