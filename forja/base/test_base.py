"""Testes do Forja-base.  Uso: python -m forja.base.test_base"""
from __future__ import annotations

import random

from .agent import Agent
from .domain import MOVES, GOAL_ITEMS, Params, actions, build_operators, generate, workshop
from .env import Env
from .knowledge import EMPTY, Updater, build_rules, consistent
from .planner import goal_item, search

P = Params(size=13)
OPS = build_operators(P)


def test_operators_unique_in_complete_world(seeds=range(5)):
    """Num mundo completo, no máximo um operador por transição de evento é aplicável."""
    for s in seeds:
        env = Env(generate(P, s), OPS)
        rng = random.Random(s)
        for _ in range(2000):
            for (xe, ae), lst in OPS.items():
                if xe == env.x:
                    n = sum(1 for op in lst if op.pre_pos <= env.c and not (op.pre_neg & env.c))
                    assert n <= 1, (xe, ae, n)
            env.step(rng.choice(actions(P)))


def test_knowledge_stays_consistent(seeds=range(5)):
    """Premissa da qualificação: se Π ⊆ c, Δ mantém Π ⊆ c."""
    upd = Updater(build_rules(P))
    for s in seeds:
        env = Env(generate(P, s), OPS)
        x, obs = env.reset()
        pi = upd.delta(EMPTY, obs)
        rng = random.Random(s)
        acts = actions(P)
        for _ in range(3000):
            # perto da oficina, tenta fabricar e descartar; nos pontos, coletar
            a = rng.choice(acts)
            x, obs, _ = env.step(a)
            pi = upd.delta(pi, obs)
            assert consistent(pi, env.c), s


def test_inference_rule_r4():
    """Se 4 das 5 opções de um ponto são falsas, a quinta é deduzida."""
    upd = Updater(build_rules(P))
    from .domain import option_prop, OPTIONS
    p = 0
    neg = frozenset(option_prop(p, o) for o in OPTIONS if o != "iron")
    pi = upd.delta(EMPTY, (frozenset(), neg))
    assert option_prop(p, "iron") in pi[0]


def test_plans_reach_goal_and_hier_equals_flat(seeds=range(4)):
    """Com o mundo conhecido (oráculo), hierárquica e achatada acham o mesmo custo,
    e o plano executado no ambiente atinge a meta."""
    for s in seeds:
        world = generate(P, s)
        for g in GOAL_ITEMS:
            costs = []
            for mode in ("hier", "flat"):
                env = Env(world, OPS)
                ag = Agent(P, mode=mode, oracle=True)
                x, obs = env.reset()
                ag._reset_memory(env, obs)
                r = search(x, ag.pi, goal_item(g, P.capacity), OPS, ag.H, mode)
                assert r.actions is not None, (s, g, mode)
                for a in r.actions:
                    env.step(a)
                assert env.inventory().get(g, 0) >= 1, (s, g, mode)
                costs.append(r.cost)
            assert costs[0] == costs[1], (s, g, costs)


def test_agent_solves_goal_sequence(seeds=range(3)):
    rng = random.Random(0)
    goals = [rng.choice(GOAL_ITEMS) for _ in range(8)]
    for s in seeds:
        world = generate(P, s)
        for kw in (dict(mode="hier"), dict(mode="flat"), dict(mode="hier", memory=False),
                   dict(mode="hier", explore="random")):
            res = Agent(P, seed=s, **kw).run(Env(world, OPS), goals, max_steps=20_000, check=True)
            assert res.finished, (s, kw)
            assert len(res.records) == len(goals)


if __name__ == "__main__":
    for f in (test_operators_unique_in_complete_world, test_knowledge_stays_consistent,
              test_inference_rule_r4, test_plans_reach_goal_and_hier_equals_flat,
              test_agent_solves_goal_sequence):
        f()
        print("ok", f.__name__)


def test_kreplanner_meets_goals_and_replans_on_refuted_assumptions():
    """K-replanner (optimistic assumptions on point contents) reaches its goals with a known map."""
    P = Params(size=13, n_points=8)
    ops = build_operators(P)
    for s in range(2):
        a = Agent(P, seed=s, mode="kreplan", know_map=True)
        r = a.run(Env(generate(P, s), ops), ["iron_pickaxe", "lantern"], check=True)
        assert r.finished and len(r.records) == 2


def test_contingent_any_agrees_with_optimal_and_executes():
    from .contingent import ContingentForja
    P = Params(size=13, n_points=6)
    for g in ("ladder", "furnace"):
        w = generate(P, 1)
        C = ContingentForja(P, guarantee=True)
        d0 = C.initial_beliefs(w.content)[0]
        ro, ra = C.plan(d0, g, limit=2_000_000, timeout=1e9), C.plan_any(d0, g, limit=2_000_000, timeout=1e9)
        assert ro.exists and ra.exists and ra.cost >= ro.cost
        assert C.execute(ra, d0, g, w.content) <= ra.cost
