"""Agente: laço principal da qualificação (Algoritmo 5) com metas em sequência.

    se existe plano sobre (x, Π) com o grafo H: executa
    senão: ação exploratória (contagem: o par (x, a) menos executado; ou aleatória)

Variantes usadas como baselines e ablações:
    mode="hier"     busca hierárquica (proposta)
    mode="flat"     mesma informação, busca ação a ação
    mode="kreplan"  K-replanner (Bonet & Geffner 2011): busca hierárquica com suposições
                    otimistas sobre o conteúdo de pontos desconhecidos; replaneja quando
                    uma observação contradiz uma suposição do plano
    oracle=True     conhece c e TX (limite inferior de passos)
    memory=False    zera Π, H e contagens a cada meta
    explore="random"  exploração aleatória (versão da qualificação)
"""
from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .domain import MOVES, Params, actions, all_props, move
from .env import Env
from .knowledge import EMPTY, Updater, build_rules, consistent
from .planner import goal_item, search


@dataclass
class GoalRecord:
    goal: str
    steps: int                 # passos do ambiente até cumprir a meta
    explore_steps: int         # desses, quantos foram exploratórios
    plan_calls: int
    plan_seconds: float
    expanded: int
    generated: int = 0         # nós gerados, somando todas as buscas da meta
    known_points: int = -1     # pontos de coleta com conteúdo conhecido em Π ao cumprir a meta (só registro)


@dataclass
class RunResult:
    records: List[GoalRecord] = field(default_factory=list)
    total_steps: int = 0
    finished: bool = True


class Agent:
    def __init__(self, params: Params, mode="hier", explore="count", memory=True, oracle=False,
                 seed=0, use_inference=True, plan_limit=2_000_000, know_map=False):
        self.params = params
        self.mode, self.explore, self.memory, self.oracle = mode, explore, memory, oracle
        self.rng = random.Random(seed)
        self.updater = Updater(build_rules(params, use_inference))
        self.plan_limit = plan_limit
        self.know_map = know_map          # conhece T_X (o mapa), mas não o conteúdo dos pontos

    def _full_graph(self):
        n = self.params.size
        return {(i, j): {a: move(self.params, (i, j), a) for a in MOVES} for i in range(n) for j in range(n)}

    def _reset_memory(self, env: Env, obs):
        if self.oracle:
            c = env.c
            self.pi = (frozenset(c), frozenset(q for q in all_props(self.params) if q not in c))
            self.H = self._full_graph()
        else:
            self.pi = self.updater.delta(EMPTY, obs)
            self.H: Dict = self._full_graph() if self.know_map else {}
        self.counts: Dict = {}
        self.bfs_cache: Dict = {}

    def run(self, env: Env, goals: List[str], max_steps: int = 20_000, check=False, trace=None) -> RunResult:
        """trace: lista opcional; recebe um registro por passo (para visualização)."""
        x, obs = env.reset()
        self._reset_memory(env, obs)
        res = RunResult()
        steps = 0
        for g in goals:
            goal = goal_item(g, self.params.capacity)
            g_steps = g_explore = calls = expanded = generated = 0
            g_secs = 0.0
            plan: Optional[deque] = None
            assumed = frozenset()
            dirty = True
            while not goal(self.pi):
                if steps >= max_steps:
                    res.finished = False
                    res.total_steps = steps
                    return res
                if plan is None and dirty:
                    kre = self.mode == "kreplan"
                    r = search(x, self.pi, goal, env.ops, self.H, "hier" if kre else self.mode, self.plan_limit,
                               self.bfs_cache, assume=kre)
                    assumed = frozenset(q for q in r.final_pi[0] if q[0] == "has") - self.pi[0] if (kre and r.final_pi) else frozenset()
                    if trace is not None:
                        trace.append(dict(kind="plan", step=steps, x=x, pi=self.pi, goal=g, found=r.actions is not None,
                                          actions=r.actions, cost=r.cost, expanded=r.expanded, generated=r.generated,
                                          H={u: dict(v) for u, v in self.H.items()} if r.actions is not None else None))
                    calls += 1
                    g_secs += r.seconds
                    expanded += r.expanded
                    generated += r.generated
                    plan = deque(r.actions) if r.actions is not None else None
                    dirty = False
                explored = not plan
                if plan:
                    a = plan.popleft()
                    if not plan:
                        plan = None
                else:
                    a = self._explore(x, env)
                    g_explore += 1
                x2, obs, fired = env.step(a)
                if a in MOVES:
                    row = self.H.setdefault(x, {})
                    if row.get(a) != x2:
                        row[a] = x2
                        dirty = True
                        self.bfs_cache = {}
                    self.counts[(x, a)] = self.counts.get((x, a), 0) + 1
                pi2 = self.updater.delta(self.pi, obs) if not self.oracle else self._oracle_pi(env)
                if pi2 != self.pi:
                    dirty = True
                self.pi = pi2
                if plan and assumed and (assumed & self.pi[1]):
                    plan = None                       # an assumption was refuted: replan
                    self.replans = getattr(self, "replans", 0) + 1
                if check:
                    assert consistent(self.pi, env.c), "Π deixou de ser consistente com c"
                if trace is not None:
                    trace.append(dict(kind="step", x=x2, a=a, explore=explored, goal=g, pi=self.pi, obs=obs,
                                      event=fired.name if fired else None, inv=env.inventory(),
                                      plan_len=len(plan) if plan else 0))
                x = x2
                steps += 1
                g_steps += 1
            known = len({q[1] for q in self.pi[0] if q[0] in ("has", "empty")})
            res.records.append(GoalRecord(g, g_steps, g_explore, calls, g_secs, expanded, generated, known))
            env.deliver(g)
            obs = env.observe()
            if self.memory:
                self.pi = self.updater.delta(self.pi, obs) if not self.oracle else self._oracle_pi(env)
            else:
                self._reset_memory(env, obs)
        res.total_steps = steps
        return res

    def _oracle_pi(self, env: Env):
        c = env.c
        return (frozenset(c), frozenset(q for q in all_props(self.params) if q not in c))

    def _explore(self, x, env=None):
        """Ação exploratória.

        count    : par (x, a) menos executado (padrão)
        random   : ao acaso (versão da qualificação)
        directed : vai, por rotas conhecidas em H, até a célula mais próxima de onde se vê
                   um ponto de coleta ainda desconhecido em Π; sem rota, cai na contagem
        """
        moves = list(MOVES)
        if self.explore == "random":
            return self.rng.choice(moves)
        if self.explore == "directed" and env is not None:
            a = self._directed(x, env)
            if a is not None:
                return a
        return min(moves, key=lambda a: (self.counts.get((x, a), 0), self.rng.random()))

    def _directed(self, x, env):
        """Directed exploration.

        1. If a cell known in H lets the agent see an unknown point, go there.
        2. Otherwise (frontier exploration): among cells known in H that still have an
           untried move, pick the one minimising
               route length in H + distance from the cell behind the move to the nearest
               unknown point (minus the view radius),
           walk to it and take that move. Point locations are known; only their content is not.
        """
        from collections import deque
        from .domain import MOVES, OPTIONS, move, option_prop
        r = self.params.radius
        unknown = [pos for p, pos in enumerate(env.pts)
                   if not any(option_prop(p, o) in self.pi[0] for o in OPTIONS)]
        if not unknown:
            return None
        cheb = lambda c, u: max(abs(c[0] - u[0]), abs(c[1] - u[1]))
        target = lambda c: any(cheb(c, u) <= r for u in unknown)
        first, dist = {x: None}, {x: 0}
        q = deque([x])
        while q:
            u = q.popleft()
            if u != x and target(u):
                return first[u]
            for a, v in self.H.get(u, {}).items():
                if v not in first:
                    first[v] = a if u == x else first[u]
                    dist[v] = dist[u] + 1
                    q.append(v)
        best, choice = None, None
        for u, d in dist.items():
            tried = self.H.get(u, {})
            for a in MOVES:
                if a in tried:
                    continue
                v = move(self.params, u, a)
                if v == u:
                    continue
                score = d + 1 + max(0, min(cheb(v, w) for w in unknown) - r)
                if best is None or score < best:
                    best, choice = score, (u, a)
        if choice is None:
            return None
        u, a = choice
        return a if u == x else first[u]
