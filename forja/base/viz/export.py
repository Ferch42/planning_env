"""Exporta uma execução real do agente para a página de visualização.

Uso: python forja/base/viz/export.py <saida.json>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from forja.base.agent import Agent                                    # noqa: E402
from forja.base.domain import (OPTIONS, Params, build_operators, generate, option_prop,  # noqa: E402
                               points, start, workshop)
from forja.base.env import Env                                        # noqa: E402
from forja.base.planner import apply_op, applicable, goal_item, search  # noqa: E402

P = Params(size=13)
OPS = build_operators(P)
SEED = 3
GOALS = ["stone_pickaxe", "bridge", "iron_pickaxe", "furnace", "lantern", "bridge"]
OPT = [o or "empty" for o in OPTIONS]


def lit(q):
    if q[0] == "has":
        return f"ponto {q[1]} tem {q[2]}"
    if q[0] == "empty":
        return f"ponto {q[1]} vazio"
    if q[0] == "qty":
        return f"carrega {q[2]} {q[1]}"
    return f"carga total {q[1]}"


def op_info(op):
    return dict(name=op.name, pre=[lit(q) for q in sorted(op.pre_pos)],
                add=[lit(q) for q in sorted(op.eff_pos)], rem=[lit(q) for q in sorted(op.eff_neg)])


def point_state(pi, n):
    out = []
    for p in range(n):
        s = ""
        for o in OPTIONS:
            q = option_prop(p, o)
            s += "V" if q in pi[0] else ("F" if q in pi[1] else "?")
        out.append(s)
    return out


def point_lits(theory):
    return [(q, True) for q in theory[0] if q[0] in ("has", "empty")] + \
           [(q, False) for q in theory[1] if q[0] in ("has", "empty")]


def fmt(q, val):
    o = "empty" if q[0] == "empty" else q[2]
    return [q[1], o, val]


def plan_segments(x, pi, actions, H):
    segs, moves = [], 0
    for a in actions:
        if a in ("N", "S", "L", "O"):
            moves += 1
            x = H[x][a]
            continue
        op = next(op for op in OPS.get((x, a), []) if applicable(op, pi))
        pi = apply_op(op, pi)
        inv = {q[1]: q[2] for q in pi[0] if q[0] == "qty" and q[2] > 0}
        segs.append(dict(moves=moves, event=op.name, at=list(x), inv=inv))
        moves = 0
    return segs


def main(out):
    world = generate(P, SEED)
    n = len(points(P))
    trace = []
    res = Agent(P, seed=SEED).run(Env(world, OPS), GOALS, trace=trace, check=True)

    steps, plans = [], []
    prev_pi = None
    prev_state = ["?????"] * n
    fails = 0
    for t in trace:
        if t["kind"] == "plan":
            if not t["found"]:
                fails += 1
                continue
            flat = search(t["x"], t["pi"], goal_item(t["goal"], P.capacity), OPS, t["H"], "flat")
            plans.append(dict(step=t["step"], goal=t["goal"], cost=t["cost"], failed_before=fails,
                              hier=dict(expanded=t["expanded"], generated=t["generated"]),
                              flat=dict(expanded=flat.expanded, generated=flat.generated, cost=flat.cost),
                              segments=plan_segments(t["x"], t["pi"], t["actions"], t["H"]),
                              known_cells=sum(1 for _ in t["H"])))
            fails = 0
            continue
        pi = t["pi"]
        before = prev_pi[0] | prev_pi[1] if prev_pi else frozenset()
        obs_new = [fmt(q, v) for q, v in point_lits(t["obs"]) if q not in before]
        obs_set = set(t["obs"][0]) | set(t["obs"][1])
        now = point_lits(pi)
        ded = [fmt(q, v) for q, v in now if q not in before and q not in obs_set]
        state = point_state(pi, n)
        st = dict(x=list(t["x"]), a=t["a"], e=int(t["explore"]))
        d = [[p, s] for p, s in enumerate(state) if s != prev_state[p]]
        if d:
            st["pd"] = d
        if obs_new:
            st["obs"] = obs_new
        if ded:
            st["ded"] = ded
        if t["event"]:
            op = next(o for lst in OPS.values() for o in lst if o.name == t["event"])
            st["ev"] = t["event"]
            st["op"] = op_info(op)
            st["inv"] = t["inv"]
        steps.append(st)
        prev_pi, prev_state = pi, state

    data = dict(size=P.size, region=P.region, radius=P.radius, points=points(P),
                content=[c or "empty" for c in world.content], workshop=workshop(P), start=start(P),
                goals=GOALS, options=OPT,
                records=[dict(goal=r.goal, steps=r.steps, explore=r.explore_steps, calls=r.plan_calls) for r in res.records],
                steps=steps, plans=plans)
    Path(out).write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    print(len(steps), "passos;", len(plans), "planos;", [(r.goal, r.steps, r.explore_steps, r.plan_calls) for r in res.records])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "trace.json")
