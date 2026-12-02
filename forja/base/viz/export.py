import json, sys
sys.path.insert(0, "/home/user/planning_env")
from forja.base.agent import Agent
from forja.base.domain import Params, generate, build_operators, points, workshop, start, OPTIONS, option_prop, RESOURCES
from forja.base.env import Env
P = Params(size=12)
ops = build_operators(P)
w = generate(P, 3)
goals = ["tabua", "lingote", "ferr_pedra", "ferr_ferro", "lingote", "tabua"]
tr = []
res = Agent(P, seed=3).run(Env(w, ops), goals, trace=tr, check=True)
pts = points(P)
def known(pi):
    out = []
    for p in range(len(pts)):
        v = "?"
        for o in OPTIONS:
            if option_prop(p, o) in pi[0]:
                v = o or "vazio"
        if v == "?":
            excl = [o or "vazio" for o in OPTIONS if option_prop(p, o) in pi[1]]
            if excl: v = "?" + ",".join(excl)
        out.append(v)
    return out
steps = []
cells = set()
for t in tr:
    steps.append(dict(x=t["x"], a=t["a"], e=int(t["explore"]), g=t["goal"], k=known(t["pi"]),
                      ev=t["event"], inv=t["inv"]))
data = dict(size=P.size, region=P.region, radius=P.radius, points=pts, content=[c or "vazio" for c in w.content],
            workshop=workshop(P), start=start(P), goals=goals,
            records=[dict(goal=r.goal, steps=r.steps, explore=r.explore_steps) for r in res.records], steps=steps)
json.dump(data, open("/tmp/claude-0/-home-user-planning-env/ce8fe625-6c3c-5c54-b27c-b54e6ef43ce5/scratchpad/viz/trace.json", "w"), separators=(",", ":"))
print(len(steps), [ (r.goal, r.steps, r.explore_steps) for r in res.records], w.content)
