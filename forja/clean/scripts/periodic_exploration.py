import json, sys
from multiprocessing import Pool
sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__file__, "../../../..")))
from forja.clean.experiments import agent, C_GOALS, C_N, C_SIZE
from forja.clean.world import Params, generate, goal_sequence

def job(args):
    k, L, s = args
    P = Params(size=C_SIZE, n_points=C_N); content = generate(P, s); goals = goal_sequence(content, 1000 + s, C_GOALS)
    h = agent(P, content, goals, s, planner="hknp", learn_map=True, explore_every=k, explore_len=L)["records"]
    o = agent(P, content, goals, s, planner="hknp_ucs", oracle=True)["records"]
    return dict(k=k, L=L, seed=s, ratio=[a["steps"] / b["steps"] for a, b in zip(h, o)],
                total=sum(a["steps"] for a in h) / sum(b["steps"] for b in o),
                last5=sum(a["steps"] for a in h[-5:]) / sum(b["steps"] for b in o[-5:]),
                plan5=sum(a["steps"] - a["explore"] for a in h[-5:]) / sum(b["steps"] for b in o[-5:]),
                known=h[-1]["known"] / 36, mapf=h[-1]["map_states"] / 961)

if __name__ == "__main__":
    cfg = [(None, 0)] + [(k, L) for k in (1, 2, 5) for L in (50, 200)]
    with Pool(4) as p:
        R = p.map(job, [(k, L, s) for k, L in cfg for s in range(10)])
    json.dump(R, open(sys.argv[1], "w"))
