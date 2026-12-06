"""Probe: how fast HKNP reaches the oracle along 20 goals, for several radius / grid sizes (agents only)."""
import statistics as st, sys
from multiprocessing import Pool
from forja.clean.agent import run
from forja.clean.world import Params, generate, goal_sequence

def job(a):
    size, radius, N, s = a
    P = Params(size=size, radius=radius, n_points=N)
    c = generate(P, s); goals = goal_sequence(c, 1000 + s, 20)
    h, _ = run(P, c, goals, planner="hknp", seed=s); o, _ = run(P, c, goals, planner="hknp", oracle=True, seed=s)
    return a, [x.steps / y.steps for x, y in zip(h, o)], [x.known / N for x in h]

configs = [tuple(map(int, c.split(":"))) for c in sys.argv[1].split(",")] if len(sys.argv) > 1 else [(13, 2, 6)]
with Pool(4) as p:
    res = p.map(job, [(z, r, N, s) for z, r, N in configs for s in range(10)])
for z, r, N in configs:
    R = [x for x in res if x[0][:3] == (z, r, N)]
    ratio = lambda i: st.median(x[1][i] for x in R)
    above = sum(1 for x in R for v in x[1][1:] if v > 1) / (len(R) * 19)
    print(f"grid {z} radius {r} N {N}: ratio goal1 {ratio(0):.2f} g2 {ratio(1):.2f} g5 {ratio(4):.2f} g10 {ratio(9):.2f} | "
          f"goals>=2 above optimum {above:.0%} | known after g1 {st.median(x[2][0] for x in R):.2f} g10 {st.median(x[2][9] for x in R):.2f}")
