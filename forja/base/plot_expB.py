"""Figure for experiment B: cost as the number of hidden collection points N grows (one goal, map known).
(a) nodes expanded per instance (median, log scale); (b) steps to reach the goal (mean).
The contingent planner runs without a node budget, up to the largest N it can process.
Usage: python -m forja.base.plot_expB"""
import json, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
MAX_N = 8
rows = [r for r in json.load(open(os.path.join(HERE, "results", "expB.json")))["rows"] if r["N"] <= MAX_N]
G = defaultdict(list)
for r in rows:
    G[r["N"]].append(r)
Ns = sorted(G)
STY = {"flat": ("#0f8a8c", "flat"), "ours": ("#2a5bd7", "HKNP"),
       "contingent": ("#7a55c9", "contingent (optimal strong policy)"), "oracle": ("#5b6676", "oracle")}

fig, ax = plt.subplots(1, 2, figsize=(7, 2.7))
for m, (c, lab) in STY.items():
    xs = [N for N in Ns if all(m in r and r[m].get("steps") is not None for r in G[N])]
    if not xs:
        continue
    if m != "oracle":
        ax[0].plot(xs, [st.median(r[m]["expanded"] for r in G[N]) for N in xs], color=c, marker="o", ms=4, lw=2, label=lab)
    ax[1].plot(xs, [st.mean(r[m]["steps"] for r in G[N]) for N in xs], color=c, marker="o", ms=4,
               lw=2 if m != "oracle" else 1.3, ls="-" if m != "oracle" else "--", label=lab)
    print(m, {N: len(G[N]) for N in xs})
ax[0].set_yscale("log")
ax[0].set_ylabel("nodes expanded (median)", fontsize=8)
ax[1].set_ylabel("steps to the goal (mean)", fontsize=8)
for a, t in zip(ax, ("(a) planning effort", "(b) plan execution")):
    a.set_title(t, fontsize=8.5)
    a.set_xlabel("hidden collection points N", fontsize=8)
    a.set_xticks(Ns)
    a.tick_params(labelsize=7.5)
    a.grid(alpha=.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
h, l = ax[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "viz", "figures", f"figB_complexity.{ext}"), dpi=200)
