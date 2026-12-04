"""Figure for experiment B: cost as the number of hidden collection points N grows (one goal, map known).
Nodes expanded per instance (median, log scale). Steps are not shown here: with a single goal they
reflect the exploration policy; experiment C discusses them over a sequence of goals.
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

fig, ax = plt.subplots(figsize=(3.4, 2.6))
for m, (c, lab) in STY.items():
    if m == "oracle":
        continue
    xs = [N for N in Ns if all(m in r for r in G[N])]
    ax.plot(xs, [st.median(r[m]["expanded"] for r in G[N]) for N in xs], color=c, marker="o", ms=4, lw=2, label=lab)
    print(m, {N: len(G[N]) for N in xs})
ax.set_yscale("log")
ax.set_ylabel("nodes expanded (median)", fontsize=8)
ax.set_xlabel("hidden collection points N", fontsize=8)
ax.set_xticks(Ns)
ax.tick_params(labelsize=7.5)
ax.grid(alpha=.25)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "viz", "figures", f"figB_complexity.{ext}"), dpi=200)
