"""Figure for experiment B: problem complexity as the number of hidden collection points N grows.
Nodes expanded per instance (median, log scale) for flat, HKNP and the contingent planner; the
contingent search stops at a fixed budget, so its points at the budget are lower bounds.
Usage: python -m forja.base.plot_expB"""
import json, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
data = json.load(open(os.path.join(HERE, "results", "expB.json")))
LIMIT = data["meta"]["limit"]
G = defaultdict(list)
for r in data["rows"]:
    G[r["N"]].append(r)
Ns = sorted(G)
STY = {"flat": ("#0f8a8c", "flat"), "ours": ("#2a5bd7", "HKNP"), "contingent": ("#7a55c9", "contingent (optimal strong policy)")}

fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
for m, (c, lab) in STY.items():
    y = [st.median(r[m]["expanded"] for r in G[N]) for N in Ns]
    ax[0].plot(Ns, y, color=c, marker="o", ms=4, lw=2, label=lab)
ax[0].axhline(LIMIT, color="#5b6676", ls="--", lw=1)
ax[0].text(Ns[0], LIMIT * 1.25, "contingent budget (2M expansions)", fontsize=7, color="#5b6676")
ax[0].set_yscale("log")
ax[0].set_ylabel("nodes expanded (median)", fontsize=8)
solved = [sum(1 for r in G[N] if r["contingent"]["solved"]) / len(G[N]) for N in Ns]
ax[1].bar(Ns, solved, color=STY["contingent"][0], width=0.6)
ax[1].set_ylim(0, 1.05)
ax[1].set_ylabel("contingent: instances solved", fontsize=8)
for a in ax:
    a.set_xlabel("hidden collection points N", fontsize=8)
    a.set_xticks(Ns)
    a.tick_params(labelsize=7.5)
    a.grid(alpha=.25, axis="y")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
ax[0].set_title("(a) planning effort", fontsize=8.5)
ax[1].set_title("(b) contingent within budget", fontsize=8.5)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "viz", "figures", f"figB_complexity.{ext}"), dpi=200)
print({N: len(G[N]) for N in Ns})
