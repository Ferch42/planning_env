"""Figure for experiment A: one planning call with full knowledge, HKNP vs flat (same plan cost).
(a) nodes expanded vs grid size (N = 6); (b) nodes expanded vs number of collection points N (13 x 13).
Usage: python -m forja.base.plot_expA"""
import json, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
d = json.load(open(os.path.join(HERE, "results", "expA.json")))["rows"]
STY = {"flat": ("#0f8a8c", "flat"), "ours": ("#2a5bd7", "HKNP")}
fig, ax = plt.subplots(1, 2, figsize=(7, 2.5), sharey=True)
for a, (key, fix, xlab) in zip(ax, (("size", ("N", 6), "grid side n (n x n cells)"), ("N", ("size", 13), "collection points N"))):
    G = defaultdict(list)
    for r in d:
        if r[fix[0]] == fix[1]:
            G[r[key]].append(r)
    xs = sorted(G)
    for m, (c, lab) in STY.items():
        a.plot(xs, [st.median(r[m]["expanded"] for r in G[x]) for x in xs], color=c, marker="o", ms=4, lw=2, label=lab)
    a.set_xticks(xs)
    a.set_xlabel(xlab, fontsize=8)
    a.set_yscale("log")
    a.tick_params(labelsize=7.5)
    a.grid(alpha=.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
ax[0].set_ylabel("nodes expanded (median)", fontsize=8)
ax[0].set_title("(a) growing the navigation space", fontsize=8.5)
ax[1].set_title("(b) growing the number of contact points", fontsize=8.5)
ax[0].legend(fontsize=7.5, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "viz", "figures", f"figA_separation.{ext}"), dpi=200)
print("ok")
