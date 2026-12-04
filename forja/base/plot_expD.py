"""Figure for experiment D: steps per goal over a 20-goal sequence. Usage: python -m forja.base.plot_expD"""
import json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
d = json.load(open(os.path.join(HERE, "results", "expD.json")))["rows"]
STY = {"count": ("#d27a1f", "ours, count-based exploration"), "directed": ("#2a5bd7", "ours, directed exploration"),
       "oracle": ("#5b6676", "oracle (knows everything)")}
fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
for ax, N in zip(axes, (6, 10)):
    rs = [r for r in d if r["N"] == N]
    n = len(rs[0]["count"]["records"])
    for m, (c, lab) in STY.items():
        y = [st.mean(r[m]["records"][i]["steps"] for r in rs) for i in range(n)]
        ax.plot(range(1, n + 1), y, color=c, lw=2 if m != "oracle" else 1.4, ls="-" if m != "oracle" else "--",
                marker="o", ms=3, label=lab)
    ax.set_title(f"N = {N} collection points", fontsize=9)
    ax.set_xlabel("goal index in the sequence", fontsize=8)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.tick_params(labelsize=8)
    ax.grid(alpha=.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("steps per goal (mean, 10 worlds)", fontsize=8)
axes[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "viz", "figures", f"figD_convergence.{ext}"), dpi=200)
print("ok")
