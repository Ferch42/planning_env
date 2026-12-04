"""Figure for experiment D: a 20-goal sequence in the same world. Top: steps per goal.
Bottom: fraction of collection points whose content is known. Usage: python -m forja.base.plot_expD"""
import json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
d = json.load(open(os.path.join(HERE, "results", "expD.json")))["rows"]
STY = {"ours": ("#2a5bd7", "-", "ours (keeps knowledge)"),
       "ours-no-memory": ("#d27a1f", "-", "ours, knowledge reset at each goal"),
       "oracle": ("#5b6676", "--", "oracle (knows everything)")}
NS = (6, 10)
fig, axes = plt.subplots(2, 2, figsize=(7, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
for j, N in enumerate(NS):
    rs = [r for r in d if r["N"] == N]
    n = len(rs[0]["ours"]["records"])
    xs = range(1, n + 1)
    for m, (c, ls, lab) in STY.items():
        y = [st.mean(r[m]["records"][i]["steps"] for r in rs) for i in range(n)]
        axes[0, j].plot(xs, y, color=c, ls=ls, lw=2 if m != "oracle" else 1.4, marker="o", ms=3, label=lab)
        if m != "oracle":
            k = [st.mean(r[m]["records"][i]["known_points"] / N for r in rs) for i in range(n)]
            axes[1, j].plot(xs, k, color=c, ls=ls, lw=2, marker="o", ms=3)
    axes[0, j].set_title(f"N = {N} collection points", fontsize=9)
    axes[1, j].set_xlabel("goal index in the sequence", fontsize=8)
    axes[1, j].set_ylim(0, 1.05)
    axes[1, j].set_xticks([1, 5, 10, 15, 20])
    for ax in axes[:, j]:
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
axes[0, 0].set_ylabel("steps per goal\n(mean, 10 worlds)", fontsize=8)
axes[1, 0].set_ylabel("points known\n(fraction)", fontsize=8)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "viz", "figures", f"figD_convergence.{ext}"), dpi=200)
print("ok")
