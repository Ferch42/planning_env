"""Figure for experiment C: 20 goals in sequence in the same world (N = 6, 10 worlds).
(a) steps per goal, (b) nodes generated per goal, (c) fraction of collection points known.
Usage: python -m forja.base.plot_expC"""
import json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
data = json.load(open(os.path.join(HERE, "results", "expC.json")))
d, N = data["rows"], 6
STY = {"ours": ("#2a5bd7", "-", 2.2, "HKNP"),
       "ours-no-memory": ("#d27a1f", "-", 1.6, "HKNP, knowledge reset each goal"),
       "flat": ("#0f8a8c", ":", 1.8, "flat"),
       "contingent": ("#7a55c9", "-", 1.6, "contingent (re-planned each goal)"),
       "oracle": ("#5b6676", "--", 1.3, "oracle")}
n = len(d[0]["ours"]["records"])
xs = range(1, n + 1)


def series(m, field, agg):
    return [agg([r[m]["records"][i][field] for r in d if len(r[m]["records"]) > i]) for i in range(n)]


fig, ax = plt.subplots(1, 3, figsize=(7, 2.5))
for m, (c, ls, lw, lab) in STY.items():
    ax[0].plot(xs, series(m, "steps", st.mean), color=c, ls=ls, lw=lw, marker="o", ms=2.5, label=lab)
    if m != "oracle":
        ax[1].plot(xs, series(m, "generated", st.median), color=c, ls=ls, lw=lw, marker="o", ms=2.5)
    if m in ("ours", "ours-no-memory"):
        ax[2].plot(xs, [v / N for v in series(m, "known_points", st.mean)], color=c, ls=ls, lw=lw, marker="o", ms=2.5)
ax[0].set_ylabel("steps (mean)", fontsize=8)
ax[1].set_ylabel("nodes generated (median)", fontsize=8)
ax[1].set_yscale("log")
ax[2].set_ylabel("collection points known", fontsize=8)
ax[2].set_ylim(0, 1.05)
for a, t in zip(ax, ("(a) steps per goal", "(b) planning effort per goal", "(c) knowledge")):
    a.set_title(t, fontsize=8.5)
    a.set_xlabel("goal index", fontsize=8)
    a.set_xticks([1, 5, 10, 15, 20])
    a.tick_params(labelsize=7.5)
    a.grid(alpha=.25)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "viz", "figures", f"figC_sequence.{ext}"), dpi=200)
print("ok")
