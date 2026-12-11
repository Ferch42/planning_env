"""Figures for experiments A, B and C. Every curve is the median over the instances of a
configuration; the band is the interquartile range (25th to 75th percentile).
Planning effort of HKNP = search nodes + route BFS expansions (total).

Usage: python -m forja.clean.plots [A] [B] [C]      (default: all that have results)
Writes forja/clean/figures/fig{A,B,C}.{png,pdf}.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "figures")
STYLE = {"hknp": ("#2a5bd7", "-", "HKNP"), "flat": ("#0f8a8c", ":", "Flat"),
         "contingent": ("#7a55c9", "-", "Contingent"), "oracle": ("#5b6676", "--", "oracle"),
         "hknp-no-memory": ("#d27a1f", "-", "HKNP without memory")}


def load(exp):
    path = os.path.join(HERE, "results", f"exp{exp}.json")
    return json.load(open(path))["rows"] if os.path.exists(path) else None


def stats(values):
    v = np.asarray(values, float)
    return np.median(v), np.percentile(v, 25), np.percentile(v, 75)


def curve(ax, xs, groups, method, label=None):
    c, ls, lab = STYLE[method]
    m = [stats(g) for g in groups]
    ax.plot(xs, [a for a, _, _ in m], color=c, ls=ls, lw=2, marker="o", ms=4, label=label or lab)
    ax.fill_between(xs, [b for _, b, _ in m], [d for _, _, d in m], color=c, alpha=.15, lw=0)


def tidy(ax, xlabel, ylabel, log=True):
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if log:
        ax.set_yscale("log")
    ax.tick_params(labelsize=7.5)
    ax.grid(alpha=.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _sci(v, _):
    e = int(math.floor(math.log10(v) + 1e-9)); m = round(v / 10 ** e)
    return f"$10^{{{e}}}$" if m == 1 else f"${m}\\times 10^{{{e}}}$"


def fig_A(rows):
    """(a) nodes expanded vs grid side (N = 6); (b) vs N (31 x 31)."""
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for k, (sel, xkey, xl) in enumerate(((lambda r: r["N"] == 6, "size", "grid side"),
                                          (lambda r: r["size"] == 31, "N", "resource sources N (31 x 31)"))):
        G = defaultdict(list)
        for r in rows:
            if sel(r):
                G[r[xkey]].append(r)
        xs = sorted(G)
        for m in ("hknp", "flat"):
            curve(ax[k], xs, [[r[m]["expanded"] + r[m]["nav"] for r in G[x]] for x in xs], m)
        tidy(ax[k], xl, "nodes expanded")
        ax[k].set_xticks(xs)
    ax[1].set_xscale("log")
    ax[1].set_xticks([4, 6, 8, 16, 32, 64, 100])
    ax[1].set_xticklabels(["4", "6", "8", "16", "32", "64", "100"])
    ax[1].minorticks_off()
    from matplotlib.ticker import LogLocator, LogFormatterSciNotation
    for a, t in zip(ax, ("(a) grid side, N = 6", "(b) sources, 31 x 31")):
        a.set_title(t, fontsize=8)
        a.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_sci))
        a.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax[0].legend(fontsize=7, frameon=False)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "figA")


def fig_B(rows, ax=None):
    """Planning effort per instance vs N (one goal). Agents from expB_agents.json when present
    (rerun with the current route counting); contingent from expB.json."""
    agents = load("B_agents") or rows
    own = ax is None
    G = defaultdict(list)
    for r in agents:
        if r["N"] <= 6:                        # same range for every method (contingent fits up to 6)
            G[r["N"]].append(r)
    xs = sorted(G)
    if own:
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m in ("hknp", "flat"):
        curve(ax, xs, [[sum(x["expanded"] + x["nav"] for x in r[m]["records"]) for r in G[N]] for N in xs], m)
    C = defaultdict(list)
    for r in rows:
        if r.get("contingent", {}).get("exists"):
            C[r["N"]].append(r["contingent"]["expanded"])
    cx = sorted(C)
    if cx:
        curve(ax, cx, [C[N] for N in cx], "contingent")
    tidy(ax, "resource sources N", "nodes expanded per instance")
    ax.set_xticks(xs)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    if own:
        save(fig, "figB")
    return {N: len(C[N]) for N in cx}


def fig_C(rows, ax=None):
    """Along the goal sequence: steps / optimal steps, per world and goal."""
    n = len(rows[0]["goals"])
    xs = list(range(1, n + 1))
    O = [r["optimal"]["records"] for r in rows]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in ("hknp",):
        H = [r[m]["records"] for r in rows]
        curve(ax, xs, [[h[i]["steps"] / o[i]["steps"] for h, o in zip(H, O)] for i in range(n)], m)
    ax.axhline(1, color=STYLE["oracle"][0], lw=1.2, ls="--", label="Optimal")
    tidy(ax, "goal index", "steps / optimal steps", log=False)
    ax.set_yscale("log", base=2)
    top = 2 ** math.ceil(math.log2(max(max(l.get_ydata()) for l in ax.get_lines() if len(l.get_ydata()) > 2)))
    ticks = [2 ** k for k in range(int(math.log2(top)) + 1)]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.9, top * 1.25)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(fontsize=7, frameon=False)
    if own:
        fig.tight_layout()
        save(fig, "figC")


def fig_BC(rows):
    """Experiments B and C side by side within one column."""
    with plt.rc_context({"font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 5.5,
                         "ytick.labelsize": 5.5}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.75))
        fig_B(load("B"), a)
        fig_C(rows, b)
        a.set_xlabel("sources N")
        a.set_ylabel("nodes expanded")
        b.set_xlabel("goal index")
        b.set_ylabel("steps / optimal")
        b.set_xticks([1, 10, 20])
        b.set_ylim(0.9, 3000)                 # headroom for the legend above the curves
        b.set_yticks([1, 4, 16, 64, 256])
        b.set_yticklabels(["1", "4", "16", "64", "256"])
        for ax, t in ((a, "(a) Experiment B"), (b, "(b) Experiment C")):
            ax.set_title(t, fontsize=6.5)
            ax.legend(fontsize=4.8, frameon=False, loc="upper left" if ax is a else "upper right",
                      handlelength=1.6, borderaxespad=0.2)
            for l in ax.get_lines():
                l.set_linewidth(1.2)
                l.set_markersize(2.5)
        fig.tight_layout(pad=0.3, w_pad=0.6)
        save(fig, "figBC")


if __name__ == "__main__":
    which = sys.argv[1:] or ["A", "B", "C"]
    for e in which:
        rows = load("C" if e == "BC" else e)
        if rows:
            print("ok", e, globals()[f"fig_{e}"](rows) or "")
