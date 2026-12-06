"""Figures for experiments A, B and C. Every curve is the median over the instances of a
configuration; the band is the interquartile range (25th to 75th percentile).
Planning effort of HKNP = search nodes + route BFS expansions (total).

Usage: python -m forja.clean.plots [A] [B] [C]      (default: all that have results)
Writes forja/clean/figures/fig{A,B,C}.{png,pdf}.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "figures")
STYLE = {"hknp": ("#2a5bd7", "-", "HKNP"), "flat": ("#0f8a8c", ":", "flat"),
         "contingent": ("#7a55c9", "-", "contingent"), "oracle": ("#5b6676", "--", "oracle"),
         "hknp-no-memory": ("#d27a1f", "-", "HKNP, knowledge reset each goal")}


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


def fig_A(rows):
    """(a) nodes expanded vs grid side (N = 6); (b) vs N (31 x 31)."""
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for k, (sel, xkey, xl) in enumerate(((lambda r: r["N"] == 6, "size", "grid side"),
                                          (lambda r: r["size"] == 31, "N", "collection points N (31 x 31)"))):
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
    ax[1].set_xticks([4, 8, 16, 32, 64, 100])
    ax[1].set_xticklabels(["4", "8", "16", "32", "64", "100"])
    ax[1].minorticks_off()
    ax[0].legend(fontsize=7, frameon=False)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "figA")


def fig_B(rows):
    """Planning effort per instance vs N (one goal). Agents from expB_agents.json when present
    (rerun with the current route counting); contingent from expB.json."""
    agents = load("B_agents") or rows
    G = defaultdict(list)
    for r in agents:
        G[r["N"]].append(r)
    xs = sorted(G)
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
    tidy(ax, "collection points N", "nodes expanded per instance")
    ax.set_xticks(xs)
    ax.legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1, .62))
    save(fig, "figB")
    return {N: len(C[N]) for N in cx}


def fig_C(rows):
    """Along the goal sequence: (a) steps relative to the oracle, (b) nodes expanded,
    (c) points known. (a) is per world and goal: steps of the method / steps of the oracle."""
    n = len(rows[0]["goals"])
    xs = list(range(1, n + 1))
    N = len(rows[0]["content"])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    methods = [m for m in ("hknp", "hknp-no-memory", "flat", "contingent", "oracle") if m in rows[0]]
    for m in methods:
        recs = [r[m]["records"] for r in rows]
        orc = [r["oracle"]["records"] for r in rows]
        per_goal = lambda f: [[rc[i][f] for rc in recs if len(rc) > i and f in rc[i]] for i in range(n)]
        ratio = [[rc[i]["steps"] / oc[i]["steps"] for rc, oc in zip(recs, orc) if len(rc) > i and "steps" in rc[i]]
                 for i in range(n)]
        curve(ax[0], xs, ratio, m)
        if m != "oracle":
            eff = per_goal("expanded") if m == "contingent" else \
                [[rc[i]["expanded"] + rc[i]["nav"] for rc in recs if len(rc) > i] for i in range(n)]
            curve(ax[1], xs, eff, m)
        if m in ("hknp", "hknp-no-memory"):
            curve(ax[2], xs, [[k / N for k in g] for g in per_goal("known")], m)
    tidy(ax[0], "goal index", "steps / oracle steps", log=False)
    ax[0].axhline(1, color=STYLE["oracle"][0], lw=1, ls="--")
    ax[0].set_ylim(0.8, 4)
    tidy(ax[1], "goal index", "nodes expanded")
    tidy(ax[2], "goal index", "fraction of points known", log=False)
    ax[2].set_ylim(0, 1.05)
    for a in ax:
        a.set_xticks([1, 5, 10, 15, 20])
    h, l = ax[1].get_legend_handles_labels()
    h2, l2 = ax[0].get_legend_handles_labels()
    fig.legend(h2, l2, loc="lower center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(.5, -.06))
    fig.tight_layout(rect=(0, .06, 1, 1))
    save(fig, "figC")


if __name__ == "__main__":
    which = sys.argv[1:] or ["A", "B", "C"]
    for e in which:
        rows = load(e)
        if rows:
            print("ok", e, globals()[f"fig_{e}"](rows) or "")
