"""Desenho do mapa (verdade) e do conhecimento Π do agente."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .world import World

COLORS = ["#b9d98b", "#3f7d3a", "#8c8c8c", "#e8d79a", "#4a8fd4", "#8b5a2b"]
RES_STYLE = {"ferro": ("#c0392b", "s"), "carvao": ("#111111", "o"), "argila": ("#d35400", "^")}


def draw_world(world: World, ax=None, show_regions=True, path=None, kb=None, title=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    ax.imshow(world.terrain, cmap=ListedColormap(COLORS), vmin=0, vmax=5, interpolation="nearest")
    for res, (col, mk) in RES_STYLE.items():
        ii, jj = np.where(world.resource == res)
        ax.scatter(jj, ii, s=6, c=col, marker=mk, label=res, linewidths=0)
    if kb is not None:
        fog = np.where(kb.seen, 0.0, 0.65)
        ax.imshow(np.zeros_like(fog), cmap="gray", alpha=fog, vmin=0, vmax=1)
    if show_regions:
        r, n = world.params.region, world.size
        for k in range(0, n + 1, r):
            ax.axhline(k - 0.5, color="white", lw=0.4, alpha=0.6)
            ax.axvline(k - 0.5, color="white", lw=0.4, alpha=0.6)
    si, sj = world.start
    ax.scatter([sj], [si], s=60, c="yellow", edgecolors="black", marker="*", label="início", zorder=5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title or f"Forja · semente {world.seed} · {world.size}×{world.size}")
    ax.legend(loc="lower left", fontsize=7, markerscale=2, framealpha=0.8)
    if own:
        fig.tight_layout()
        if path:
            fig.savefig(path)
        plt.close(fig)
    return ax
