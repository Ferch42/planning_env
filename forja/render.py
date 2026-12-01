"""Desenho do mapa (verdade) e do conhecimento Π do agente."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from .world import OBJECT_TYPES, World

COLORS = ["#b9d98b", "#3f7d3a", "#8c8c8c", "#e8d79a", "#4a8fd4", "#8b5a2b"]
OBJ_STYLE = {"madeira": ("#6b3e1f", "^"), "fibra": ("#f1c40f", "v"), "pedra": ("#ecf0f1", "s"),
             "argila": ("#d35400", "D"), "carvao": ("#111111", "o"), "ferro": ("#c0392b", "s")}


def draw_world(world: World, ax=None, path=None, kb=None, objects=None, pos=None, title=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    ax.imshow(world.terrain, cmap=ListedColormap(COLORS), vmin=0, vmax=5, interpolation="nearest")
    objs = world.objects if objects is None else objects
    for o in OBJECT_TYPES:
        cells = [c for c, t in objs.items() if t == o]
        if cells:
            ii, jj = zip(*cells)
            col, mk = OBJ_STYLE[o]
            ax.scatter(jj, ii, s=14, c=col, marker=mk, edgecolors="black", linewidths=0.3, label=o)
    r, n = world.params.region, world.size
    if kb is not None:
        fog = np.full((n, n), 0.7)
        for q in kb.visited:
            fog[q[0] * r:(q[0] + 1) * r, q[1] * r:(q[1] + 1) * r] = 0.0
        ax.imshow(np.zeros((n, n)), cmap="gray", alpha=fog, vmin=0, vmax=1)
    for k in range(0, n + 1, r):
        ax.axhline(k - 0.5, color="white", lw=0.8, alpha=0.8)
        ax.axvline(k - 0.5, color="white", lw=0.8, alpha=0.8)
    si, sj = pos or world.start
    ax.scatter([sj], [si], s=90, c="yellow", edgecolors="black", marker="*", label="agente", zorder=5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title or f"Forja · semente {world.seed} · {n}×{n} · quadrantes {r}×{r}")
    ax.legend(loc="lower left", fontsize=7, markerscale=1.5, framealpha=0.85, ncol=2)
    if own:
        fig.tight_layout()
        if path:
            fig.savefig(path)
        plt.close(fig)
    return ax
