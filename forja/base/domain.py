"""Forja-base: a crafting gridworld with a limited field of view.

Follows the framework of the qualification text (ch. 4 and 5):
  - the environment state is (c, x): x = the agent's cell (fully observable),
    c = a complete theory over the propositions below (hidden);
  - c only changes through operators attached to events;
  - T_X does not depend on c (nothing hidden blocks movement).

Propositions (P):
  ("has", p, t)    collection point p is an inexhaustible source of resource t   (static)
  ("empty", p)     collection point p holds no resource                          (static)
  ("qty", i, k)    the agent carries k units of item i, k = 0..capacity
  ("load", L)      total load L = 0..capacity

Recipes are shallow (at most two crafting steps from raw resources to a goal item)
but wide: most items can be made in several ways (OR alternatives).
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

RESOURCES = ("wood", "stone", "iron", "coal", "clay", "fiber")
INTERMEDIATES = ("plank", "rope", "brick", "ingot")
GOAL_ITEMS = ("stone_pickaxe", "iron_pickaxe", "furnace", "ladder", "lantern")
PRODUCTS = INTERMEDIATES + GOAL_ITEMS                 # everything that is crafted
ITEMS = RESOURCES + PRODUCTS
OPTIONS = RESOURCES + (None,)                         # possible content of a point (None = empty)

MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
COLLECT = "collect"
OFFSETS = ((1, 1), (1, 4), (4, 1), (4, 4))            # collection points inside each 6x6 region

Pos = Tuple[int, int]
Prop = Tuple


@dataclass(frozen=True)
class Recipe:
    name: str
    output: str
    inputs: Tuple[Tuple[str, int], ...]


RECIPES = (
    # intermediates
    Recipe("plank", "plank", (("wood", 1),)),
    Recipe("rope", "rope", (("fiber", 1),)),
    Recipe("brick_coal", "brick", (("clay", 1), ("coal", 1))),
    Recipe("brick_wood", "brick", (("clay", 1), ("wood", 1))),
    Recipe("ingot_coal", "ingot", (("iron", 1), ("coal", 1))),
    Recipe("ingot_wood", "ingot", (("iron", 1), ("wood", 2))),
    # goal items
    Recipe("stone_pickaxe_plank", "stone_pickaxe", (("stone", 1), ("plank", 1))),
    Recipe("stone_pickaxe_rope", "stone_pickaxe", (("stone", 1), ("rope", 1))),
    Recipe("iron_pickaxe_plank", "iron_pickaxe", (("ingot", 1), ("plank", 1))),
    Recipe("iron_pickaxe_rope", "iron_pickaxe", (("ingot", 1), ("rope", 1))),
    Recipe("furnace_stone", "furnace", (("stone", 2),)),
    Recipe("furnace_mixed", "furnace", (("stone", 1), ("brick", 1))),
    Recipe("furnace_brick", "furnace", (("brick", 2),)),
    Recipe("ladder_plank", "ladder", (("plank", 2),)),
    Recipe("ladder_mixed", "ladder", (("plank", 1), ("rope", 1))),
    Recipe("ladder_rope", "ladder", (("rope", 2),)),
    Recipe("lantern_rope", "lantern", (("ingot", 1), ("rope", 1))),
    Recipe("lantern_coal", "lantern", (("ingot", 1), ("coal", 1))),
)


def recipe_trees(item: str) -> List[Dict[str, int]]:
    """All ways of making `item`, each given as the multiset of raw resources it consumes.

    Different trees may consume the same multiset (e.g. two orders of the same choices);
    those are kept separately here and deduplicated by `raw_options`.
    """
    if item in RESOURCES:
        return [{item: 1}]
    out = []
    for r in RECIPES:
        if r.output != item:
            continue
        parts = []
        for i, k in r.inputs:
            # k copies of input i; each copy may use a different recipe (multiset of choices)
            opts = recipe_trees(i)
            parts.append([_sum([opts[j] for j in combo])
                          for combo in itertools.combinations_with_replacement(range(len(opts)), k)])
        for combo in itertools.product(*parts):
            out.append(_sum(list(combo)))
    return out


def _sum(ds: List[Dict[str, int]]) -> Dict[str, int]:
    tot: Dict[str, int] = {}
    for d in ds:
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    return tot


def raw_options(item: str) -> List[Dict[str, int]]:
    """Distinct multisets of raw resources that suffice to make `item`."""
    seen, out = set(), []
    for d in recipe_trees(item):
        key = tuple(sorted(d.items()))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


@dataclass(frozen=True)
class Params:
    size: int = 13          # side of the grid (odd: the workshop sits at the exact centre)
    region: int = 6         # side of a region
    radius: int = 2         # field of view (Chebyshev distance)
    capacity: int = 4       # maximum load
    n_points: int = 0       # 0 = all points; otherwise keep the first k, spread over the regions


# ---------------------------------------------------------------- geometry
def region_origin(params: Params, a: int) -> int:
    """First row (or column) of region a.

    With an odd side (e.g. 13 = 2 x 6 + 1) a one-cell corridor is left between the
    regions; the workshop sits on it, at the exact centre of the grid.
    """
    R = params.size // params.region
    extra = params.size - R * params.region
    return a * params.region + (extra if a >= R / 2 else 0)


def points(params: Params) -> List[Pos]:
    R = params.size // params.region
    f = params.region / 6                           # larger regions spread the 4 points
    o = lambda a: region_origin(params, a)
    pts = [(o(a) + round(di * f), o(b) + round(dj * f))
           for a in range(R) for b in range(R) for di, dj in OFFSETS]
    if params.n_points:
        # interleave regions (1st point of each region, then the 2nd, ...) to spread them
        k = len(OFFSETS)
        order = [r * k + i for i in range(k) for r in range(R * R)]
        pts = [pts[j] for j in order][:params.n_points]
    return pts


def workshop(params: Params) -> Pos:
    """Centre of the grid (exact when the side is odd)."""
    return (params.size // 2, params.size // 2)


def start(params: Params) -> Pos:
    return (0, 0)


def craft_action(r: Recipe) -> str:
    return "craft:" + r.name


def discard_action(item: str) -> str:
    return "discard:" + item


def actions(params: Params) -> List[str]:
    return list(MOVES) + [COLLECT] + [craft_action(r) for r in RECIPES] + [discard_action(i) for i in ITEMS]


def move(params: Params, x: Pos, a: str) -> Pos:
    """T_X: deterministic and independent of c. Only the borders block."""
    if a not in MOVES:
        return x
    di, dj = MOVES[a]
    i, j = x[0] + di, x[1] + dj
    if 0 <= i < params.size and 0 <= j < params.size:
        return (i, j)
    return x


# ---------------------------------------------------------------- propositions
def has(p: int, t: str) -> Prop: return ("has", p, t)
def empty(p: int) -> Prop: return ("empty", p)
def qty(i: str, k: int) -> Prop: return ("qty", i, k)
def load(L: int) -> Prop: return ("load", L)


def option_prop(p: int, o: Optional[str]) -> Prop:
    return empty(p) if o is None else has(p, o)


def point_props(p: int) -> List[Prop]:
    return [option_prop(p, o) for o in OPTIONS]


def inventory_props(params: Params) -> List[Prop]:
    return ([qty(i, k) for i in ITEMS for k in range(params.capacity + 1)]
            + [load(L) for L in range(params.capacity + 1)])


def all_props(params: Params) -> List[Prop]:
    return [q for p in range(len(points(params))) for q in point_props(p)] + inventory_props(params)


# ---------------------------------------------------------------- theory operators
@dataclass(frozen=True)
class Op:
    """Theory operator ω = (Γpre, Γeff), attached to the event (xe, ae, xe)."""
    name: str
    xe: Pos
    ae: str
    pre_pos: FrozenSet[Prop]
    pre_neg: FrozenSet[Prop]
    eff_pos: FrozenSet[Prop]
    eff_neg: FrozenSet[Prop]


def _op(name, xe, ae, pre_pos, eff_pos, eff_neg, pre_neg=()):
    return Op(name, xe, ae, frozenset(pre_pos), frozenset(pre_neg), frozenset(eff_pos), frozenset(eff_neg))


def build_operators(params: Params) -> Dict[Tuple[Pos, str], List[Op]]:
    """Grounded operator set O, indexed by the event transition (xe, ae).

    In a complete world at most one operator per transition is applicable.
    """
    cap, ws = params.capacity, workshop(params)
    idx: Dict[Tuple[Pos, str], List[Op]] = {}

    def add(op):
        idx.setdefault((op.xe, op.ae), []).append(op)

    # collect(p, t): pre has(p,t), qty(t,k), load(L < cap)
    for p, pos in enumerate(points(params)):
        for t in RESOURCES:
            for k in range(cap):
                for L in range(k, cap):
                    add(_op(f"collect({p},{t})", pos, COLLECT,
                            [has(p, t), qty(t, k), load(L)],
                            [qty(t, k + 1), load(L + 1)], [qty(t, k), load(L)]))

    # craft(r) at the workshop
    for r in RECIPES:
        ins = dict(r.inputs)
        involved = list(ins) + [r.output]
        ranges = [range(ins[i], cap + 1) if i in ins else range(cap) for i in involved]
        for ks in itertools.product(*ranges):
            for L in range(cap + 1):
                if sum(ks) > L:
                    continue
                L2 = L - sum(ins.values()) + 1
                if not 0 <= L2 <= cap:
                    continue
                k_of = dict(zip(involved, ks))
                pre = [qty(i, k_of[i]) for i in involved] + [load(L)]
                new = [qty(i, k_of[i] - ins[i]) for i in ins] + [qty(r.output, k_of[r.output] + 1), load(L2)]
                old = [qty(i, k_of[i]) for i in involved] + ([load(L)] if L2 != L else [])
                add(_op(f"craft({r.name})", ws, craft_action(r), pre, new, old))

    # discard(i) at the workshop: frees capacity
    for i in ITEMS:
        for k in range(1, cap + 1):
            for L in range(k, cap + 1):
                add(_op(f"discard({i})", ws, discard_action(i),
                        [qty(i, k), load(L)], [qty(i, k - 1), load(L - 1)], [qty(i, k), load(L)]))
    return idx


# ---------------------------------------------------------------- worlds
@dataclass
class World:
    params: Params
    seed: int
    content: List[Optional[str]]          # resource of each point (None = empty)

    def true_props(self) -> set:
        """c0 as the set of true propositions (a complete theory)."""
        c = {option_prop(p, o) for p, o in enumerate(self.content)}
        c |= {qty(i, 0) for i in ITEMS}
        c.add(load(0))
        return c


# Resources of the cheapest recipe tree of each goal item: guaranteeing only these keeps the goal
# achievable in every world (used to run with fewer collection points than resource types).
GOAL_REQUIRE = {"ladder": ("wood",), "furnace": ("stone",), "stone_pickaxe": ("stone", "wood"),
                "iron_pickaxe": ("iron", "wood"), "lantern": ("iron", "coal")}


def generate(params: Params, seed: int, require=RESOURCES) -> World:
    """Samples the content of every point uniformly, guaranteeing at least one source of
    each resource in `require` (generator guarantee; default: every resource)."""
    rng = random.Random(seed)
    n = len(points(params))
    if n < len(require):
        raise ValueError(f"need at least {len(require)} points to place every required resource")
    while True:
        content = [rng.choice(OPTIONS) for _ in range(n)]
        if all(t in content for t in require):
            return World(params, seed, content)


# ---------------------------------------------------------------- legacy aliases (old Portuguese names)
tem, vazio, qtd, carga = has, empty, qty, load
COLETAR = COLLECT
