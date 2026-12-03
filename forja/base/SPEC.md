# Forja-base: domain specification

Forja-base is the experimental domain of the paper. It is a crafting gridworld written in the framework of the qualification text (`docs/qualificacao/`, ch. 4–5): the state is a pair (c, x) of a hidden symbolic factor and a fully observable factor, linked only by events.

## Layout

- **Grid.** 13 × 13 cells by default. The side is odd, so the **workshop** sits at the exact centre, (6, 6), on a one-cell corridor between four 6 × 6 regions.
- **Start.** The agent starts at (0, 0).
- **Collection points.** Each region has 4 collection points at fixed offsets: 16 points in total. The positions are the same in every world.
- **Content.** Each point is either an inexhaustible source of one raw resource or empty. Only the content is hidden.
- **Generator.** The content is sampled uniformly over the 6 resources and "empty". The generator guarantees at least one source of every resource.

## State (c, x)

**x: the agent's cell.**
- Actions N, S, E, W move the agent; only the borders block.
- T_X is deterministic and does not depend on c.
- The agent does not know T_X a priori. It stores observed transitions in a buffer H and plans routes only over H.

**c: a complete theory over these propositions:**

| Proposition | Meaning | Changes? |
|---|---|---|
| `has(p, t)` | point p is a source of resource t | never |
| `empty(p)` | point p holds no resource | never |
| `qty(i, k)` | the agent carries k units of item i (k = 0..4) | through events |
| `load(L)` | total load (L = 0..4) | through events |

## Items and recipes

There are 6 raw resources: **wood, stone, iron, coal, clay, fiber**.

Recipes are shallow, with at most two crafting steps between a raw resource and a goal item, but wide: most items have several alternative recipes.

| Item | Recipes (alternatives separated by "or") |
|---|---|
| plank | 1 wood |
| rope | 1 fiber |
| brick | 1 clay + 1 coal **or** 1 clay + 1 wood |
| ingot | 1 iron + 1 coal **or** 1 iron + 2 wood |
| **stone_pickaxe** | 1 stone + 1 plank **or** 1 stone + 1 rope |
| **iron_pickaxe** | 1 ingot + 1 plank **or** 1 ingot + 1 rope |
| **furnace** | 2 stone **or** 1 stone + 1 brick **or** 2 brick |
| **bridge** | 2 plank **or** 1 plank + 1 rope **or** 2 rope |
| **lantern** | 1 ingot + 1 rope **or** 1 ingot + 1 coal |

Goal items are the five in bold. Expanding every alternative gives the number of recipe trees per goal and the distinct sets of raw resources they consume:

| Goal | Recipe trees | Raw-resource options |
|---|---|---|
| stone_pickaxe | 2 | {stone, wood}, {stone, fiber} |
| iron_pickaxe | 4 | {iron, coal, wood}, {iron, 3 wood}, {iron, coal, fiber}, {iron, 2 wood, fiber} |
| furnace | 6 | {2 stone}, {stone, clay, coal}, {stone, clay, wood}, {2 clay, 2 coal}, {2 clay, coal, wood}, {2 clay, 2 wood} |
| bridge | 3 | {2 wood}, {wood, fiber}, {2 fiber} |
| lantern | 4 | {iron, coal, fiber}, {iron, 2 wood, fiber}, {iron, 2 coal}, {iron, 2 wood, coal} |

That is 19 recipe trees in total. On top of the recipe choice, the agent chooses which collection point each unit comes from. With m sources per resource, an option that needs r distinct resources allows about m^r choices of sources. A typical world has m ≈ 16/7 ≈ 2.3 sources per resource. The load limit of 4 items sometimes forces extra trips to the workshop.

## Events and operators

An event is (x_e, a_e, x′_e, ω_e): executing a_e in cell x_e fires operator ω_e on c. Outside events, c does not change.

- **`collect` at point p:**
  - pre `has(p, t)`, `qty(t, k)`, `load(L)`, L < 4;
  - effect `qty(t, k+1)`, `load(L+1)`.
- **`craft:r` at the workshop:**
  - pre: the inputs of r;
  - effect: consumes the inputs and adds one unit of the output.
- **`discard:i` at the workshop:** removes one unit of item i, which frees capacity.

In a complete world at most one operator per event transition is applicable (tested).

## Observation Φ and update rules Υ

**Φ(c, x)** returns `has/empty` of every point within Chebyshev distance 2 of x, plus the full inventory. Φ ⊆ c: observations are truthful.

**Υ** is a set of rules ρ = (Γ_kb, Γ_obs, Γ_new), applied to a fixed point:

- **R1 copy:** observed point literals enter Π.
- **R2 inventory:** observing `qty(i, k)` makes the other values of k false.
- **R3 exactly one:** a known content falsifies the other options of that point.
- **R4 exclusion:** if all but one option of a point are false, the remaining one is true.

With the current Φ, which reveals all options of a point at once, R3 and R4 never add information. They matter only with partial observations.

## Goals

A goal Γ_G is "the agent knows it carries goal item g". When a goal is met, the item is delivered (removed from the load) and the next goal is issued from the agent's current state.

## Agent (Algorithm 5 of the qualification)

The agent repeats a simple loop:
1. If a plan exists over (x, Π) using the routes in H, execute it.
2. Otherwise, explore. With `count`, it takes the least-executed (x, a) pair. With `directed`, it goes to the nearest cell from which an unknown point is visible. With `random`, it acts at random (the qualification's version).

There are two search modes:
- **Hierarchical search:** nodes are (x, Π), each expansion is one event, and the route to x_e is a BFS over H.
- **Flat search:** the same nodes and the same information, expanded one primitive action at a time.

Both use uniform-cost search over steps, so both return step-optimal plans given Π and H.
