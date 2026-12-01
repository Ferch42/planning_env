"""Testes básicos do domínio Forja.  Uso: python -m forja.test_forja"""
from __future__ import annotations

from .demo import random_walk
from .env import ForjaEnv
from .recipes import RecipeBook
from .world import ROCHA, WorldParams, generate


def test_generator_invariants(seeds=range(30)):
    for s in seeds:
        w = generate(WorldParams(), seed=s)
        assert (w.region_terrain == ROCHA).sum() >= w.params.min_rock
        assert any(v for (n, *_), v in w.facts.items() if n == "ferro"), s
        for (n, a, b), v in w.facts.items():
            if n in ("ferro", "carvao") and v:            # U2, U3
                assert w.facts[("rocha", a, b)], (s, n, a, b)
            if n == "argila" and v:                         # U4
                regs = [(a, b)] + w.neighbors_region((a, b))
                assert any(w.facts[("agua", *x)] for x in regs), (s, a, b)
        assert w.passable(w.start)


def test_knowledge_sound(seeds=range(10)):
    """Π nunca contradiz o mundo (com e sem regras)."""
    for s in seeds:
        w = generate(WorldParams(), seed=s)
        for rules in (True, False):
            env = ForjaEnv(w, use_rules=rules)
            random_walk(env, 800, seed=s)
            assert env.kb.consistent_with(w), (s, rules)


def test_determinism():
    a, b = generate(seed=7), generate(seed=7)
    assert (a.terrain == b.terrain).all() and a.facts == b.facts


def test_crafting_chain():
    """Fabricar à mão a cadeia tábua → bancada → picareta."""
    w = generate(seed=3)
    env = ForjaEnv(w)
    book = RecipeBook()
    env.inv.update({"madeira": 3, "pedra": 2})
    for _ in range(3):                                  # 3 madeiras → 6 tábuas
        assert env.craft(book.for_item("tabua")[0])
    assert env.craft(book.for_item("bancada")[0]) and env.place("bancada")
    assert env.craft(book.for_item("picareta")[0])
    assert env.inv["picareta"] == 1


if __name__ == "__main__":
    for f in (test_generator_invariants, test_knowledge_sound, test_determinism, test_crafting_chain):
        f()
        print("ok", f.__name__)
