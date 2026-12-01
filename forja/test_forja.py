"""Testes básicos do domínio Forja.  Uso: python -m forja.test_forja"""
from __future__ import annotations

from .demo import random_walk
from .env import ForjaEnv
from .recipes import RecipeBook
from .world import OBJECT_TYPES, ROCHA, WorldParams, allowed_range, generate


def test_generator_follows_rules(seeds=range(30)):
    for s in seeds:
        w = generate(WorldParams(), seed=s)
        assert (w.region_terrain == ROCHA).sum() >= w.params.min_rock
        assert sum(w.facts[("qtd", "ferro", *q)] for q in w.regions()) >= w.params.min_iron_total
        for q in w.regions():
            t, wat = w.terrain_name(q), w.facts[("agua", *q)]
            real = {o: 0 for o in OBJECT_TYPES}
            for c in w.region_cells(q):
                if c in w.objects:
                    real[w.objects[c]] += 1
            for o in OBJECT_TYPES:
                assert real[o] == w.facts[("qtd", o, *q)], (s, q, o)
                lo, hi = allowed_range(t, wat, o)
                assert real[o] <= hi, (s, q, o, real[o], hi)
        assert w.passable(w.start)


def test_knowledge_sound(seeds=range(10)):
    """Π nunca contradiz o mundo, com e sem regras, pegando e largando objetos."""
    for s in seeds:
        w = generate(WorldParams(), seed=s)
        for rules in (True, False):
            env = ForjaEnv(w, use_rules=rules)
            random_walk(env, 2000, seed=s)
            assert env.kb.consistent_with(w, env.current_counts()), (s, rules)


def test_rules_shrink_worlds():
    w = generate(seed=1)
    a, b = ForjaEnv(w, use_rules=True), ForjaEnv(w, use_rules=False)
    assert a.kb.log10_worlds() < b.kb.log10_worlds()


def test_determinism():
    a, b = generate(seed=7), generate(seed=7)
    assert (a.terrain == b.terrain).all() and a.facts == b.facts and a.objects == b.objects


def test_capacity_and_crafting():
    w = generate(seed=3)
    env = ForjaEnv(w, capacity=6)
    book = RecipeBook()
    tabua, bancada = book.for_item("tabua")[0], book.for_item("bancada")[0]
    env.hold.update({"madeira": 3, "pedra": 2})          # carga 5
    assert env.craft(tabua)                             # 5 − 1 + 2 = 6
    assert not env.craft(tabua)                         # 6 − 1 + 2 = 7 > 6: não cabe
    assert env.drop("pedra") and env.craft(tabua)       # larga 1 pedra: 5 − 1 + 2 = 6
    assert env.load == 6
    assert env.craft(bancada) and env.place("bancada")  # 4 tábuas → bancada → no chão
    assert env.hold["tabua"] == 1 and env.load == 3   # tábua + madeira + pedra


if __name__ == "__main__":
    for f in (test_generator_follows_rules, test_knowledge_sound, test_rules_shrink_worlds,
              test_determinism, test_capacity_and_crafting):
        f()
        print("ok", f.__name__)
