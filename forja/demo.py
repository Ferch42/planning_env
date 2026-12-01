"""Demonstração: gera mundos, mostra estatísticas e desenha mapas.

Uso:  python -m forja.demo [--seeds 0 1 2] [--size 100] [--out forja/img]
"""
from __future__ import annotations

import argparse
import os
import random
from collections import Counter

from .env import ForjaEnv, MOVES
from .recipes import RecipeBook
from .render import draw_world
from .world import WorldParams, generate


def random_walk(env: ForjaEnv, steps: int, seed: int = 0):
    rng = random.Random(seed)
    d = rng.choice(list(MOVES))
    for _ in range(steps):
        if rng.random() < 0.1:
            d = rng.choice(list(MOVES))
        if not env.move(d):
            d = rng.choice(list(MOVES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--walk", type=int, default=600)
    ap.add_argument("--out", default="forja/img")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    book = RecipeBook()
    alt = book.alternatives()
    print("Receitas:", len(book.recipes), "| itens com mais de uma receita:",
          {k: v for k, v in alt.items() if v > 1})
    print("Profundidade:", {i: book.depth(i) for i in book.items})

    for s in a.seeds:
        w = generate(WorldParams(size=a.size), seed=s)
        facts = w.facts
        c = Counter(k[0] for k, v in facts.items() if v)
        print(f"\nsemente {s}: {len(facts)} fatos escondidos | verdadeiros: {dict(c)}")
        draw_world(w, path=os.path.join(a.out, f"mapa_{s}.png"))
        for rules in (True, False):
            env = ForjaEnv(w, use_rules=rules)
            random_walk(env, a.walk, seed=s)
            assert env.kb.consistent_with(w), "Π contradiz o mundo real"
            st = env.stats()
            print(f"  passeio aleatório de {a.walk} passos, regras Υ={'sim' if rules else 'não'}: "
                  f"{st['fatos_conhecidos']}/{st['fatos_total']} fatos conhecidos, "
                  f"{st['celulas_vistas']} células vistas, {st['eventos']} eventos")
            if rules:
                draw_world(w, kb=env.kb, path=os.path.join(a.out, f"conhecimento_{s}.png"),
                           title=f"semente {s} · o que o agente viu após {a.walk} passos")


if __name__ == "__main__":
    main()
