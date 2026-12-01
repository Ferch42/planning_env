"""Demonstração: gera mundos, mostra estatísticas e desenha mapas.

Uso:  python -m forja.demo [--seeds 0 1 2] [--size 100] [--out forja/img]
"""
from __future__ import annotations

import argparse
import os
import random
from collections import Counter

from .env import MOVES, ForjaEnv
from .recipes import RecipeBook
from .render import draw_world
from .world import OBJECT_TYPES, WorldParams, generate


def random_walk(env: ForjaEnv, steps: int, seed: int = 0, pick_prob: float = 0.3):
    """Passeio aleatório que às vezes pega e larga objetos (para testes)."""
    rng = random.Random(seed)
    d = rng.choice(list(MOVES))
    for _ in range(steps):
        if env.pos in env.objects and rng.random() < pick_prob:
            env.pick()
            continue
        if env.load and rng.random() < 0.02:
            env.drop(rng.choice([o for o in OBJECT_TYPES if env.hold[o]] or ["pedra"]))
            continue
        if rng.random() < 0.05:
            d = rng.choice(list(MOVES))
        if not env.move(d):
            d = rng.choice(list(MOVES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--walk", type=int, default=1500)
    ap.add_argument("--out", default="forja/img")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    book = RecipeBook()
    print("Receitas:", len(book.recipes), "| itens com mais de uma receita:",
          {k: v for k, v in book.alternatives().items() if v > 1})

    for s in a.seeds:
        w = generate(WorldParams(size=a.size), seed=s)
        tot = Counter(w.objects.values())
        terr = Counter(w.terrain_name(q) for q in w.regions())
        print(f"\nsemente {s}: {len(w.regions())} quadrantes {dict(terr)} | objetos {dict(tot)}")
        draw_world(w, path=os.path.join(a.out, f"mapa_{s}.png"))
        for rules in (True, False):
            env = ForjaEnv(w, use_rules=rules)
            before = env.kb.log10_worlds()
            random_walk(env, a.walk, seed=s)
            assert env.kb.consistent_with(w, env.current_counts()), "Π contradiz o mundo"
            st = env.stats()
            print(f"  regras Υ={'sim' if rules else 'não'}: mundos possíveis 10^{before:.0f} → "
                  f"10^{st['log10_mundos']:.0f} após {a.walk} passos; "
                  f"{st['quadrantes_visitados']} quadrantes visitados; segurando {dict(+env.hold)}")
            if rules:
                draw_world(w, kb=env.kb, objects=env.objects, pos=env.pos,
                           path=os.path.join(a.out, f"conhecimento_{s}.png"),
                           title=f"semente {s} · quadrantes visitados após {a.walk} passos")


if __name__ == "__main__":
    main()
