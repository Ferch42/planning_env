"""Domínio Forja-base: grade de fabricação com raio de visão.

Segue o arcabouço da qualificação (cap. 4 e 5):
  - estado (c, x): x = posição na grade (observável), c = teoria completa oculta;
  - c é descrito pelas proposições abaixo e só muda por operadores ligados a eventos;
  - TX não depende de c (nada oculto bloqueia o movimento).

Proposições (P):
  ("tem", p, t)   o ponto de coleta p é fonte inesgotável do recurso t   (estática)
  ("vazio", p)    o ponto p não tem recurso                              (estática)
  ("qtd", i, k)   o agente carrega k unidades do item i, k = 0..capacidade
  ("carga", L)    carga total L = 0..capacidade
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Tuple

RESOURCES = ("madeira", "pedra", "ferro", "carvao")
PRODUCTS = ("tabua", "ferr_pedra", "lingote", "ferr_ferro")
ITEMS = RESOURCES + PRODUCTS
OPTIONS = RESOURCES + (None,)                      # conteúdo possível de um ponto

MOVES = {"N": (-1, 0), "S": (1, 0), "L": (0, 1), "O": (0, -1)}
COLETAR = "coletar"
OFFSETS = ((1, 1), (1, 4), (4, 1), (4, 4))         # pontos de coleta dentro de cada região 6x6

Pos = Tuple[int, int]
Prop = Tuple


@dataclass(frozen=True)
class Recipe:
    name: str
    output: str
    inputs: Tuple[Tuple[str, int], ...]


RECIPES = (
    Recipe("tabua", "tabua", (("madeira", 1),)),
    Recipe("ferr_pedra", "ferr_pedra", (("tabua", 1), ("pedra", 1))),
    Recipe("lingote_carvao", "lingote", (("ferro", 1), ("carvao", 1))),
    Recipe("lingote_madeira", "lingote", (("ferro", 1), ("madeira", 2))),   # alternativa OU, mais cara
    Recipe("ferr_ferro", "ferr_ferro", (("tabua", 1), ("lingote", 1))),
)


@dataclass(frozen=True)
class Params:
    size: int = 13          # lado da grade (ímpar: oficina no centro exato)
    region: int = 6         # lado de uma região
    radius: int = 2         # raio de visão (Chebyshev)
    capacity: int = 4       # carga máxima
    n_points: int = 0       # 0 = todos; senão usa só os k primeiros, espalhados pelas regiões


# ---------------------------------------------------------------- geometria
def region_origin(params: Params, a: int) -> int:
    """Primeira linha (ou coluna) da região a.

    Com lado ímpar (ex.: 13 = 2 × 6 + 1), sobra uma faixa de 1 célula no meio,
    entre as regiões; a oficina fica nela, no centro exato da grade.
    """
    R = params.size // params.region
    extra = params.size - R * params.region
    return a * params.region + (extra if a >= R / 2 else 0)


def points(params: Params) -> List[Pos]:
    R = params.size // params.region
    f = params.region / 6                           # regiões maiores espalham os 4 pontos
    o = lambda a: region_origin(params, a)
    pts = [(o(a) + round(di * f), o(b) + round(dj * f))
           for a in range(R) for b in range(R) for di, dj in OFFSETS]
    if params.n_points:
        # intercala as regiões (1º ponto de cada região, depois o 2º, ...) para espalhar
        k = len(OFFSETS)
        order = [r * k + i for i in range(k) for r in range(R * R)]
        pts = [pts[j] for j in order][:params.n_points]
    return pts


def workshop(params: Params) -> Pos:
    """Centro da grade (exato quando o lado é ímpar)."""
    return (params.size // 2, params.size // 2)


def start(params: Params) -> Pos:
    return (0, 0)


def craft_action(r: Recipe) -> str:
    return "fabricar:" + r.name


def discard_action(item: str) -> str:
    return "descartar:" + item


def actions(params: Params) -> List[str]:
    return list(MOVES) + [COLETAR] + [craft_action(r) for r in RECIPES] + [discard_action(i) for i in ITEMS]


def move(params: Params, x: Pos, a: str) -> Pos:
    """TX: determinística, independente de c. Só as bordas bloqueiam."""
    if a not in MOVES:
        return x
    di, dj = MOVES[a]
    i, j = x[0] + di, x[1] + dj
    if 0 <= i < params.size and 0 <= j < params.size:
        return (i, j)
    return x


# ---------------------------------------------------------------- proposições
def tem(p: int, t: str) -> Prop: return ("tem", p, t)
def vazio(p: int) -> Prop: return ("vazio", p)
def qtd(i: str, k: int) -> Prop: return ("qtd", i, k)
def carga(L: int) -> Prop: return ("carga", L)


def option_prop(p: int, o: Optional[str]) -> Prop:
    return vazio(p) if o is None else tem(p, o)


def point_props(p: int) -> List[Prop]:
    return [option_prop(p, o) for o in OPTIONS]


def inventory_props(params: Params) -> List[Prop]:
    return ([qtd(i, k) for i in ITEMS for k in range(params.capacity + 1)]
            + [carga(L) for L in range(params.capacity + 1)])


def all_props(params: Params) -> List[Prop]:
    return [q for p in range(len(points(params))) for q in point_props(p)] + inventory_props(params)


# ---------------------------------------------------------------- operadores de teoria
@dataclass(frozen=True)
class Op:
    """Operador de teoria ω = (Γpre, Γeff), ligado ao evento (xe, ae, xe)."""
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
    """Conjunto aterrado O, indexado pela transição do evento (xe, ae).

    Num mundo completo, no máximo um operador de cada transição é aplicável.
    """
    cap, ws = params.capacity, workshop(params)
    idx: Dict[Tuple[Pos, str], List[Op]] = {}

    def add(op):
        idx.setdefault((op.xe, op.ae), []).append(op)

    # coletar(p, t): pre tem(p,t), qtd(t,k), carga(L<cap)
    for p, pos in enumerate(points(params)):
        for t in RESOURCES:
            for k in range(cap):
                for L in range(k, cap):
                    add(_op(f"coletar({p},{t})", pos, COLETAR,
                            [tem(p, t), qtd(t, k), carga(L)],
                            [qtd(t, k + 1), carga(L + 1)], [qtd(t, k), carga(L)]))

    # fabricar(r) na oficina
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
                pre = [qtd(i, k_of[i]) for i in involved] + [carga(L)]
                new = [qtd(i, k_of[i] - ins[i]) for i in ins] + [qtd(r.output, k_of[r.output] + 1), carga(L2)]
                old = [qtd(i, k_of[i]) for i in involved] + ([carga(L)] if L2 != L else [])
                add(_op(f"fabricar({r.name})", ws, craft_action(r), pre, new, old))

    # descartar(i) na oficina: libera carga
    for i in ITEMS:
        for k in range(1, cap + 1):
            for L in range(k, cap + 1):
                add(_op(f"descartar({i})", ws, discard_action(i),
                        [qtd(i, k), carga(L)], [qtd(i, k - 1), carga(L - 1)], [qtd(i, k), carga(L)]))
    return idx


# ---------------------------------------------------------------- mundos
@dataclass
class World:
    params: Params
    seed: int
    content: List[Optional[str]]          # recurso de cada ponto (None = vazio)

    def true_props(self) -> set:
        """c0 como conjunto das proposições verdadeiras (teoria completa)."""
        c = {option_prop(p, o) for p, o in enumerate(self.content)}
        c |= {qtd(i, 0) for i in ITEMS}
        c.add(carga(0))
        return c


def generate(params: Params, seed: int) -> World:
    """Sorteia o conteúdo de cada ponto, garantindo ao menos uma fonte de cada recurso."""
    rng = random.Random(seed)
    n = len(points(params))
    while True:
        content = [rng.choice(OPTIONS) for _ in range(n)]
        if all(t in content for t in RESOURCES):
            return World(params, seed, content)
