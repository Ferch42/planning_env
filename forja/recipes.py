"""Árvore de fabricação E/OU do domínio Forja.

Cada item pode ter várias receitas (OU). Cada receita exige um multiconjunto de
ingredientes (E) e, opcionalmente, estar ao lado de uma estação já colocada no
mapa. Os recursos básicos não têm receita: são coletados no mapa.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Recursos coletáveis no mapa e o que é preciso para coletá-los.
RESOURCES: Dict[str, Optional[str]] = {
    "madeira": None,             # floresta, à mão
    "fibra": None,               # campo, à mão
    "pedra": None,               # rocha, à mão
    "argila": None,              # areia perto de água, à mão
    "carvao": "picareta",        # veio em rocha
    "ferro": "picareta",         # veio em rocha
}

# Itens que, depois de fabricados, são colocados no mapa e servem de estação.
STATIONS = {"bancada", "forno"}

# Itens usados para modificar o terreno (atravessar água).
PLACEABLE = {"ponte"}


@dataclass(frozen=True)
class Recipe:
    output: str
    inputs: Tuple[Tuple[str, int], ...]
    station: Optional[str] = None
    qty: int = 1
    name: str = ""

    def label(self) -> str:
        ins = " + ".join(f"{n}×{k}" if k > 1 else n for n, k in self.inputs)
        st = f" [{self.station}]" if self.station else ""
        return f"{self.output} ← {ins}{st}"


def _r(output, inputs, station=None, qty=1, name=""):
    return Recipe(output, tuple(sorted(inputs.items())), station, qty, name)


# Receitas. Os comentários marcam os pontos de escolha (OU).
RECIPES: List[Recipe] = [
    _r("tabua", {"madeira": 1}, qty=2),
    _r("corda", {"fibra": 2}),
    _r("bancada", {"tabua": 3}),
    _r("picareta", {"tabua": 2, "pedra": 2}, "bancada"),
    # OU: forno de pedra ou de argila
    _r("forno", {"pedra": 6}, "bancada", name="forno-pedra"),
    _r("forno", {"argila": 4, "pedra": 1}, "bancada", name="forno-argila"),
    # OU: combustível carvão ou madeira
    _r("lingote", {"ferro": 1, "carvao": 1}, "forno", name="lingote-carvao"),
    _r("lingote", {"ferro": 1, "madeira": 3}, "forno", name="lingote-madeira"),
    _r("tijolo", {"argila": 2}, "forno"),
    # OU: ponte de madeira e corda, ou de pedra
    _r("ponte", {"tabua": 2, "corda": 1}, "bancada", name="ponte-madeira"),
    _r("ponte", {"pedra": 3}, "bancada", name="ponte-pedra"),
    _r("serra", {"lingote": 2, "tabua": 1}, "bancada"),
    # OU: recipiente de tijolo ou de metal
    _r("recipiente", {"tijolo": 3}, "bancada", name="recipiente-tijolo"),
    _r("recipiente", {"lingote": 2}, "bancada", name="recipiente-metal"),
    _r("lanterna", {"lingote": 1, "carvao": 1, "corda": 1}, "bancada"),
]


@dataclass
class RecipeBook:
    recipes: List[Recipe] = field(default_factory=lambda: list(RECIPES))

    def for_item(self, item: str) -> List[Recipe]:
        return [r for r in self.recipes if r.output == item]

    @property
    def items(self) -> List[str]:
        out = sorted({r.output for r in self.recipes})
        return out

    def alternatives(self) -> Dict[str, int]:
        """Número de receitas por item; > 1 é um ponto de escolha (OU)."""
        d: Dict[str, int] = {}
        for r in self.recipes:
            d[r.output] = d.get(r.output, 0) + 1
        return d

    def depth(self, item: str, _memo=None) -> int:
        """Profundidade mínima do item na árvore (recurso básico = 0)."""
        memo = {} if _memo is None else _memo
        if item in memo:
            return memo[item]
        if item in RESOURCES:
            tool = RESOURCES[item]
            memo[item] = 0 if tool is None else self.depth(tool, memo)
            return memo[item]
        memo[item] = 10 ** 6  # evita ciclos
        best = min(
            1 + max([self.depth(n, memo) for n, _ in r.inputs]
                    + ([self.depth(r.station, memo)] if r.station else []))
            for r in self.for_item(item)
        )
        memo[item] = best
        return best
