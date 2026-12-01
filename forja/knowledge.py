"""Conhecimento Π do agente sobre os fatos escondidos e as regras Υ.

Π atribui a cada fato escondido V (True), F (False) ou ? (None). O agente
conhece as regras do gerador de mundos (Υ) e as usa para concluir fatos que
não observou diretamente:

  U1  cada região tem exatamente um terreno dominante (oneof campo/floresta/rocha)
  U2  ferro(r)  ⇒ rocha(r)
  U3  carvao(r) ⇒ rocha(r)
  U4  argila(r) ⇒ agua(r) ∨ agua(r') para algum vizinho r'
  U5  região toda observada: fato de presença sem ocorrência vista ⇒ F
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .world import AGUA, DOMINANT, TERRAIN_NAMES, World

Fact = Tuple[str, int, int]
TERR = [TERRAIN_NAMES[t] for t in DOMINANT]   # campo, floresta, rocha
PRESENCE = {"ferro": "ferro", "carvao": "carvao", "argila": "argila"}


class Knowledge:
    def __init__(self, world: World, use_rules: bool = True):
        self.world = world
        self.use_rules = use_rules
        self.value: Dict[Fact, Optional[bool]] = {f: None for f in world.facts}
        n = world.size
        self.seen = np.zeros((n, n), dtype=bool)
        self.log: List[Tuple[Fact, bool, str]] = []   # (fato, valor, motivo)

    # -- consulta ----------------------------------------------------------
    def get(self, f: Fact) -> Optional[bool]:
        return self.value[f]

    def known_count(self) -> int:
        return sum(v is not None for v in self.value.values())

    def unknown(self) -> List[Fact]:
        return [f for f, v in self.value.items() if v is None]

    def consistent_with(self, world: World) -> bool:
        """Π só contém fatos verdadeiros no mundo real (correção, H1)."""
        return all(v is None or world.facts[f] == v for f, v in self.value.items())

    # -- atualização -------------------------------------------------------
    def _set(self, f: Fact, v: bool, why: str) -> bool:
        cur = self.value[f]
        if cur is None:
            self.value[f] = v
            self.log.append((f, v, why))
            return True
        if cur != v:
            raise ValueError(f"Inconsistência em {f}: {cur} vs {v} ({why})")
        return False

    def enter_region(self, reg: Tuple[int, int]) -> None:
        """Evento entrar(r): o agente reconhece o terreno dominante."""
        a, b = reg
        for name in TERR:
            self._set((name, a, b), self.world.facts[(name, a, b)], "obs:entrar")
        self.close()

    def observe_cells(self, cells: Iterable[Tuple[int, int]]) -> None:
        """Φ no nível das células: terreno e recurso das células visíveis."""
        w = self.world
        touched = set()
        for c in cells:
            if self.seen[c]:
                continue
            self.seen[c] = True
            reg = w.region_of(c)
            touched.add(reg)
            res = w.resource[c]
            if res in PRESENCE:
                self._set((PRESENCE[res], *reg), True, "obs:celula")
            if w.terrain[c] == AGUA:
                self._set(("agua", *reg), True, "obs:celula")
        # U5: região inteiramente vista
        for reg in touched:
            if all(self.seen[c] for c in w.region_cells(reg)):
                for name in ("ferro", "carvao", "argila", "agua"):
                    if self.value[(name, *reg)] is None:
                        self._set((name, *reg), False, "U5:regiao-vista")
        self.close()

    def close(self) -> None:
        """Fecho de Π pelas regras Υ (aplicadas até o ponto fixo)."""
        if not self.use_rules:
            return
        w = self.world
        changed = True
        while changed:
            changed = False
            for (a, b) in w.regions():
                tv = {n: self.value[(n, a, b)] for n in TERR}
                # U1: oneof
                if any(v is True for v in tv.values()):
                    for n, v in tv.items():
                        if v is None:
                            changed |= self._set((n, a, b), False, "U1")
                elif sum(v is False for v in tv.values()) == len(TERR) - 1:
                    for n, v in tv.items():
                        if v is None:
                            changed |= self._set((n, a, b), True, "U1")
                # U2/U3: ferro, carvão só em rocha (e contrapositiva)
                for res, rule in (("ferro", "U2"), ("carvao", "U3")):
                    if self.value[(res, a, b)] is True:
                        changed |= self._set(("rocha", a, b), True, rule)
                    if self.value[("rocha", a, b)] is False and self.value[(res, a, b)] is None:
                        changed |= self._set((res, a, b), False, rule)
                # U4: argila precisa de água na região ou num vizinho
                ws = [(a, b)] + w.neighbors_region((a, b))
                wv = [self.value[("agua", *x)] for x in ws]
                if self.value[("argila", a, b)] is None and all(v is False for v in wv):
                    changed |= self._set(("argila", a, b), False, "U4")
                if self.value[("argila", a, b)] is True:
                    unk = [x for x, v in zip(ws, wv) if v is None]
                    if not any(v is True for v in wv) and len(unk) == 1:
                        changed |= self._set(("agua", *unk[0]), True, "U4")
