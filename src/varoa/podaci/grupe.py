"""Grupe skoro istih slika: povezane komponente grafa parova (#76).

Ako je A skoro ista kao B, a B kao C, onda su A, B i C jedna grupa (ista pčela iz
uzastopnih kadrova), čak i kad A i C nisu par. Cijela grupa ide u isti dio podjele.
"""

from __future__ import annotations

import numpy as np


def grupe_iz_parova(n: int, parovi) -> np.ndarray:
    """Povezane komponente (union-find).

    Ulaz:
        n: broj slika (indeksi 0 … n − 1).
        parovi: parovi indeksa (i, j), npr. kolone ``i`` i ``j`` iz ``parovi_iznad_praga``.
    Izlaz:
        niz dužine n: broj grupe za svaku sliku. Grupe su numerisane 0, 1, 2 … redom kojim se
        pojavljuju; slika bez para je sama svoja grupa.
    """
    roditelj = list(range(n))             # na početku svaka slika pokazuje sama na sebe

    def korijen(a: int) -> int:
        while roditelj[a] != a:
            roditelj[a] = roditelj[roditelj[a]]   # skraćivanje puta: preskoči jednog "pretka"
            a = roditelj[a]
        return a

    for i, j in parovi:
        ri, rj = korijen(i), korijen(j)
        if ri != rj:
            roditelj[max(ri, rj)] = min(ri, rj)

    broj_grupe: dict[int, int] = {}       # korijen → redni broj grupe
    grupa = np.empty(n, dtype=np.int64)
    for k in range(n):
        r = korijen(k)
        if r not in broj_grupe:
            broj_grupe[r] = len(broj_grupe)
        grupa[k] = broj_grupe[r]
    return grupa
