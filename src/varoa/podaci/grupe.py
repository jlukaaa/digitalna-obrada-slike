"""Grupe skoro istih slika: povezane komponente grafa parova (#76).

Ako je A skoro ista kao B, a B kao C, onda su A, B i C jedna grupa (ista pčela iz
uzastopnih kadrova), čak i kad A i C nisu par. Cijela grupa ide u isti dio podjele.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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

def opis_grupa(grupa: np.ndarray, klase) -> dict:
    """Brojevi o grupama, za izbor praga.

    Ulaz:
        grupa: iz ``grupe_iz_parova``.
        klase: klasa svake slike, istim redom.
    Izlaz:
        grupa (ukupno), grupa_sa_vise_slika, slika_u_grupama (u grupama sa bar 2 slike),
        najveca_grupa (broj slika), mjesovitih_grupa (grupe sa obje klase).
    """
    grupa = np.asarray(grupa)
    velicine = pd.Series(np.asarray(klase)).groupby(grupa).size()
    vise = velicine >= 2
    broj_klasa = pd.Series(np.asarray(klase)).groupby(grupa).nunique()
    return {
        "grupa": len(velicine),
        "grupa_sa_vise_slika": int(vise.sum()),
        "slika_u_grupama": int(velicine[vise].sum()),
        "najveca_grupa": int(velicine.max()),
        "mjesovitih_grupa": int((broj_klasa > 1).sum()),
    }
