"""Cijeli tok za jednu sliku (#103): izdvajanje (#100) → prevođenje (#101) → analiza (#102).

Bez Gradija, da se može testirati i pokretati na mnogo slika (#105). Interfejs je u app/aplikacija.py.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from varoa.fuzija import PRAG_SIGURNOG_CNN
from varoa.kosnica.izdvajanje import Izrez, izdvoji_pcele
from varoa.kosnica.izdvajanje import ucitaj_postavke as postavke_izdvajanja
from varoa.kosnica.prevodjenje import Prevod, balans_za, u_beealarmed
from varoa.kosnica.prevodjenje import ucitaj_postavke as postavke_prevoda
from varoa.predikcija import Analiza, Modeli, analiziraj_pcelu


@dataclass
class Pcela:
    """Jedna pčela sa slike: odbačena (razlog) ili analizirana."""
    izrez: Izrez | None          # None kad je ulaz već izrez jedne pčele
    prevod: Prevod | None        # None za odbačene i kad je ulaz već izrez
    analiza: Analiza | None      # None za odbačene

    @property
    def razlog(self) -> str | None:
        return None if self.izrez is None else self.izrez.razlog


def analiziraj_sliku(slika: np.ndarray, modeli: Modeli, je_izrez: bool = False, siguran_cnn: bool = False,
                     post_izdvajanja: dict | None = None, post_prevoda: dict | None = None) -> list[Pcela]:
    """Slika (RGB uint8) → lista pčela. je_izrez=True: slika je već izrez jedne pčele u BeeAlarmed formatu."""
    if siguran_cnn:
        fuzija = {**modeli.fuzija, "prag_sigurnog_cnn": PRAG_SIGURNOG_CNN}
        modeli = replace(modeli, fuzija=fuzija)
    if je_izrez:
        return [Pcela(None, None, analiziraj_pcelu(slika, modeli))]

    pi = post_izdvajanja or postavke_izdvajanja()
    pp = post_prevoda or postavke_prevoda()
    balans = balans_za(slika, pp)
    pcele = []
    for iz in izdvoji_pcele(slika, pi):
        if iz.razlog:
            pcele.append(Pcela(iz, None, None))
            continue
        prevod = u_beealarmed(iz, pp, balans)
        pcele.append(Pcela(iz, prevod, analiziraj_pcelu(prevod.slika, modeli)))
    return pcele
