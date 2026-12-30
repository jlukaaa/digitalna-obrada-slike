"""Cijeli tok za jednu sliku (#103): izdvajanje (#100) → prevođenje (#101) → analiza (#102).

Bez Gradija, da se može testirati i pokretati na mnogo slika (#105). Interfejs je u app/aplikacija.py.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from varoa.fuzija import PRAG_SIGURNOG_CNN
from varoa.kosnica.fotografija import izrez_iz_fotografije
from varoa.kosnica.izdvajanje import Izrez, izdvoji_pcele
from varoa.kosnica.klasicno import odluka_kosnica
from varoa.kosnica.izdvajanje import ucitaj_postavke as postavke_izdvajanja
from varoa.kosnica.prevodjenje import Prevod, balans_za, u_beealarmed
from varoa.kosnica.prevodjenje import ucitaj_postavke as postavke_prevoda
from varoa.predikcija import Analiza, Modeli, analiziraj_pcelu

NACINI = ("kosnica", "fotografija", "beealarmed")


@dataclass
class Pcela:
    """Jedna pčela sa slike: odbačena (razlog) ili analizirana."""
    izrez: Izrez | None          # None kad je ulaz već BeeAlarmed izrez
    prevod: Prevod | None        # None za odbačene i kad je ulaz već BeeAlarmed izrez
    analiza: Analiza | None      # None za odbačene

    @property
    def razlog(self) -> str | None:
        return None if self.izrez is None else self.izrez.razlog


def analiziraj_sliku(slika: np.ndarray, modeli: Modeli, nacin: str = "kosnica", siguran_cnn: bool = False,
                     post_izdvajanja: dict | None = None, post_prevoda: dict | None = None) -> list[Pcela]:
    """Slika (RGB uint8) → lista pčela.

    nacin: "kosnica" – slika ulaza u košnicu, više pčela (izdvajanje #100); odluka po #114:
                       CNN ≥ prag → provjeri ručno, inače nema varoe ("siguran CNN" se ne koristi);
           "fotografija" – jedna pčela na jednoličnoj pozadini, bilo koje veličine;
           "beealarmed" – već izrez 150 × 300 sa zelenom pozadinom (bez izdvajanja i prevođenja).
    """
    if nacin not in NACINI:
        raise ValueError(f"Nepoznat način '{nacin}'; moguće: {', '.join(NACINI)}.")
    if siguran_cnn:
        fuzija = {**modeli.fuzija, "prag_sigurnog_cnn": PRAG_SIGURNOG_CNN}
        modeli = replace(modeli, fuzija=fuzija)
    if nacin == "beealarmed":
        return [Pcela(None, None, analiziraj_pcelu(slika, modeli))]

    pp = post_prevoda or postavke_prevoda()
    balans = balans_za(slika, pp)                # None dok je balans isključen u prevodjenje.yaml
    if nacin == "fotografija":
        iz = izrez_iz_fotografije(slika)
        prevod = u_beealarmed(iz, pp, balans)
        return [Pcela(iz, prevod, analiziraj_pcelu(prevod.slika, modeli))]

    pi = post_izdvajanja or postavke_izdvajanja()
    pcele = []
    for iz in izdvoji_pcele(slika, pi):
        if iz.razlog:
            pcele.append(Pcela(iz, None, None))
            continue
        prevod = u_beealarmed(iz, pp, balans)
        a = analiziraj_pcelu(prevod.slika, modeli)
        pcele.append(Pcela(iz, prevod, replace(a, odluka=odluka_kosnica(a.p_cnn, modeli.meta["prag"]))))
    return pcele
