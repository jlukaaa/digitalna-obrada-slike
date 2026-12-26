"""Tok interfejsa (#103) bez browsera: umjetna slika košnice → lista pčela.

Analiza (#102) je zamijenjena lažnom funkcijom, da test provjerava samo tok (modele testira
test_analiza_pcele.py).
"""

import numpy as np
import pytest

from test_izdvajanje import dodaj_pcelu, drvo
from varoa import interfejs
from varoa.predikcija import Analiza, Modeli

MODELI = Modeli(cnn=None, meta={"prag": 0.72}, klasicno={}, postavke_klasicno={},
                fuzija={"prag_klasicno": 0.93, "prag_sigurnog_cnn": None})
IZREZ = np.full((300, 150, 3), (136, 220, 184), np.uint8)     # BeeAlarmed format (samo pozadina)


@pytest.fixture
def pozivi(monkeypatch):
    """Lažna analiza: zapamti oblik slike i prag "sigurnog CNN-a", vrati "nema varoe"."""
    zapis = []

    def lazna(slika, modeli):
        zapis.append((slika.shape, modeli.fuzija["prag_sigurnog_cnn"]))
        return Analiza(0.1, 0.2, "nema varoe", 0.35, True, [])

    monkeypatch.setattr(interfejs, "analiziraj_pcelu", lazna)
    return zapis


def test_slika_kosnice(pozivi):
    pcele = interfejs.analiziraj_sliku(dodaj_pcelu(drvo(), (800, 600), 30), MODELI)
    dobre = [pc for pc in pcele if pc.analiza]
    assert len(dobre) == 1
    assert dobre[0].prevod.slika.shape == (300, 150, 3)
    assert pozivi == [((300, 150, 3), None)]          # analiza dobija PREVEDENU sliku, ne sirovi isječak


def test_odbacene_bez_analize(pozivi):
    pcele = interfejs.analiziraj_sliku(dodaj_pcelu(drvo(), (150, 600), 0), MODELI)   # pola pčele van kadra
    assert pcele and all(pc.analiza is None and pc.razlog == "rub" for pc in pcele)
    assert pozivi == []


def test_izrez_preskace_izdvajanje(pozivi):
    pcele = interfejs.analiziraj_sliku(IZREZ, MODELI, je_izrez=True)
    assert len(pcele) == 1 and pcele[0].izrez is None and pcele[0].razlog is None
    assert pozivi == [((300, 150, 3), None)]


def test_siguran_cnn_ne_mijenja_modele(pozivi):
    interfejs.analiziraj_sliku(IZREZ, MODELI, je_izrez=True, siguran_cnn=True)
    assert pozivi == [((300, 150, 3), 0.95)]
    assert MODELI.fuzija["prag_sigurnog_cnn"] is None       # učitani modeli ostaju isti za sljedeću sliku
