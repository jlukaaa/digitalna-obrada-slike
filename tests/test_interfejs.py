"""Tok interfejsa (#103) bez browsera: umjetna slika → lista pčela.

Analiza (#102) je zamijenjena lažnom funkcijom, da test provjerava samo tok (modele testira
test_analiza_pcele.py).
"""

import numpy as np
import pytest

from test_izdvajanje import dodaj_pcelu, drvo
from varoa import interfejs
from varoa.kosnica.fotografija import izrez_iz_fotografije
from varoa.predikcija import Analiza, Modeli

MODELI = Modeli(cnn=None, meta={"prag": 0.72}, klasicno={}, postavke_klasicno={},
                fuzija={"prag_klasicno": 0.93, "prag_sigurnog_cnn": None})
IZREZ = np.full((300, 150, 3), (136, 220, 184), np.uint8)     # BeeAlarmed format (samo pozadina)
ZELENA = (133, 214, 180)                                      # pozadina prevoda (configs/prevodjenje.yaml)


def fotografija(ugao=30):
    """Jedna pčela (dužina 220 px) na sivoj pozadini 300 × 400 – kao fotografija, ne kao košnica."""
    rng = np.random.default_rng(0)
    siva = np.full((400, 300, 3), (120, 120, 125), np.float32) + rng.normal(0, 4, (400, 300, 1))
    return dodaj_pcelu(np.clip(siva, 0, 255).astype(np.uint8), (150, 200), ugao, duzina=220)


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


def test_beealarmed_preskace_izdvajanje(pozivi):
    pcele = interfejs.analiziraj_sliku(IZREZ, MODELI, nacin="beealarmed")
    assert len(pcele) == 1 and pcele[0].izrez is None and pcele[0].razlog is None
    assert pozivi == [((300, 150, 3), None)]


def test_fotografija(pozivi):
    pcele = interfejs.analiziraj_sliku(fotografija(), MODELI, nacin="fotografija")
    assert len(pcele) == 1
    p = pcele[0].prevod.slika
    assert p.shape == (300, 150, 3)
    assert tuple(p[0, 0]) == ZELENA and tuple(p[-1, -1]) == ZELENA     # siva pozadina je zamijenjena zelenom
    assert pozivi == [((300, 150, 3), None)]


def test_izrez_iz_fotografije():
    iz = izrez_iz_fotografije(fotografija(ugao=30))
    assert iz.duzina == pytest.approx(220, rel=0.1)
    assert ((iz.ugao - 120 + 90) % 180) - 90 == pytest.approx(0, abs=5)    # 30° od x-ose = 120° od vertikale
    with pytest.raises(ValueError, match="nije nađena"):
        izrez_iz_fotografije(np.full((100, 100, 3), 120, np.uint8))     # prazna slika


def test_nepoznat_nacin():
    with pytest.raises(ValueError, match="Nepoznat način"):
        interfejs.analiziraj_sliku(IZREZ, MODELI, nacin="video")


def test_siguran_cnn_ne_mijenja_modele(pozivi):
    interfejs.analiziraj_sliku(IZREZ, MODELI, nacin="beealarmed", siguran_cnn=True)
    assert pozivi == [((300, 150, 3), 0.95)]
    assert MODELI.fuzija["prag_sigurnog_cnn"] is None       # učitani modeli ostaju isti za sljedeću sliku


@pytest.fixture
def cnn_da(monkeypatch):
    """Lažna analiza: CNN i stara klasična grana kažu varoa."""
    lazna = Analiza(0.9, 0.99, "varoa", 0.35, True, [])
    monkeypatch.setattr(interfejs, "analiziraj_pcelu", lambda slika, modeli: lazna)


def test_kosnica_odluka_po_114(cnn_da):
    """Na slici košnice nema automatskog "varoa": CNN ≥ prag → provjeri ručno (#114)."""
    pcele = interfejs.analiziraj_sliku(dodaj_pcelu(drvo(), (800, 600), 30), MODELI)
    assert [pc.analiza.odluka for pc in pcele if pc.analiza] == ["provjeri ručno"]


def test_fotografija_zadrzava_fuziju(cnn_da):
    pcele = interfejs.analiziraj_sliku(fotografija(), MODELI, nacin="fotografija")
    assert pcele[0].analiza.odluka == "varoa"
