"""Prikaz kandidata i objašnjenje odluke (#104) – umjetna pčela iz testova #102."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from varoa.fuzija import NEMA, PROVJERI, VAROA
from varoa.klasicno.histogram_boje import napravi_model as model_boje
from varoa.klasicno.histogram_boje import u_prostor
from varoa.klasicno.predobrada import normalizuj, ucitaj_postavke
from varoa.klasicno.skor_mrlje import OSOBINE
from varoa.klasicno.tijelo import maska_tijela
from varoa.predikcija import analiziraj_pcelu
from varoa.prikaz import (
    CRVENA, NARANDZASTA, ZUTA, boja_skora, mrlje_za_prikaz, nacrtaj_kandidate, objasnjenje, opis_najboljeg, prikazi,
)
from test_analiza_pcele import modeli, pcela


@pytest.fixture(scope="module")
def postavke():
    return ucitaj_postavke()


@pytest.fixture(scope="module")
def klasicno(postavke):
    """Isti mali model klasične grane kao u test_analiza_pcele.py."""
    n = postavke["normalizacija"]
    norm = normalizuj(pcela(), n)
    tijelo = maska_tijela(norm, n["referenca_pozadine"], **postavke["maska_tijela"]) > 0
    krug = np.zeros(tijelo.shape, np.uint8)
    cv2.circle(krug, (75, 150), 12, 1, -1)
    lab = u_prostor(norm, "lab")
    tezine = [0.0] * len(OSOBINE)
    tezine[OSOBINE.index("omjer_srednji")] = 3.0
    return {
        "boja": model_boje(lab[(krug > 0) & tijelo], lab[(krug == 0) & tijelo], "lab", nivoa=16),
        "maska": {"prag_omjera": 0.5, "otvaranje": 3, "zatvaranje": 3},
        "skor": {"osobine": list(OSOBINE), "srednja": [0.0] * len(OSOBINE), "std": [1.0] * len(OSOBINE),
                 "tezine": tezine, "presjek": -1.0},
        "prag_slike": 0.5,
    }


def test_boja_skora():
    assert boja_skora(0.2, 0.93) == ZUTA
    assert boja_skora(0.5, 0.93) == NARANDZASTA
    assert boja_skora(0.93, 0.93) == CRVENA


def test_kandidat_oko_grinje_i_isti_skor(klasicno, postavke):
    m = modeli(klasicno, postavke, 0.5)
    slika = pcela()
    a = analiziraj_pcelu(slika, m)
    mrlje = mrlje_za_prikaz(slika, m)
    assert len(mrlje) == 1
    assert mrlje[0]["skor"] == pytest.approx(a.skor_klasicno)          # isti skor kao #102
    assert mrlje[0]["okvir"] == a.kandidati[0]["okvir"]
    assert 300 < mrlje[0]["povrsina"] < 600                          # krug r = 12 → ~450 px
    assert mrlje[0]["okruglost"] > 0.7


def test_crtanje(klasicno, postavke):
    m = modeli(klasicno, postavke, 0.5)
    slika = pcela()
    crtez = nacrtaj_kandidate(slika, mrlje_za_prikaz(slika, m), 0.93, uvecanje=2)
    assert crtez.shape == (600, 300, 3) and crtez.dtype == np.uint8
    crveno = (crtez == CRVENA).all(axis=2)
    assert crveno.sum() > 50                                         # skor > 0,93 → crveni obris
    ys, xs = np.nonzero(crveno)
    assert 100 < np.median(xs) < 200 and 240 < np.median(ys) < 360   # oko "grinje" (75, 150) × 2


def test_crtanje_bez_kandidata():
    slika = pcela(grinja=False)
    crtez = nacrtaj_kandidate(slika, [], 0.93, uvecanje=3)
    assert crtez.shape == (900, 450, 3)
    assert opis_najboljeg([]) == "Klasična grana nije našla nijednog kandidata."


@pytest.mark.parametrize("prag_cnn, grinja, odluka, rijec", [
    (0.0, True, VAROA, "obje grane"),
    (1.01, False, NEMA, "nijedna grana"),
    (0.0, False, PROVJERI, "CNN vidi varou"),
    (1.01, True, PROVJERI, "klasična grana nalazi"),
])
def test_prikazi_i_objasnjenje(klasicno, postavke, prag_cnn, grinja, odluka, rijec):
    m = modeli(klasicno, postavke, prag_cnn)
    slika = pcela(grinja=grinja)
    a = analiziraj_pcelu(slika, m)
    assert a.odluka == odluka
    p = prikazi(slika, a, m)
    assert rijec in p.tekst
    assert p.slika.shape == (600, 300, 3)
    if grinja:
        assert p.najbolji is not None and "Najjači kandidat" in p.tekst
    else:
        assert p.najbolji is None and p.kandidati == [] and "nije našla" in p.tekst


def test_objasnjenje_siguran_cnn():
    a = SimpleNamespace(p_cnn=0.97, skor_klasicno=0.2, odluka=VAROA)
    t = objasnjenje(a, 0.72, 0.93, prag_sigurnog_cnn=0.95)
    assert "CNN je siguran" in t and "0,97" in t
    with pytest.raises(ValueError):
        objasnjenje(SimpleNamespace(p_cnn=0.1, skor_klasicno=0.1, odluka="nesto"), 0.72, 0.93)


def test_objasnjenje_blizu_praga():
    t = objasnjenje(SimpleNamespace(p_cnn=0.7201, skor_klasicno=0.929, odluka=NEMA), 0.7206, 0.93)
    assert "0,720 < 0,721" in t and "0,929 < 0,930" in t


def test_napomena_za_nepogodnu(klasicno, postavke):
    m = modeli(klasicno, postavke, 0.5)
    slika = pcela(ose=(15, 40), grinja=False)
    p = prikazi(slika, analiziraj_pcelu(slika, m), m)
    assert "nepouzdan" in p.tekst


# ---------- slike iz košnice (#114) ----------

def test_objasnjenje_kosnice():
    from varoa.prikaz import objasnjenje_kosnice
    assert objasnjenje_kosnice(0.91, 0.7206).startswith("Provjeri ručno: CNN vidi varou (p = 0,91 ≥ 0,72)")
    assert objasnjenje_kosnice(0.12, 0.7206).startswith("Nema varoe")


def test_nacrtaj_mjesta_visina_i_boja():
    from varoa.prikaz import LJUBICASTA, VISINA_PRIKAZA, nacrtaj_mjesta
    slika = np.full((300, 150, 3), 100, np.uint8)
    bez = nacrtaj_mjesta(slika, [])
    assert bez.shape == (VISINA_PRIKAZA, 300, 3) and not (bez == LJUBICASTA).all(axis=-1).any()
    sa = nacrtaj_mjesta(slika, [{"okvir": (60, 140, 20, 20)}])
    assert (sa == LJUBICASTA).all(axis=-1).any()


def test_prikazi_kosnicu_provjeri_i_nema(monkeypatch):
    from test_interfejs import MODELI, dodaj_pcelu, drvo
    from varoa import interfejs, prikaz
    from varoa.predikcija import Analiza
    monkeypatch.setattr(interfejs, "analiziraj_pcelu", lambda s, m: Analiza(0.9, 0.1, "varoa", 0.35, True, []))
    pc = [p for p in interfejs.analiziraj_sliku(dodaj_pcelu(drvo(), (800, 600), 30), MODELI) if p.analiza][0]
    r = prikaz.prikazi_kosnicu(pc, 0.72)
    assert r.slika.shape[0] == prikaz.VISINA_PRIKAZA
    assert "pomoć pri pregledu, nije odluka" in r.tekst and "Košnica 6" in r.tekst
    pc.analiza = Analiza(0.1, 0.1, "nema varoe", 0.35, True, [])
    pozvano = []
    monkeypatch.setattr(prikaz, "mjesta_nove_grane", lambda *a, **k: pozvano.append(1))
    r = prikaz.prikazi_kosnicu(pc, 0.72)
    assert r.tekst.startswith("Nema varoe") and r.kandidati == [] and pozvano == []
