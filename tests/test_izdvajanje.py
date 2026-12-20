"""Izdvajanje pčela iz slike košnice (#100) – umjetne slike: svijetlo "drvo" sa šumom, tamne elipse kao pčele."""

import cv2
import numpy as np
import pytest

from varoa.kosnica.izdvajanje import izdvoji_pcele, osobine_mrlje, ucitaj_postavke

D = 492                     # dužina pčele iz configs/kosnica.yaml


@pytest.fixture(scope="module")
def post():
    return ucitaj_postavke()


def drvo(h=1200, w=1600, seed=0):
    """Svijetla pozadina sa blagim šumom (šare drveta)."""
    rng = np.random.default_rng(seed)
    slika = np.full((h, w, 3), (200, 170, 120), np.float32) + rng.normal(0, 6, (h, w, 1))
    return np.clip(slika, 0, 255).astype(np.uint8)


def dodaj_pcelu(slika, centar, ugao, duzina=D, sirina=0.4, seed=1):
    """Tamna elipsa sa jakom teksturom (dlake, pruge) – da prođe filter oštrine."""
    maska = np.zeros(slika.shape[:2], np.uint8)
    cv2.ellipse(maska, centar, (duzina // 2, round(sirina * duzina / 2)), ugao, 0, 360, 1, -1)
    rng = np.random.default_rng(seed)
    tekstura = np.clip(55 + rng.normal(0, 25, slika.shape[:2]), 0, 255)
    for k in range(3):
        slika[..., k] = np.where(maska > 0, tekstura, slika[..., k])
    return slika


def dobre(izrezi):
    return [iz for iz in izrezi if iz.razlog is None]


def test_osobine_elipse():
    m = np.zeros((300, 300), np.uint8)
    cv2.ellipse(m, (150, 150), (100, 40), 30, 0, 360, 1, -1)
    o = osobine_mrlje(m > 0)
    assert o["duzina"] == pytest.approx(200, rel=0.03)
    assert o["sirina"] == pytest.approx(80, rel=0.05)
    assert o["ugao"] == pytest.approx(30, abs=1)
    assert o["solidnost"] > 0.97


def test_prazna_slika(post):
    assert dobre(izdvoji_pcele(drvo(), post)) == []


def test_jedna_pcela(post):
    izrezi = dobre(izdvoji_pcele(dodaj_pcelu(drvo(), (800, 600), 30), post))
    assert len(izrezi) == 1
    iz = izrezi[0]
    assert iz.duzina == pytest.approx(D, rel=0.1)
    assert ((iz.ugao - 120 + 90) % 180) - 90 == pytest.approx(0, abs=5)    # 30° od x-ose = 120° od vertikale
    assert iz.maska.shape == iz.slika.shape[:2]


def test_sjena_nije_pcela(post):
    slika = drvo().astype(np.float32)
    slika[400:800, 500:1100] *= 0.85                      # meka sjena: 15 % tamnije
    assert izdvoji_pcele(slika.astype(np.uint8), post) == []


def test_dvije_spojene(post):
    slika = dodaj_pcelu(drvo(), (800, 600), 0)
    slika = dodaj_pcelu(slika, (800, 600), 90, seed=2)    # krst: dvije pčele preko druge
    izrezi = izdvoji_pcele(slika, post)
    assert dobre(izrezi) == []
    assert [iz.razlog for iz in izrezi] == ["spojene"]


def test_pcela_na_rubu(post):
    izrezi = izdvoji_pcele(dodaj_pcelu(drvo(), (150, 600), 0), post)   # pola pčele van kadra
    assert izrezi and all(iz.razlog == "rub" for iz in izrezi)


def test_letvica_se_uklanja(post):
    slika = drvo()
    slika[:, 1300:1330] = (70, 55, 40)                    # tamni prorez od vrha do dna
    slika = dodaj_pcelu(slika, (700, 600), 0)
    izrezi = dobre(izdvoji_pcele(slika, post))
    assert len(izrezi) == 1                               # samo pčela, prorez nije "pčela"
    assert izrezi[0].okvir[0] < 1000


def test_mutna_pcela(post):
    slika = dodaj_pcelu(drvo(), (800, 600), 0)
    slika = cv2.GaussianBlur(slika, (0, 0), 12)           # jako zamućenje (pokret)
    izrezi = izdvoji_pcele(slika, post)
    assert [iz.razlog for iz in izrezi] == ["mutna"]
