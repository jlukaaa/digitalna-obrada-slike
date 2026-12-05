"""Testovi maske tijela na nacrtanoj pčeli."""

import cv2
import numpy as np

from varoa.klasicno.tijelo import maska_tijela, udaljenost_od_pozadine

POZADINA = [136, 220, 184]


def _pcela():
    """Smeđa elipsa (tijelo) sa nogom, rupom i komadom druge pčele u uglu."""
    slika = np.full((300, 150, 3), POZADINA, dtype=np.uint8)
    cv2.ellipse(slika, (75, 150), (40, 100), 0, 0, 360, (150, 90, 40), -1)  # tijelo
    cv2.line(slika, (35, 150), (0, 150), (60, 40, 30), 4)  # noga lijevo
    cv2.circle(slika, (75, 120), 6, POZADINA, -1)  # rupa u tijelu
    cv2.rectangle(slika, (130, 0), (149, 20), (150, 90, 40), -1)  # druga pčela u uglu
    return slika


def test_udaljenost_pozadine_je_nula():
    slika = np.full((10, 10, 3), POZADINA, dtype=np.uint8)
    assert udaljenost_od_pozadine(slika, POZADINA).max() == 0


def test_maska_je_crno_bijela_iste_velicine():
    maska = maska_tijela(_pcela(), POZADINA)
    assert maska.shape == _pcela().shape[:2]
    assert set(np.unique(maska)) <= {0, 255}


def test_tijelo_je_u_maski():
    maska = maska_tijela(_pcela(), POZADINA)
    assert maska[150, 75] == 255


def test_rupa_je_popunjena():
    maska = maska_tijela(_pcela(), POZADINA)
    assert maska[120, 75] == 255


def test_noga_je_uklonjena():
    maska = maska_tijela(_pcela(), POZADINA)
    assert maska[150, 5] == 0


def test_druga_pcela_je_uklonjena():
    maska = maska_tijela(_pcela(), POZADINA)
    assert maska[10, 140] == 0


def test_prazna_slika_ne_puca():
    prazna = np.full((300, 150, 3), POZADINA, dtype=np.uint8)
    assert maska_tijela(prazna, POZADINA).max() == 0


def test_udio_tijela():
    from varoa.klasicno.tijelo import udio_tijela

    maska = np.zeros((10, 10), dtype=np.uint8)
    maska[:5] = 255                                  # gornja polovina je tijelo
    assert udio_tijela(maska) == 0.5
