"""Testovi normalizacije na umjetnim slikama."""

import cv2
import numpy as np
import pytest

from varoa.klasicno.predobrada import (
    balans_prema_pozadini,
    boja_pozadine,
    izjednaci_svjetlinu,
    normalizuj,
    ucitaj_postavke,
    ukloni_sum,
)

REFERENCA = [136, 220, 184]


def _slika(pozadina, objekat=(150, 60, 40)):
    """Slika 300×150: jednolična pozadina, u sredini pravougaonik "pčela"."""
    slika = np.full((300, 150, 3), pozadina, dtype=np.uint8)
    slika[100:200, 50:100] = objekat
    return slika


def test_boja_pozadine_ignorise_sredinu():
    slika = _slika((120, 200, 170))
    assert list(boja_pozadine(slika)) == [120, 200, 170]


def test_balans_vraca_pozadinu_na_referencu():
    slika = _slika((120, 200, 170))
    rezultat = balans_prema_pozadini(slika, REFERENCA)
    assert np.allclose(boja_pozadine(rezultat), REFERENCA, atol=1)


def test_balans_ogranicava_faktor():
    slika = _slika((50, 50, 50))  # previše tamno: bez granice faktor bi bio 2.7, 4.4, 3.7
    rezultat = balans_prema_pozadini(slika, REFERENCA, max_faktor=1.4)
    assert list(boja_pozadine(rezultat)) == [70, 70, 70]


def test_balans_ne_prelazi_255():
    slika = _slika((100, 100, 100), objekat=(250, 250, 250))
    rezultat = balans_prema_pozadini(slika, REFERENCA)
    assert rezultat.dtype == np.uint8
    assert rezultat[150, 75].min() == 255


def test_ukloni_sum_nepoznat_filter():
    with pytest.raises(ValueError, match="Nepoznat filter"):
        ukloni_sum(_slika((120, 200, 170)), "gausov")


def test_clahe_ne_mijenja_nijansu():
    slika = _slika((120, 200, 170))
    rezultat = izjednaci_svjetlinu(slika)
    h_prije = cv2.cvtColor(slika, cv2.COLOR_RGB2HSV)[..., 0].astype(int)
    h_poslije = cv2.cvtColor(rezultat, cv2.COLOR_RGB2HSV)[..., 0].astype(int)
    assert np.abs(h_prije - h_poslije).max() <= 2


def test_normalizuj_sa_postavkama_iz_repoa():
    p = ucitaj_postavke()["normalizacija"]
    slika = _slika((120, 200, 170))
    rezultat = normalizuj(slika, p)
    assert rezultat.shape == slika.shape
    assert rezultat.dtype == np.uint8
