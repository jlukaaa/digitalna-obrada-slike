"""Testovi mjerenja boje (HSV, elipsa u pravougaoniku, kružni opseg nijanse)."""

import numpy as np
import pytest

from varoa.klasicno.boja import (
    histogrami, maska_elipse, maska_okvira, medijan_boje, opseg, rez_kruga, u_hsv, u_opsegu,
    u_opsegu_kanala,
)


def _pikseli(h, s=200, v=100):
    h = np.asarray(h)
    return np.stack([h, np.full_like(h, s), np.full_like(h, v)], axis=1).astype(np.uint8)


def test_hsv_je_opencv_skala():
    slika = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)  # crvena, zelena, plava
    hsv = u_hsv(slika)
    assert hsv[0, :, 0].tolist() == [0, 60, 120]
    assert hsv[0, :, 1].tolist() == [255, 255, 255]
    assert hsv[0, :, 2].tolist() == [255, 255, 255]


def test_elipsa_centar_unutra_uglovi_van():
    maska = maska_elipse((40, 60), (10, 10, 40, 20))
    assert maska[20, 30]                       # centar
    assert not maska[10, 10] and not maska[29, 49]   # uglovi pravougaonika
    assert not maska[:10].any() and not maska[:, :10].any()   # ništa van pravougaonika


def test_elipsa_povrsina_je_pi_cetvrtina():
    maska = maska_elipse((200, 200), (20, 30, 120, 80))
    assert maska.sum() == pytest.approx(np.pi / 4 * 120 * 80, rel=0.02)


def test_elipsa_prazan_okvir():
    assert not maska_elipse((10, 10), (2, 2, 0, 5)).any()


def test_okviri_unija():
    maska = maska_okvira((10, 10), [(0, 0, 2, 2), (5, 5, 3, 3)])
    assert maska.sum() == 4 + 9
    assert maska[6, 6] and not maska[3, 3]


def test_histogrami_duzine_i_zbir():
    p = _pikseli([0, 0, 179, 90])
    hist = histogrami(p)
    assert len(hist["h"]) == 180 and len(hist["s"]) == 256 and len(hist["v"]) == 256
    assert hist["h"][0] == 2 and hist["h"][179] == 1
    assert all(hist[k].sum() == 4 for k in hist)


def test_opseg_bez_prelaza():
    p = _pikseli(np.arange(10, 31))           # H 10..30
    o = opseg(p, 0, 100)
    assert o["h"] == (10, 30)
    assert o["s"] == (200, 200) and o["v"] == (100, 100)


def test_opseg_odbacuje_krajeve():
    h = np.r_[np.full(4, 50), np.full(92, 20), np.full(4, 0)]   # po 4% na krajevima (manje od 5%)
    o = opseg(_pikseli(h), 5, 95)
    assert o["h"] == (20, 20)


def test_opseg_nijanse_prelazi_preko_nule():
    h = np.r_[np.arange(172, 180), np.arange(0, 7)]          # crvena oko nule
    o = opseg(_pikseli(h), 0, 100)
    assert o["h"] == (172, 6)
    assert 7 <= rez_kruga(h) <= 171                          # rez je u praznini, a ne usred grupe


def test_u_opsegu_kruzno():
    v = np.array([170, 175, 0, 5, 10, 90])
    assert u_opsegu_kanala(v, (172, 6), kruzno=True).tolist() == [False, True, True, True, False, False]
    assert u_opsegu_kanala(v, (5, 90)).tolist() == [False, False, False, True, True, True]


def test_u_opsegu_sva_tri_kanala():
    p = np.array([[5, 200, 100], [5, 10, 100], [100, 200, 100]], dtype=np.uint8)
    rez = u_opsegu(p, {"h": (175, 10), "s": (150, 255), "v": (50, 150)})
    assert rez["h"].tolist() == [True, True, False]
    assert rez["s"].tolist() == [True, False, True]
    assert rez["sve"].tolist() == [True, False, False]


def test_medijan_boje_kruzno():
    h = [176, 177, 178, 1, 2]                 # medijan oko 178, a ne oko 90
    assert medijan_boje(_pikseli(h))[0] == 178


def test_prazni_pikseli_greska():
    with pytest.raises(ValueError):
        opseg(np.zeros((0, 3), dtype=np.uint8))
