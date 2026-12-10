"""Testovi mjerenja boje (HSV, elipsa u pravougaoniku, kružni opseg nijanse) i maske kandidata."""

import cv2
import numpy as np
import pytest

from varoa.klasicno.boja import (
    histogrami, maska_elipse, maska_kandidata, maska_okvira, medijan_boje, opseg, rez_kruga, u_hsv,
    u_opsegu, u_opsegu_kanala,
)
from varoa.klasicno.predobrada import ucitaj_postavke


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


# ---------- maska_kandidata ----------

SIVA = (128, 128, 128)


def _rgb(h, s, v):
    """Boja zadata u OpenCV HSV → RGB trojka."""
    return tuple(int(k) for k in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2RGB)[0, 0])


VAROA = _rgb(155, 85, 130)            # sredina opsega iz configs/klasicno.yaml
POLEN = _rgb(15, 90, 170)             # žuto-narandžasta


def _slika_sa_elipsom(boja=VAROA, centar=(75, 150), ose=(12, 11)):
    """Siva slika 300 × 150 sa ispunjenom elipsom (oko veličine grinje); vraća (slika, maska elipse)."""
    slika = np.full((300, 150, 3), SIVA, dtype=np.uint8)
    cv2.ellipse(slika, centar, ose, 0, 0, 360, boja, -1)
    elipsa = np.zeros((300, 150), dtype=np.uint8)
    cv2.ellipse(elipsa, centar, ose, 0, 0, 360, 255, -1)
    return slika, elipsa > 0


def test_maska_izdvaja_elipsu():
    slika, elipsa = _slika_sa_elipsom()
    maska = maska_kandidata(slika)
    assert maska.dtype == np.uint8 and maska.shape == (300, 150)
    assert set(np.unique(maska)) <= {0, 255}
    assert not (maska[~elipsa] > 0).any()                    # van elipse ništa
    assert (maska[elipsa] > 0).mean() >= 0.95                # elipsa skoro sva


def test_polen_i_siva_nisu_kandidati():
    slika, _ = _slika_sa_elipsom(boja=POLEN)
    assert not maska_kandidata(slika).any()


def test_otvaranje_uklanja_rastrkane_piksele():
    slika = np.full((60, 60, 3), SIVA, dtype=np.uint8)
    for r, k in ((10, 10), (30, 40), (50, 20)):
        slika[r, k] = VAROA                                  # pojedinačni pikseli boje varoe
    assert maska_kandidata(slika, otvaranje=0, zatvaranje=0).sum() == 3 * 255
    assert not maska_kandidata(slika).any()


def test_zatvaranje_popunjava_rupu():
    slika, _ = _slika_sa_elipsom()
    slika[149:152, 74:77] = (250, 250, 250)                  # odsjaj 3 × 3 usred grinje
    assert maska_kandidata(slika, zatvaranje=0)[150, 75] == 0
    assert maska_kandidata(slika)[150, 75] == 255


def test_presjek_sa_tijelom():
    slika, elipsa = _slika_sa_elipsom()
    tijelo = np.zeros((300, 150), dtype=np.uint8)
    tijelo[:, :75] = 255                                     # tijelo samo lijeva polovina
    maska = maska_kandidata(slika, tijelo)
    assert not maska[:, 75:].any()
    assert maska[:, :75].any()


def test_opseg_nijanse_preko_nule():
    slika = np.full((40, 80, 3), SIVA, dtype=np.uint8)
    slika[10:30, 5:25] = _rgb(2, 200, 150)                   # crvena, H = 2
    slika[10:30, 30:50] = _rgb(176, 200, 150)                # crvena, H = 176
    slika[10:30, 55:75] = _rgb(90, 200, 150)                 # zelena, H = 90
    maska = maska_kandidata(slika, h=(172, 6), s=(100, 255), v=(100, 255))
    assert maska[20, 15] == 255 and maska[20, 40] == 255
    assert not maska[:, 52:].any()


def test_parametri_iz_konfiguracije():
    postavke = ucitaj_postavke()["boja_varoe"]
    assert set(postavke) == {"h", "s", "v", "otvaranje", "zatvaranje"}
    slika, _ = _slika_sa_elipsom()
    np.testing.assert_array_equal(maska_kandidata(slika, **postavke), maska_kandidata(slika))


def test_pogresni_ulazi():
    slika, _ = _slika_sa_elipsom()
    with pytest.raises(ValueError):
        maska_kandidata(slika, h=(150, 200))                 # H ide samo do 179
    with pytest.raises(ValueError):
        maska_kandidata(slika, tijelo=np.zeros((10, 10), dtype=np.uint8))
