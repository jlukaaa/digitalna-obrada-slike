"""Testovi lokalnog izgleda (black-hat, LoG, Lab, watershed) na umjetnim slikama."""

import cv2
import numpy as np
import pytest

from varoa.klasicno.boja import maska_kandidata
from varoa.klasicno.lokalni_izgled import (
    black_hat, log_odziv, maska_odsjaja, maska_tamnog, razdvoji_mrlje, svjetlina, u_lab, ukloni_odsjaj,
)


def _siva_sa_mrljama():
    """Svijetla podloga, mala tamna mrlja (r = 12, kao grinja) i velika tamna površina."""
    k = np.full((200, 200), 180, dtype=np.uint8)
    cv2.circle(k, (50, 50), 12, 90, -1)
    cv2.rectangle(k, (100, 20), (190, 180), 90, -1)
    return k


def test_black_hat_mala_mrlja_ostaje_velika_povrsina_ne():
    bh = black_hat(_siva_sa_mrljama(), element=31)
    assert bh[50, 50] == 90                   # 180 − 90: tamnija od okoline za 90
    assert bh[100, 145] == 0                  # sredina velike tamne površine
    assert bh[10, 10] == 0                    # podloga


def test_black_hat_premali_element():
    with pytest.raises(ValueError):
        black_hat(_siva_sa_mrljama(), element=1)


def test_maska_tamnog_na_rgb_slici():
    k = _siva_sa_mrljama()
    slika = np.dstack([k, k, k])
    maska = maska_tamnog(slika, element=31, prag=20)
    assert maska.dtype == np.uint8 and set(np.unique(maska)) <= {0, 255}
    assert maska[50, 50] == 255 and maska[100, 145] == 0
    assert (svjetlina(slika) == k).all()


def test_log_najjaci_za_velicinu_grinje():
    k = _siva_sa_mrljama()[:110, :95]          # samo mala mrlja
    odzivi = {s: float(log_odziv(k, s)[50, 50]) for s in (4, 8, 14)}
    assert odzivi[8] > odzivi[4] and odzivi[8] > odzivi[14]   # r = 12 ≈ 8 · √2
    assert odzivi[8] > 0                                      # tamna mrlja → pozitivno
    with pytest.raises(ValueError):
        log_odziv(k, 0)


def test_lab_crvena_ima_veliko_a():
    lab = u_lab(np.array([[[200, 30, 30], [30, 200, 30], [128, 128, 128]]], dtype=np.uint8))
    a = lab[0, :, 1].astype(int)
    assert a[0] > 150 and a[1] < 100 and abs(a[2] - 128) <= 1   # crvena, zelena, siva


def test_watershed_razdvaja_spojene_mrlje():
    m = np.zeros((100, 200), dtype=np.uint8)
    cv2.circle(m, (60, 50), 20, 255, -1)
    cv2.circle(m, (130, 50), 20, 255, -1)
    cv2.rectangle(m, (60, 46), (130, 54), 255, -1)                 # uski vrat
    assert cv2.connectedComponents((m > 0).astype(np.uint8))[0] - 1 == 1
    r = razdvoji_mrlje(m)
    assert cv2.connectedComponents((r > 0).astype(np.uint8))[0] - 1 == 2
    assert not ((r > 0) & (m == 0)).any()                          # ne dodaje piksele
    assert not razdvoji_mrlje(np.zeros((10, 10), dtype=np.uint8)).any()


def test_uslov_u_maski_kandidata():
    boja = tuple(int(x) for x in cv2.cvtColor(np.uint8([[[155, 85, 130]]]), cv2.COLOR_HSV2RGB)[0, 0])
    slika = np.full((100, 100, 3), 128, dtype=np.uint8)
    cv2.circle(slika, (30, 50), 12, boja, -1)
    cv2.circle(slika, (75, 50), 12, boja, -1)
    uslov = np.zeros((100, 100), dtype=np.uint8)
    uslov[:, :50] = 255                                            # dozvoljena samo lijeva polovina
    bez = maska_kandidata(slika)
    sa = maska_kandidata(slika, uslov=uslov)
    assert bez[50, 30] == 255 and bez[50, 75] == 255
    assert sa[50, 30] == 255 and sa[50, 75] == 0
    with pytest.raises(ValueError):
        maska_kandidata(slika, uslov=np.zeros((5, 5), dtype=np.uint8))


def _grinja_sa_odsjajem():
    """Siva podloga, krug u boji varoe (r = 12) sa bijelim odsjajem 3 × 3 i velikom bijelom površinom."""
    boja = tuple(int(x) for x in cv2.cvtColor(np.uint8([[[155, 85, 130]]]), cv2.COLOR_HSV2RGB)[0, 0])
    slika = np.full((120, 160, 3), 128, dtype=np.uint8)
    cv2.circle(slika, (40, 60), 12, boja, -1)
    slika[59:62, 39:42] = 250                                      # odsjaj
    slika[20:100, 100:150] = 250                                   # velika svijetla površina (nije odsjaj)
    return slika, boja


def test_maska_odsjaja_samo_male_blijede_tacke():
    slika, _ = _grinja_sa_odsjajem()
    m = maska_odsjaja(slika, element=9, prag=30, max_s=60)
    assert m[60, 40] == 255                                        # odsjaj na grinji
    assert m[60, 125] == 0                                         # sredina velike svijetle površine
    zasicena = slika.copy()
    zasicena[59:62, 39:42] = (250, 250, 0)                         # svijetlo, ali jako obojeno
    assert maska_odsjaja(zasicena)[60, 40] == 0
    with pytest.raises(ValueError):
        maska_odsjaja(slika, element=1)


def test_ukloni_odsjaj_popuni_bojom_grinje():
    slika, boja = _grinja_sa_odsjajem()
    ociscena = ukloni_odsjaj(slika)
    assert np.abs(ociscena[60, 40].astype(int) - np.array(boja)).max() <= 12   # sada boja grinje
    maska = maska_odsjaja(slika) > 0
    assert (ociscena[~maska] == slika[~maska]).all()                           # ostalo netaknuto
    bez = np.full((20, 20, 3), 128, dtype=np.uint8)
    assert (ukloni_odsjaj(bez) == bez).all()


def test_odsjaj_vise_ne_pravi_rupu_u_maski():
    slika, _ = _grinja_sa_odsjajem()
    bez_zatvaranja = {"otvaranje": 0, "zatvaranje": 0}
    assert maska_kandidata(slika, **bez_zatvaranja)[60, 40] == 0               # rupa na odsjaju
    assert maska_kandidata(ukloni_odsjaj(slika), **bez_zatvaranja)[60, 40] == 255
