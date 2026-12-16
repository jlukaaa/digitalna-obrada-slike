"""Testovi oblika kandidata na nacrtanim oblicima (krug, elipsa, izdužen pravougaonik)."""

import cv2
import numpy as np
import pytest

from varoa.klasicno.oblik import KLJUCEVI, kandidati, mrlje, najbolji, odnos_osa, osobine_slike
from varoa.klasicno.predobrada import ucitaj_postavke


def _maska(*crtanja, oblik=(200, 200)):
    """Prazna maska na kojoj se izvrše zadana crtanja (bijelo = 255)."""
    m = np.zeros(oblik, dtype=np.uint8)
    for crtaj in crtanja:
        crtaj(m)
    return m


def krug(c, r):
    return lambda m: cv2.circle(m, c, r, 255, -1)


def elipsa(c, ose):
    return lambda m: cv2.ellipse(m, c, ose, 0, 0, 360, 255, -1)


def pravougaonik(p1, p2):
    return lambda m: cv2.rectangle(m, p1, p2, 255, -1)


def test_krug_je_okrugao():
    m = mrlje(_maska(krug((100, 100), 12)))[0]          # veličina grinje (oko 24 px)
    assert m["okruglost"] >= 0.85
    assert m["odnos_osa"] == pytest.approx(1, abs=0.05)
    assert m["solidnost"] >= 0.9
    assert m["povrsina"] == pytest.approx(np.pi * 12 ** 2, rel=0.05)


def test_elipsa_izmedju_kruga_i_pravougaonika():
    k = mrlje(_maska(krug((100, 100), 12)))[0]
    e = mrlje(_maska(elipsa((100, 100), (16, 8))))[0]   # 2 : 1
    p = mrlje(_maska(pravougaonik((70, 95), (129, 104))))[0]
    assert e["odnos_osa"] == pytest.approx(2, abs=0.15)
    assert p["okruglost"] < e["okruglost"] < k["okruglost"]


def test_izduzen_pravougaonik():
    p = mrlje(_maska(pravougaonik((70, 95), (129, 104))))[0]   # 60 × 10 = 6 : 1
    assert p["okruglost"] <= 0.5
    assert p["odnos_osa"] == pytest.approx(6, abs=0.3)


def test_filter_zadrzi_samo_oblik_grinje():
    maska = _maska(
        krug((40, 40), 12),                              # grinja: prolazi
        krug((150, 40), 4),                              # premala
        krug((100, 140), 30),                            # prevelika
        pravougaonik((10, 180), (69, 189)),              # izdužena
    )
    lista = kandidati(maska, min_povrsina=150, max_povrsina=1500, max_odnos_osa=3.5)
    assert len(mrlje(maska)) == 4
    assert len(lista) == 1
    assert lista[0]["centar"] == pytest.approx((40, 40), abs=1)


def test_prazna_maska_nema_kandidata():
    assert kandidati(np.zeros((50, 50), dtype=np.uint8)) == []
    assert najbolji([]) is None


def test_najbolji_je_najveci():
    a = {"okruglost": 0.90, "povrsina": 300}
    b = {"okruglost": 0.40, "povrsina": 520}
    assert najbolji([a, b]) is b                         # veća površina, iako manje okrugla


def test_odnos_osa_linija():
    assert odnos_osa(np.zeros(10), np.arange(10)) == np.inf
    assert odnos_osa(np.array([5]), np.array([5])) == 1.0


def _pcela(sa_grinjom: bool):
    """Umjetna pčela: pozadina referentne boje, smeđe tijelo, opciono grinja u boji varoe."""
    postavke = ucitaj_postavke()
    pozadina = tuple(int(x) for x in postavke["normalizacija"]["referenca_pozadine"])
    slika = np.full((300, 150, 3), pozadina, dtype=np.uint8)
    cv2.ellipse(slika, (75, 150), (40, 110), 0, 0, 360, (150, 110, 50), -1)
    if sa_grinjom:
        varoa = cv2.cvtColor(np.uint8([[[155, 90, 130]]]), cv2.COLOR_HSV2RGB)[0, 0]
        cv2.ellipse(slika, (75, 130), (12, 11), 0, 0, 360, tuple(int(x) for x in varoa), -1)
    return slika, postavke


def test_osobine_slike_isti_kljucevi_i_bez_kandidata():
    slika, postavke = _pcela(sa_grinjom=False)
    osobine = osobine_slike(slika, postavke)
    assert tuple(osobine) == KLJUCEVI
    assert osobine["broj_kandidata"] == 0
    assert osobine["povrsina_najboljeg"] == 0 and osobine["okruglost_najboljeg"] == 0


def test_osobine_slike_sa_grinjom():
    slika, postavke = _pcela(sa_grinjom=True)
    osobine = osobine_slike(slika, postavke)
    assert tuple(osobine) == KLJUCEVI
    assert osobine["broj_kandidata"] == 1
    assert osobine["povrsina_najboljeg"] == pytest.approx(np.pi * 12 * 11, rel=0.15)
    assert osobine["okruglost_najboljeg"] >= 0.8
    assert 0 < osobine["udio_boje_varoe"] < 0.1


def test_parametri_iz_konfiguracije():
    oblik = ucitaj_postavke()["oblik"]
    assert set(oblik) == {"min_povrsina", "max_povrsina", "max_odnos_osa", "min_okruglost"}
    assert 0 < oblik["min_povrsina"] < oblik["max_povrsina"]
    assert oblik["max_odnos_osa"] >= 1


def test_min_okruglost():
    maska = _maska(krug((40, 40), 12), pravougaonik((100, 100), (159, 109)))   # krug i 6 : 1
    sve = kandidati(maska, min_povrsina=100, max_povrsina=3000, max_odnos_osa=10)
    stroge = kandidati(maska, min_povrsina=100, max_povrsina=3000, max_odnos_osa=10, min_okruglost=0.6)
    assert len(sve) == 2 and len(stroge) == 1
    assert stroge[0]["centar"] == pytest.approx((40, 40), abs=1)


def test_koraci_sa_uklanjanjem_odsjaja():
    import copy
    slika, postavke = _pcela(sa_grinjom=True)
    slika[128:133, 73:78] = 250                                    # odsjaj 5 × 5 usred grinje
    bez = osobine_slike(slika, postavke)
    sa_postavke = copy.deepcopy(postavke)
    sa_postavke["odsjaj"]["ukljuceno"] = True
    sa = osobine_slike(slika, sa_postavke)
    assert tuple(sa) == KLJUCEVI and sa["broj_kandidata"] == 1
    assert sa["povrsina_najboljeg"] >= bez["povrsina_najboljeg"]     # rupa od odsjaja popunjena
    assert postavke["odsjaj"]["ukljuceno"] is False                  # podrazumijevano isključeno
