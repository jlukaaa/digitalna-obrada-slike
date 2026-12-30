"""Analiza osobina grinje naspram lažnih mrlja (#114) – na umjetnim slikama."""

from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from test_analiza_pcele import klasicno, pcela, postavke  # noqa: F401  (fixture)
from varoa.kosnica import osobine as o


def test_iou_i_nadji_izrez():
    assert o.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert o.iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    izrezi = [SimpleNamespace(okvir=(0, 0, 100, 100)), SimpleNamespace(okvir=(500, 500, 100, 100))]
    assert o.nadji_izrez(izrezi, (505, 498, 100, 100)) is izrezi[1]
    assert o.nadji_izrez(izrezi, (300, 300, 50, 50)) is None
    assert o.nadji_izrez([], (0, 0, 1, 1)) is None


def test_krug_na_izlazu_prati_matricu():
    M = np.array([[0.5, 0, 10], [0, 0.5, 20]])         # umanjenje 2× + pomak
    m = o.krug_na_izlazu(100, 200, 20, M, 0.5, (300, 150))
    ys, xs = np.nonzero(m)
    assert abs(xs.mean() - 60) < 1 and abs(ys.mean() - 120) < 1
    assert abs(2 * np.sqrt(m.sum() / np.pi) - 20) < 2


def _tijelo_sa_mrljom(boja_mrlje=(60, 30, 30)):
    slika = np.full((300, 150, 3), (136, 220, 184), np.uint8)
    cv2.ellipse(slika, (75, 150), (40, 110), 0, 0, 360, (200, 140, 60), -1)
    cv2.circle(slika, (75, 200), 12, boja_mrlje, -1)
    tijelo = np.zeros((300, 150), np.uint8)
    cv2.ellipse(tijelo, (75, 150), (40, 110), 0, 0, 360, 1, -1)
    regija = np.zeros((300, 150), np.uint8)
    cv2.circle(regija, (75, 200), 12, 1, -1)
    return slika, tijelo > 0, regija > 0


def test_osobine_regije_tamna_mrlja():
    slika, tijelo, regija = _tijelo_sa_mrljom()
    r = o.osobine_regije(o.u_lab(slika), regija, tijelo, regija)
    assert r["dL"] < -20 and r["dE"] > 20
    assert r["kontrast_L"] > 20
    assert abs(r["precnik"] - 25) < 2
    assert abs(r["polozaj_y"] - 200 / 300) < 0.02 and r["polozaj_x"] < 0.05


def test_osobine_regije_ista_boja_kao_tijelo():
    slika, tijelo, regija = _tijelo_sa_mrljom((200, 140, 60))
    r = o.osobine_regije(o.u_lab(slika), regija, tijelo, regija)
    assert r["dE"] < 1 and abs(r["kontrast_L"]) < 1


def test_osobine_prazne_regije():
    slika, tijelo, regija = _tijelo_sa_mrljom()
    r = o.osobine_regije(o.u_lab(slika), np.zeros_like(regija), tijelo, regija)
    assert all(np.isnan(v) for v in r.values())


def test_regije_pcele_grinja_i_kandidat(klasicno, postavke):  # noqa: F811
    slika = pcela()
    tijelo = np.zeros((300, 150), np.uint8)
    cv2.ellipse(tijelo, (75, 150), (40, 110), 0, 0, 360, 1, -1)
    prevod = SimpleNamespace(slika=slika, maska=tijelo > 0, matrica=np.array([[1.0, 0, 0], [0, 1.0, 0]]), skala=1.0)
    sa = o.regije_pcele(prevod, [(75, 150, 12)], klasicno, postavke)
    vrste = [r["vrsta"] for r in sa]
    assert vrste.count("grinja") == 1 and "kandidat_na_grinji" in vrste
    bez = o.regije_pcele(prevod, [], klasicno, postavke)
    assert {r["vrsta"] for r in bez} == {"kandidat"}


def test_pcele_za_analizu_samo_train_i_krugovi():
    podjela = [
        {"izrez": "a", "dio": "train", "izvor": "pregled", "oznaka": "1", "original": "x", "okvir": "(0,0,1,1)"},
        {"izrez": "b", "dio": "train", "izvor": "pregled", "oznaka": "1", "original": "x", "okvir": "(0,0,1,1)"},
        {"izrez": "c", "dio": "train", "izvor": "pregled", "oznaka": "0", "original": "x", "okvir": "(0,0,1,1)"},
        {"izrez": "d", "dio": "train", "izvor": "nasumicno", "oznaka": "0", "original": "x", "okvir": "(0,0,1,1)"},
        {"izrez": "e", "dio": "train", "izvor": "nasumicno", "oznaka": "0", "original": "x", "okvir": "(0,0,1,1)"},
        {"izrez": "f", "dio": "test", "izvor": "pregled", "oznaka": "1", "original": "x", "okvir": "(0,0,1,1)"},
    ]
    oznake = {"d": {"oznaka": "bez_varoe"}, "e": {"oznaka": "nesigurno"}}
    krugovi = [{"izrez": "a", "cx": "5", "cy": "6", "r": "3"}, {"izrez": "b", "cx": "", "cy": "", "r": ""},
               {"izrez": "f", "cx": "1", "cy": "1", "r": "1"}]
    p = {r["izrez"]: r for r in o.pcele_za_analizu(podjela, oznake, krugovi)}
    assert set(p) == {"a", "c", "d"}                      # b: ne vidi se, e: nesigurno, f: test
    assert p["a"]["krugovi"] == [(5.0, 6.0, 3.0)] and p["c"]["oznaka"] == 0


def test_auc_i_sazetak():
    assert o.auc([5, 6, 7], [1, 2, 3]) == 1.0
    assert o.auc([1, 2], [1, 2]) == 0.5
    assert np.isnan(o.auc([], [1]))
    regije = pd.DataFrame({"vrsta": ["grinja"] * 3 + ["kandidat"] * 4,
                           **{k: [10, 11, 12, 1, 2, 3, 4] for k in o.OSOBINE}})
    s = o.sazetak(regije)
    assert list(s.osobina) == list(o.OSOBINE)
    assert (s.auc == 1.0).all() and (s.razdvajanje == 1.0).all()
    assert "izrez" not in s.columns


@pytest.mark.parametrize("tacka, ocekivano", [((0, 0), (100, 50)), ((20, 10), (110, 55))])
def test_ekran_u_original(tacka, ocekivano):
    from varoa.kosnica.oznacavanje import ekran_u_original
    assert ekran_u_original(tacka, (100, 50), 2.0) == ocekivano
