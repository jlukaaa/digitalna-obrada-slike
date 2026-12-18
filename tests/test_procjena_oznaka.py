"""Testovi pripisivanja mrlja označenim grinjama i polenu, i mjera za filter."""

import csv

import cv2
import numpy as np
import pytest

from varoa.klasicno.oblik import mrlje
from varoa.klasicno.oznacavanje import FAJL, FOLDER, dodaj_oznake, redovi_slike
from varoa.klasicno.procjena_oznaka import (
    GRINJA, POLEN, TIJELO, auc, kvalitet_grinja, lazne_mrlje, pokrivenost, pripisi_mrlje, rezime,
    ucitaj_oznacene_train,
)


def _maska_sa_krugovima(*krugovi, oblik=(200, 200)):
    m = np.zeros(oblik, dtype=np.uint8)
    for c, r in krugovi:
        cv2.circle(m, c, r, 255, -1)
    return m


def test_pripisi_grinju_i_tijelo():
    maska = _maska_sa_krugovima(((50, 50), 12), ((150, 150), 12), ((150, 40), 4))
    lista = mrlje(maska)
    vrste, promasene = pripisi_mrlje(lista, maska.shape, [(38, 38, 24, 24)], "varoa")
    assert promasene == 0
    po_centru = {tuple(round(c) for c in m["centar"]): v for m, v in zip(lista, vrste)}
    assert po_centru[(50, 50)] == GRINJA
    assert po_centru[(150, 150)] == TIJELO and po_centru[(150, 40)] == TIJELO


def test_pripisi_promasenu_grinju_i_polen():
    maska = _maska_sa_krugovima(((50, 50), 12))
    lista = mrlje(maska)
    assert pripisi_mrlje(lista, maska.shape, [(150, 150, 20, 20)], "varoa") == ([TIJELO], 1)
    assert pripisi_mrlje(lista, maska.shape, [(40, 40, 20, 20)], "polen") == ([POLEN], 0)


def test_rezime_filtera():
    g = {"povrsina": 450, "odnos_osa": 1.4, "okruglost": 0.7}
    sitna = {"povrsina": 50, "odnos_osa": 1.0, "okruglost": 0.9}
    velika_lazna = {"povrsina": 900, "odnos_osa": 1.2, "okruglost": 0.5}
    slike = [
        ("varoa", [(g, GRINJA), (sitna, TIJELO), (velika_lazna, TIJELO)]),   # najveća je lažna
        ("varoa", [(dict(g), GRINJA)]),
        ("polen", [(dict(sitna), POLEN), (dict(velika_lazna), TIJELO)]),
    ]
    f = {"min_povrsina": 200, "max_povrsina": 3100, "max_odnos_osa": 3.5}
    r = rezime(slike, f, promasene=1, pokrivenosti=[0.9, 0.7, 0.0])
    assert r["grinja_u_maski"] == 2 and r["grinja_prolazi"] == 2 and r["broj_grinja"] == 3
    assert r["najbolji_je_grinja"] == 1 and r["slika_sa_varoom"] == 2
    assert r["lazni_po_slici_varoa"] == 0.5 and r["lazni_po_slici_polen"] == 1.0
    assert r["lazni_po_slici"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["okruglost_grinje_med"] == 0.7 and r["odnos_osa_grinje_med"] == 1.4
    assert r["okruglost_laznih_med"] == 0.5          # samo lažne ≥ 200 px (dvije velike)
    assert r["pokrivenost_grinje_med"] == 0.7
    bez = rezime(slike, None)
    assert bez["lazni_po_slici"] == pytest.approx(4 / 3, abs=1e-3)
    assert np.isnan(bez["pokrivenost_grinje_med"])
    stroga = rezime(slike, dict(f, min_okruglost=0.8))
    assert stroga["grinja_prolazi"] == 0 and stroga["lazni_po_slici"] == 0


def test_auc():
    assert auc([3, 4, 5], [0, 1, 2]) == 1.0
    assert auc([0, 1], [5, 6]) == 0.0
    assert auc([1, 1], [1, 1]) == 0.5
    assert auc([2, 0], [1]) == 0.5
    assert np.isnan(auc([], [1]))


def test_ucitaj_samo_train(tmp_path):
    rezultati, dataset = tmp_path / "rez", tmp_path / "ds"
    dataset.mkdir()
    with open(dataset / "podjela.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["ime", "klasa", "dio"])
        w.writeheader()
        w.writerows([{"ime": "a.jpeg", "klasa": "varoa", "dio": "train"},
                     {"ime": "b.jpeg", "klasa": "varoa", "dio": "val"}])
    fajl = rezultati / FOLDER / FAJL
    dodaj_oznake(fajl, redovi_slike("a.jpeg", "varoa", [(1, 2, 3, 4)]))
    dodaj_oznake(fajl, redovi_slike("b.jpeg", "varoa", [(1, 2, 3, 4)]))
    dodaj_oznake(fajl, redovi_slike("c.jpeg", "polen", []))                # preskočena
    tabela, van = ucitaj_oznacene_train(rezultati, dataset)
    assert tabela["ime"].tolist() == ["a.jpeg"] and van == 1
    assert tabela.loc[0, "sirina"] == 3


def test_pokrivenost():
    maska = np.zeros((100, 100), dtype=np.uint8)
    maska[:, :50] = 255
    p = pokrivenost(maska, [(10, 10, 20, 20), (40, 40, 20, 20), (70, 70, 20, 20)])
    assert p[0] == 1.0 and p[2] == 0.0
    assert p[1] == pytest.approx(0.5, abs=0.05)


# ---------- kvalitet maske (#92) ----------

def test_kvalitet_grinje_pokrivena_i_spojena():
    # grinja 1: krug tačno na elipsi; grinja 2: spojena sa velikim pravougaonikom (tijelo)
    maska = _maska_sa_krugovima(((50, 50), 12))
    maska[130:190, 100:190] = 255
    k = kvalitet_grinja(maska, [(38, 38, 24, 24), (138, 138, 24, 24)])
    assert k[0][0] > 0.95 and 0.9 < k[0][1] < 1.2
    assert k[1][0] == 1.0 and k[1][1] > 5


def test_kvalitet_grinje_bez_maske():
    assert kvalitet_grinja(np.zeros((100, 100), np.uint8), [(10, 10, 20, 20)]) == [(0.0, 0.0)]


def test_lazne_mrlje_broji_velike_van_oznaka():
    maska = _maska_sa_krugovima(((50, 50), 12), ((150, 150), 12), ((150, 40), 4))
    assert lazne_mrlje(maska, 150) == 2                       # mali krug (≈ 50 px) se ne broji
    assert lazne_mrlje(maska, 150, iskljuci=[(38, 38, 24, 24)]) == 1
