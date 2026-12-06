"""Testovi analize slika na umjetnim slikama (jednobojne i prugaste PIL slike)."""

import json

import numpy as np
import pytest
from PIL import Image

from varoa.podaci.analiza import (
    BINOVA_H,
    bhattacharyya,
    boja_pozadine_bocno,
    cohenov_d,
    analiziraj_skup,
    histogram_nijanse,
    histogram_po_klasi,
    rezolucije,
    sazetak_po_klasi,
    statistike_slike,
)


def _jednobojna(boja, velicina=(40, 30)):
    return Image.new("RGB", velicina, boja)


def test_velicina_i_omjer():
    mjere, _ = statistike_slike(_jednobojna((10, 20, 30), (40, 30)))
    assert (mjere["sirina"], mjere["visina"]) == (40, 30)
    assert mjere["omjer"] == pytest.approx(40 / 30)


def test_svjetlina_i_kontrast():
    crna_bijela = np.zeros((10, 10, 3), dtype=np.uint8)
    crna_bijela[:, 5:] = 255                                  # pola crno, pola bijelo
    mjere, _ = statistike_slike(Image.fromarray(crna_bijela))
    assert mjere["svjetlina"] == pytest.approx(127.5)
    assert mjere["kontrast"] == pytest.approx(127.5)

    mjere, _ = statistike_slike(_jednobojna((90, 90, 90)))
    assert mjere["svjetlina"] == pytest.approx(90)
    assert mjere["kontrast"] == pytest.approx(0)


@pytest.mark.parametrize("boja, ugao", [
    ((255, 0, 0), 0), ((0, 255, 0), 120), ((0, 0, 255), 240), ((255, 255, 0), 60),
])
def test_nijansa_ciste_boje(boja, ugao):
    mjere, histogram = statistike_slike(_jednobojna(boja))
    razlika = (mjere["h_srednja"] - ugao + 180) % 360 - 180   # kružna razlika
    assert abs(razlika) < 2
    assert histogram.sum() == pytest.approx(1)
    sirina_bina = 360 / BINOVA_H
    centar = (histogram.argmax() + 0.5) * sirina_bina
    assert abs((centar - ugao + 180) % 360 - 180) <= sirina_bina   # isti ili susjedni bin (PIL zaokružuje H)
    assert mjere["udio_obojenih"] == 1


def test_nijansa_kruzna_srednja():
    """Crvena oko 0°: pola slike ~350°, pola ~10° → srednja ~0°, a ne 180°."""
    niz = np.zeros((10, 10, 3), dtype=np.uint8)
    niz[:, :5] = (255, 0, 42)     # ~350°
    niz[:, 5:] = (255, 42, 0)     # ~10°
    mjere, _ = statistike_slike(Image.fromarray(niz))
    assert min(mjere["h_srednja"], 360 - mjere["h_srednja"]) < 3


def test_pozadina_sa_rubova():
    """Zelena pozadina, u sredini "pčela" druge boje: pozadina se mjeri samo sa rubova."""
    niz = np.full((300, 150, 3), (136, 220, 184), dtype=np.uint8)
    niz[100:200, 50:100] = (150, 60, 40)
    mjere, _ = statistike_slike(niz)                          # numpy ulaz, kao u klasičnoj grani
    assert (mjere["pozadina_r"], mjere["pozadina_g"], mjere["pozadina_b"]) == (136, 220, 184)
    assert (mjere["sirina"], mjere["visina"]) == (150, 300)


def test_histogram_nijanse_ravnomjerno():
    """Svaki od 255 nivoa nijanse jednom → svaki bin dobije isti broj nivoa."""
    assert list(histogram_nijanse(np.arange(255), 51)) == [5] * 51
    assert list(histogram_nijanse(np.arange(255), 17)) == [15] * 17
    assert BINOVA_H == 51


def test_histogram_nijanse_granice_i_255():
    h = histogram_nijanse(np.array([0, 4, 5, 254, 255]), 51)
    assert (h[0], h[1], h[50]) == (3, 1, 1)                   # 0, 4 i 255 (= 0°) u bin 0; 5 u bin 1
    assert h.sum() == 5


def test_broj_binova_mora_dijeliti_255():
    with pytest.raises(ValueError, match="mora dijeliti 255"):
        histogram_nijanse(np.arange(255), 36)
    with pytest.raises(ValueError, match="mora dijeliti 255"):
        statistike_slike(_jednobojna((255, 0, 0)), binova_h=36)


def test_pozadina_bocno_ne_vidi_gornji_i_donji_rub():
    """Gornji i donji rub crveni (kao pčela koja ih dodiruje), bočni zeleni.

    Slika je široka i niska, pa crveni rubovi čine većinu sva četiri ruba:
    stara mjera vidi crvenu, a bočna i dalje zelenu pozadinu.
    """
    zelena, crvena = (136, 220, 184), (200, 40, 30)
    niz = np.full((60, 300, 3), zelena, dtype=np.uint8)
    niz[:5] = crvena
    niz[-5:] = crvena
    assert list(boja_pozadine_bocno(niz)) == list(zelena)

    mjere, _ = statistike_slike(niz)
    assert (mjere["pozadina_bocno_r"], mjere["pozadina_bocno_g"], mjere["pozadina_bocno_b"]) == zelena
    assert (mjere["pozadina_r"], mjere["pozadina_g"], mjere["pozadina_b"]) == crvena


def test_siva_slika_nema_nijansu():
    mjere, histogram = statistike_slike(_jednobojna((120, 120, 120)))
    assert np.isnan(mjere["h_srednja"])
    assert mjere["udio_obojenih"] == 0
    assert not histogram.any()


def test_cohenov_d():
    a, b = np.array([1.0, 2, 3]), np.array([1.0, 2, 3])
    assert cohenov_d(a, b) == 0
    assert cohenov_d(a + 1, b) == pytest.approx(1.0)          # pomak za jednu std
    assert cohenov_d(np.ones(3), np.ones(3)) == 0             # bez rasipanja
    assert cohenov_d(np.array([1.0, 2, np.nan]), np.array([1.0, 2])) == 0


def test_bhattacharyya():
    p = np.array([0.5, 0.5, 0, 0])
    assert bhattacharyya(p, p) == pytest.approx(1)
    assert bhattacharyya(p, np.array([0, 0, 0.5, 0.5])) == 0


@pytest.fixture
def izvor(tmp_path):
    """Umjetni dataset: varoa = tamne crvenkaste 30×40, bez_varoe = svijetle žute 40×40, ose."""
    folder = tmp_path / "bee_dataset"
    (folder / "images_300").mkdir(parents=True)
    oznake = {}
    for i in range(6):
        oznake[f"v{i}.jpeg"] = {"varroa": True, "pollen": False, "wasps": False, "cooling": False}
        _jednobojna((120, 30 + i, 20), (30, 40)).save(folder / "images_300" / f"v{i}.jpeg")
        oznake[f"b{i}.jpeg"] = {"varroa": False, "pollen": i % 2 == 0, "wasps": False, "cooling": False}
        _jednobojna((220, 200 + i, 40), (40, 40)).save(folder / "images_300" / f"b{i}.jpeg")
    oznake["osa.jpeg"] = {"varroa": False, "pollen": False, "wasps": True, "cooling": False}
    _jednobojna((0, 0, 0)).save(folder / "images_300" / "osa.jpeg")
    oznake["nema.jpeg"] = {"varroa": False, "pollen": False, "wasps": False, "cooling": False}
    (folder / "data.json").write_text(json.dumps(oznake), encoding="utf-8")
    return folder


def test_analiziraj_skup(izvor):
    tabela, histogrami = analiziraj_skup(izvor, napredak=False)
    assert len(tabela) == 12                                  # bez ose i bez slike koja nedostaje
    assert histogrami.shape == (12, BINOVA_H)
    assert set(tabela["klasa"]) == {"varoa", "bez_varoe"}
    assert tabela["polen"].sum() == 3                         # b0, b2, b4 nose polen
    assert not tabela.loc[tabela["klasa"] == "varoa", "polen"].any()
    assert not tabela["hladi"].any()

    rez = rezolucije(tabela)
    assert rez.set_index("rezolucija").loc["30×40", "varoa"] == 6
    assert rez.set_index("rezolucija").loc["40×40", "bez_varoe"] == 6

    sazetak = sazetak_po_klasi(tabela).set_index("mjera")
    assert "ime" not in sazetak.columns                       # u CSV ne idu imena slika
    assert sazetak.loc["svjetlina", "cohenov_d"] < -0.8       # varoa umjetno tamnija
    assert sazetak.loc["sirina", "varoa_srednja"] == 30

    po_klasi = histogram_po_klasi(tabela, histogrami)
    assert bhattacharyya(po_klasi["varoa"], po_klasi["bez_varoe"]) < 0.5


def test_analiziraj_skup_sa_obradom(izvor):
    """Obrada se primijeni prije mjerenja: ovdje sve slike postanu iste, pa razlike nestanu."""
    def u_sivo(slika):
        return np.full_like(slika, 100)

    tabela, _ = analiziraj_skup(izvor, obrada=u_sivo, sirina_ruba=3, napredak=False)
    assert (tabela["svjetlina"] == 100).all()
    assert sazetak_po_klasi(tabela).set_index("mjera").loc["svjetlina", "cohenov_d"] == 0
