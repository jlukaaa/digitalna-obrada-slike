"""Nova klasična obrada za košnicu (#114) – na umjetnim slikama."""

import cv2
import numpy as np
import pandas as pd
import pytest

from varoa.kosnica import klasicno as nk


def _pcela(grinja=True, polen=False):
    slika = np.full((300, 150, 3), (136, 220, 184), np.uint8)
    cv2.ellipse(slika, (75, 150), (40, 110), 0, 0, 360, (190, 150, 70), -1)       # žućkasto tijelo
    if grinja:
        cv2.circle(slika, (75, 190), 9, (200, 140, 130), -1)                        # crvenija, manje žuta, ne tamnija
    if polen:
        cv2.circle(slika, (75, 100), 9, (240, 190, 20), -1)                         # žuta
    tijelo = np.zeros((300, 150), np.uint8)
    cv2.ellipse(tijelo, (75, 150), (40, 110), 0, 0, 360, 1, -1)
    return slika, tijelo > 0


def test_mapa_boje_grinja_pozitivna_polen_negativan():
    slika, tijelo = _pcela(polen=True)
    m = nk.mapa_boje(nk.u_lab(slika), tijelo)
    assert m[190, 75] > 10 and m[100, 75] < 0 and m[0, 0] == 0


def test_zamuti_po_tijelu_ne_curi_van():
    tijelo = np.zeros((50, 50), bool)
    tijelo[10:40, 10:40] = True
    z = nk.zamuti_po_tijelu(np.where(tijelo, 5.0, 0.0), tijelo, 3)
    assert np.allclose(z[tijelo], 5.0) and (z[~tijelo] == 0).all()


def test_kandidati_mapa_nadje_grinju_ne_polen():
    slika, tijelo = _pcela(polen=True)
    regije, osb = nk.kandidati(slika, tijelo, "mapa", {"sigma": 3, "prag_mape": 8})
    assert len(regije) == 1 and regije[0][190, 75] and not regije[0][100, 75]
    assert osb[0]["boja"] > 8 and 12 < osb[0]["precnik"] < 30


def test_kandidati_spajanje_spoji_komadice():
    oblik = (100, 100)
    a, b = np.zeros(oblik, bool), np.zeros(oblik, bool)
    a[50:53, 40:43] = True
    b[50:53, 46:49] = True
    assert len(nk.kandidati_spajanje([a, b], oblik, 0)) == 2
    assert len(nk.kandidati_spajanje([a, b], oblik, 4)) == 1
    with pytest.raises(ValueError):
        nk.kandidati(np.zeros((10, 10, 3), np.uint8), np.ones((10, 10), bool), "spajanje", {"r": 3})


def test_granice_i_odluka():
    g = pd.DataFrame({"precnik": [15, 20], "boja": [8, 12], "kontrast_L": [-5, 1]})
    p = nk.granice_iz_grinja(g)
    assert (p.min_precnik, p.max_precnik, p.min_boja, p.max_kontrast) == (15, 20, 8, 1)
    sire = nk.granice_iz_grinja(g, 0.1)
    assert sire.min_precnik == 14.5 and sire.max_kontrast == pytest.approx(1.6)
    t = pd.DataFrame({"pcela": [1, 1, 2, 3], "precnik": [5, 18, 18, 18], "boja": [20, 9, 2, 9],
                      "kontrast_L": [0, 0, 0, 5]})
    odl = nk.odluka_pcele(t, p)
    assert odl.to_dict() == {1: True, 2: False, 3: False}
    assert set(nk.pravila_u_red(p)) == {"min_precnik", "max_precnik", "min_boja", "max_kontrast"}


def test_postavke_i_procijeni():
    p = nk.ucitaj_postavke()
    assert p["nacin"] == "mapa" and set(p["pravila"]) == {"min_precnik", "max_precnik", "min_boja", "max_kontrast"}
    slika, tijelo = _pcela(polen=True)
    r = nk.procijeni(slika, tijelo, p)
    assert r["varoa"] and r["kandidati"][0]["prolazi"]
    x, y, w, h = r["kandidati"][0]["okvir"]
    assert x <= 75 <= x + w and y <= 190 <= y + h
    bez, tij = _pcela(grinja=False, polen=True)
    assert not nk.procijeni(bez, tij, p)["varoa"]
    with pytest.raises(ValueError):
        nk.procijeni(slika, tijelo, {**p, "nacin": "spajanje"})


def test_odluka_kosnica_i_stara_uloga():
    from varoa.fuzija import NEMA, PROVJERI, VAROA
    assert nk.odluka_kosnica(0.9, 0.72) == PROVJERI
    assert nk.odluka_kosnica(0.5, 0.72) == NEMA
    assert nk.odluka_cnn_nova(0.9, 0.72, True) == VAROA
    assert nk.odluka_cnn_nova(0.9, 0.72, False) == PROVJERI
    assert nk.odluka_cnn_nova(0.5, 0.72, True) == NEMA
    assert nk.ucitaj_postavke()["odluka_sistema"] == "cnn_provjera"


@pytest.mark.parametrize("korak", nk.PREDOBRADE)
def test_predobradi_cuva_oblik_i_tip(korak):
    slika, tijelo = _pcela()
    out = nk.predobradi(slika, tijelo, [korak], 1.0)
    assert out.shape == slika.shape and out.dtype == np.uint8
    assert not np.shares_memory(out, slika)


def test_predobradi_flatfield_ujednaci_svjetlinu():
    slika, tijelo = _pcela(grinja=False)
    tamnije = slika.copy()
    tamnije[:150][tijelo[:150]] = (tamnije[:150][tijelo[:150]] * 0.6).astype(np.uint8)   # gornja polovina u sjeni
    L = lambda s: nk.u_lab(s)[..., 0]                                                     # noqa: E731
    prije = abs(L(tamnije)[100, 75] - L(tamnije)[200, 75])
    out = nk.predobradi(tamnije, tijelo, ["flatfield"], 1.0)
    assert abs(L(out)[100, 75] - L(out)[200, 75]) < prije / 2


def test_predobradi_nepoznata_i_rezolucija():
    with pytest.raises(ValueError):
        nk.predobradi(*_pcela(), ["nesto"])
    p = nk.postavke_prevoda_za(420, {"duzina_tijela": 210, "sirina": 150, "visina": 300, "x": 1})
    assert (p["duzina_tijela"], p["sirina"], p["visina"], p["x"]) == (420, 300, 600, 1)


def test_osobine_oblika_krug_naspram_trake():
    slika, tijelo = _pcela()
    lab = nk.u_lab(slika)
    krug = np.zeros(tijelo.shape, np.uint8)
    cv2.circle(krug, (75, 190), 9, 1, -1)
    traka = np.zeros(tijelo.shape, np.uint8)
    traka[140:144, 45:105] = 1
    k, t = nk.osobine_oblika(lab, krug > 0, tijelo), nk.osobine_oblika(lab, traka > 0, tijelo)
    assert k["odnos_osa"] < 1.2 < t["odnos_osa"]
    assert k["okruglost"] > 0.8 > t["okruglost"]
    assert k["solidnost"] > 0.9 and k["ostrina_ruba"] > 1.0
    sjajna = slika.copy()
    cv2.circle(sjajna, (75, 188), 2, (255, 255, 255), -1)
    assert nk.osobine_oblika(nk.u_lab(sjajna), krug > 0, tijelo)["sjaj"] > k["sjaj"] + 10
    assert np.isnan(nk.osobine_oblika(lab, np.zeros_like(krug, bool), tijelo)["sjaj"])


def test_procijeni_sa_oblikom():
    p = nk.ucitaj_postavke()
    slika, tijelo = _pcela()
    assert nk.procijeni(slika, tijelo, {**p, "oblik": {"max_odnos_osa": 3.0}})["varoa"]
    r = nk.procijeni(slika, tijelo, {**p, "oblik": {"min_sjaj": 1000}})
    assert not r["varoa"] and "sjaj" in r["kandidati"][0]
