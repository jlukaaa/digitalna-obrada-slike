"""Testovi skora mrlje (#92, korak 4)."""

import cv2
import numpy as np
import pytest

from varoa.klasicno.histogram_boje import napravi_model, u_prostor
from varoa.klasicno.skor_mrlje import (
    OSOBINE, koraci_skora, nauci_skor, osobine_mrlja, skor, skor_slike, skor_slike_iz_mrlja, snimi_model, u_matricu,
    ucitaj_model,
)


def _krug_i_traka():
    maska = np.zeros((120, 160), np.uint8)
    cv2.circle(maska, (40, 60), 10, 255, -1)
    cv2.rectangle(maska, (90, 55), (150, 60), 255, -1)
    omjer = np.full(maska.shape, -1.0, np.float32)
    omjer[maska > 0] = 0.5
    cv2.circle(omjer, (40, 60), 10, 1.5, -1)
    return maska, omjer


def test_osobine_kruga_i_trake():
    maska, omjer = _krug_i_traka()
    m = osobine_mrlja(maska, omjer)
    assert len(m) == 2
    krug, traka = sorted(m, key=lambda d: d["odnos_osa"])
    assert set(OSOBINE) <= set(krug)
    assert krug["odnos_osa"] < 1.2 and traka["odnos_osa"] > 5
    assert krug["okruglost"] > 0.8 and traka["okruglost"] < 0.4
    assert krug["konveksnost"] > 0.95
    assert 9 <= krug["debljina"] <= 11 and traka["debljina"] < 4
    assert krug["omjer_srednji"] == pytest.approx(1.5)
    assert krug["kontrast"] == pytest.approx(2.5)                # 1,5 − (−1) u prstenu
    assert krug["pikseli"].sum() == krug["povrsina"]
    assert u_matricu(m).shape == (2, len(OSOBINE))


def test_konveksnost_niza_za_mrlju_sa_krakom():
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (40, 50), 12, 255, -1)
    cv2.rectangle(m, (50, 48), (95, 52), 255, -1)                 # krak u "tijelo"
    o = np.zeros(m.shape, np.float32)
    assert osobine_mrlja(m, o)[0]["konveksnost"] < 0.8


def test_bez_mrlja():
    m = np.zeros((20, 20), np.uint8)
    assert osobine_mrlja(m, np.zeros((20, 20), np.float32)) == []
    model = {"srednja": [0] * len(OSOBINE), "std": [1] * len(OSOBINE), "tezine": [0] * len(OSOBINE), "presjek": 0}
    assert skor_slike_iz_mrlja([], model) == 0.0


def test_nauci_skor_razdvaja_klase():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(1, 0.3, (50, len(OSOBINE))), rng.normal(-1, 0.3, (200, len(OSOBINE)))])
    y = np.array([1] * 50 + [0] * 200)
    model = nauci_skor(x, y)
    s = skor(x, model)
    assert s[:50].min() > 0.5 and s[50:].max() < 0.5
    with pytest.raises(ValueError):
        nauci_skor(x, np.zeros(len(x)))


def test_snimi_ucitaj_i_skor_slike(tmp_path):
    from varoa.klasicno.predobrada import normalizuj
    from varoa.klasicno.tijelo import maska_tijela

    postavke = {"normalizacija": {"referenca_pozadine": [136, 220, 184], "sirina_ruba": 5, "min_faktor": 0.7,
                                  "max_faktor": 1.4, "clahe_clip": 2.0, "clahe_mreza": 8, "filter": "bilateral",
                                  "filter_velicina": 5},
                "maska_tijela": {"otvaranje": 3, "zatvaranje": 15, "uklanjanje_nogu": 21, "min_udio_dijela": 0.2},
                "odsjaj": {"ukljuceno": False}}

    def u_rgb(h, s_, v):
        return tuple(int(k) for k in cv2.cvtColor(np.uint8([[[h, s_, v]]]), cv2.COLOR_HSV2RGB)[0, 0])

    slika = np.full((300, 150, 3), (136, 220, 184), np.uint8)
    cv2.ellipse(slika, (75, 150), (40, 110), 0, 0, 360, u_rgb(20, 120, 150), -1)
    bez_grinje = slika.copy()
    cv2.circle(slika, (75, 150), 12, u_rgb(170, 130, 150), -1)

    # model boje iz normalizovane slike: krug = grinja, ostatak tijela = tijelo
    norm = normalizuj(slika, postavke["normalizacija"])
    tijelo = maska_tijela(norm, postavke["normalizacija"]["referenca_pozadine"], **postavke["maska_tijela"]) > 0
    krug = np.zeros(tijelo.shape, np.uint8)
    cv2.circle(krug, (75, 150), 12, 1, -1)
    lab = u_prostor(norm, "lab")
    boja = napravi_model(lab[(krug > 0) & tijelo], lab[(krug == 0) & tijelo], "lab", nivoa=16)

    tezine = [0.0] * len(OSOBINE)
    tezine[OSOBINE.index("omjer_srednji")] = 3.0
    model_skora = {"osobine": list(OSOBINE), "srednja": [0.0] * len(OSOBINE), "std": [1.0] * len(OSOBINE),
                   "tezine": tezine, "presjek": -1.0}
    fajl = tmp_path / "model.json"
    snimi_model(fajl, boja, {"prag_omjera": 0.5, "otvaranje": 3, "zatvaranje": 3}, model_skora, 0.5, "proba")
    model = ucitaj_model(fajl)
    assert model["boja"]["log_omjer"].shape == (16 ** 3,) and model["prag_slike"] == 0.5

    assert skor_slike(bez_grinje, postavke, model) == 0.0             # nema mrlja boje grinje
    assert skor_slike(slika, postavke, model) > 0.9

    # ista slika, maska iz pravougaonog opsega (kutija) oko boje grinje
    snimi_model(fajl, boja, {"kutija": {"h": (160, 179), "s": (100, 160), "v": (100, 200)}, "otvaranje": 3,
                             "zatvaranje": 3}, model_skora, 0.5)
    kutija = ucitaj_model(fajl)
    assert kutija["maska"]["kutija"]["h"] == [160, 179]
    assert skor_slike(bez_grinje, postavke, kutija) == 0.0
    assert skor_slike(slika, postavke, kutija) > 0.9

    k = koraci_skora(slika, postavke, kutija)
    assert k["skor"] == skor_slike(slika, postavke, kutija) == max(m["skor"] for m in k["mrlje"])
    assert k["maska"].shape == k["omjer"].shape == k["tijelo"].shape == slika.shape[:2]
