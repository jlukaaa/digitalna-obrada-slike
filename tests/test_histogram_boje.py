"""Testovi modela boje iz omjera histograma (#92, korak 2)."""

import cv2
import numpy as np
import pytest

from varoa.klasicno.histogram_boje import (
    maska_iz_omjera, model_iz_brojeva, napravi_model, omjer_slike, polja, u_prostor,
)


def _rgb(h, s, v):
    return tuple(int(k) for k in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2RGB)[0, 0])


GRINJA = _rgb(170, 130, 150)          # svijetla, zasićena crveno-ljubičasta
TIJELO_ISTI_H = _rgb(165, 70, 80)     # tamna, blijeda, ista nijansa (sadašnja kutija bi je uzela)
TIJELO_ZUTO = _rgb(20, 120, 150)


def _pikseli(boja, n=500, sum_=6, seed=0):
    rng = np.random.default_rng(seed)
    p = np.clip(np.array(boja)[None, :] + rng.integers(-sum_, sum_ + 1, (n, 3)), 0, 255).astype(np.uint8)
    return p.reshape(-1, 1, 3)


@pytest.mark.parametrize("prostor", ["hsv", "lab"])
def test_model_razlikuje_grinju_od_tijela_iste_nijanse(prostor):
    g = u_prostor(_pikseli(GRINJA), prostor).reshape(-1, 3)
    t = u_prostor(np.concatenate([_pikseli(TIJELO_ISTI_H, seed=1), _pikseli(TIJELO_ZUTO, seed=2)]),
                  prostor).reshape(-1, 3)
    model = napravi_model(g, t, prostor, nivoa=16)
    slika = np.zeros((10, 30, 3), np.uint8)
    slika[:, :10], slika[:, 10:20], slika[:, 20:] = GRINJA, TIJELO_ISTI_H, TIJELO_ZUTO
    o = omjer_slike(slika, model)
    assert o[5, 5] > 1 and o[5, 15] < 0 and o[5, 25] < 0


def test_polja_u_opsegu():
    p = np.array([[0, 0, 0], [179, 255, 255]], np.uint8)
    k = polja(p, "hsv", 16)
    assert k[0] == 0 and k[1] == 16 ** 3 - 1
    k = polja(np.array([[255, 255, 255]], np.uint8), "lab", 16)
    assert k[0] == 16 ** 3 - 1


def test_izgladjivanje_nema_beskonacnosti():
    g = np.array([[10, 10, 10]] * 5, np.uint8)
    t = np.array([[200, 200, 200]] * 5, np.uint8)
    m = napravi_model(g, t, "lab", nivoa=8)
    assert np.isfinite(m["log_omjer"]).all() and m["log_omjer"].shape == (512,)


def test_prazni_pikseli_greska():
    with pytest.raises(ValueError):
        napravi_model(np.zeros((0, 3), np.uint8), np.zeros((5, 3), np.uint8), "hsv")
    with pytest.raises(ValueError):
        u_prostor(np.zeros((2, 2, 3), np.uint8), "rgb")


def test_maska_iz_omjera_prag_rupe_i_tijelo():
    o = np.full((60, 60), -1.0, np.float32)
    yy, xx = np.mgrid[:60, :60]
    r = np.hypot(yy - 30, xx - 30)
    o[r <= 12] = 1.0
    o[r <= 4] = -0.5                                        # sredina ispod praga
    tijelo = np.full((60, 60), 255, np.uint8)
    tijelo[:, 40:] = 0
    m = maska_iz_omjera(o, 0.5, tijelo, otvaranje=0, zatvaranje=0)
    assert m[30, 20] == 255 and m[30, 30] == 0 and m[5, 5] == 0
    assert maska_iz_omjera(o, 0.5, tijelo, otvaranje=0, zatvaranje=0, popuni_rupe=True)[30, 30] == 255
    assert maska_iz_omjera(o, -2, tijelo, otvaranje=0, zatvaranje=0)[30, 50] == 0     # van tijela


def test_model_iz_brojeva_isti_kao_iz_piksela():
    g = u_prostor(_pikseli(GRINJA), "hsv").reshape(-1, 3)
    t = u_prostor(_pikseli(TIJELO_ZUTO, seed=2), "hsv").reshape(-1, 3)
    a = napravi_model(g, t, "hsv", 8)
    b = model_iz_brojeva(np.bincount(polja(g, "hsv", 8), minlength=512), np.bincount(polja(t, "hsv", 8), minlength=512),
                         "hsv", 8)
    assert np.allclose(a["log_omjer"], b["log_omjer"])
    with pytest.raises(ValueError):
        model_iz_brojeva(np.zeros(10), np.zeros(10), "hsv", 8)


def test_rupe_ne_popune_cijelo_tijelo_kad_maska_okruzuje_tijelo():
    # pozadina oko tijela ima visok omjer (nije bila ni u jednom histogramu): bez presjeka prije
    # popunjavanja, "rupa" bi bila cijelo tijelo
    o = np.full((80, 80), 1.0, np.float32)
    tijelo = np.zeros((80, 80), np.uint8)
    cv2.circle(tijelo, (40, 40), 25, 255, -1)
    o[tijelo > 0] = -1.0
    o[35:45, 35:45] = 1.0                                 # mala "grinja" na tijelu
    m = maska_iz_omjera(o, 0.5, tijelo, otvaranje=0, zatvaranje=0, popuni_rupe=True)
    assert m[40, 40] == 255 and m[40, 25] == 0
