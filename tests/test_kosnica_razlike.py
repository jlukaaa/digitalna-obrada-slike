"""Testovi mjera pčele za poređenje košnice i BeeAlarmed (#99)."""

import math

import numpy as np
import pytest

from varoa.kosnica.razlike import (
    bijela_tacka, elipsa_iz_klikova, elipsa_iz_maske, gray_world, izrez, maska_elipse, mjere_pcele, razlika_boje,
)


def _klikovi(cx, cy, duzina, sirina, ugao, glava_gore=True):
    a = math.radians(ugao)
    d = np.array([-math.sin(a), math.cos(a)])                 # smjer duže ose (od glave prema zatku)
    if not glava_gore:
        d = -d
    c = np.array([cx, cy], float)
    n = np.array([-d[1], d[0]])
    return c - d * duzina / 2, c + d * duzina / 2, c - n * sirina / 2, c + n * sirina / 2


@pytest.mark.parametrize("ugao", [0, 30, 90, 135, 170])
def test_elipsa_iz_klikova_i_maske_se_slazu(ugao):
    e = elipsa_iz_klikova(*_klikovi(300, 300, 200, 80, ugao))
    assert e["duzina"] == pytest.approx(200) and e["sirina"] == pytest.approx(80)
    assert e["ugao"] == pytest.approx(ugao, abs=1e-6)
    f = elipsa_iz_maske(maska_elipse((600, 600), e))
    assert f["duzina"] == pytest.approx(200, abs=2) and f["sirina"] == pytest.approx(80, abs=2)
    assert min(abs(f["ugao"] - ugao), 180 - abs(f["ugao"] - ugao)) < 1


def test_smjer_glave():
    assert elipsa_iz_klikova(*_klikovi(100, 100, 60, 20, 0))["smjer"] == pytest.approx(0)
    assert elipsa_iz_klikova(*_klikovi(100, 100, 60, 20, 0, glava_gore=False))["smjer"] == pytest.approx(180)
    with pytest.raises(ValueError):
        elipsa_iz_klikova((1, 1), (1, 1), (0, 0), (2, 2))


def test_maska_bez_mrlje():
    assert elipsa_iz_maske(np.zeros((50, 50), np.uint8)) is None


def _pcela(skala=1.0):
    # drvena pozadina (smeđa), tamno tijelo sa svjetlijim prugama, uspravno
    s = np.full((int(400 * skala), int(300 * skala), 3), (170, 130, 90), np.uint8)
    e = {"cx": 150 * skala, "cy": 200 * skala, "duzina": 200 * skala, "sirina": 80 * skala, "ugao": 0.0}
    s[maska_elipse(s.shape, e)] = (60, 45, 30)
    for k in range(-3, 4):
        y = int((200 + 25 * k) * skala)
        s[y:y + max(1, int(6 * skala)), :][maska_elipse(s.shape, e)[y:y + max(1, int(6 * skala)), :]] = (200, 150, 60)
    return s, e


def test_mjere_pcele():
    s, e = _pcela()
    m = mjere_pcele(s, e)
    assert m["duzina_px"] == 200 and m["sirina_px"] == 80 and m["odnos_osa"] == pytest.approx(2.5)
    assert m["udio_slike"] == pytest.approx(math.pi * 200 * 80 / 4 / (400 * 300))
    assert (m["pozadina_r"], m["pozadina_g"], m["pozadina_b"]) == pytest.approx((170, 130, 90))
    assert m["pozadina_raspon"] == pytest.approx(0)
    assert m["pozadina_rg"] == pytest.approx(170 / 130) and m["tijelo_v"] < m["pozadina_v"]
    assert m["ostrina"] > 0


def test_ostrina_ne_zavisi_mnogo_od_velicine():
    # ista pčela na dvije veličine: oštrina se mjeri poslije skaliranja na istu dužinu tijela
    a = mjere_pcele(*_pcela(1.0))["ostrina"]
    b = mjere_pcele(*_pcela(2.0))["ostrina"]
    assert b == pytest.approx(a, rel=0.35)


def test_balans_boje():
    s = np.zeros((10, 10, 3), np.uint8)
    s[...] = (200, 100, 50)
    g = gray_world(s).reshape(-1, 3).mean(axis=0)
    assert g[0] == pytest.approx(g[1], abs=1) and g[1] == pytest.approx(g[2], abs=1)
    s[0, 0] = (250, 200, 100)
    b = bijela_tacka(s, procenat=1)
    assert tuple(b[0, 0]) == (255, 255, 255)


def test_razlika_boje():
    rng = np.random.default_rng(0)
    a = np.clip(rng.normal((200, 120, 40), 8, (2000, 3)), 0, 255).astype(np.uint8)
    b = np.clip(rng.normal((200, 120, 40), 8, (2000, 3)), 0, 255).astype(np.uint8)
    c = np.clip(rng.normal((40, 60, 200), 8, (2000, 3)), 0, 255).astype(np.uint8)
    assert razlika_boje(a, b) < 0.2 < 0.9 < razlika_boje(a, c)


def test_izrez_oko_pcele():
    s = np.zeros((1000, 1000, 3), np.uint8)
    e = {"cx": 500.0, "cy": 400.0, "duzina": 100.0, "sirina": 40.0, "ugao": 0.0}
    rez, e2 = izrez(s, e, rub=1.0)
    assert rez.shape[:2] == (300, 300) and (e2["cx"], e2["cy"]) == (150, 150)
    rez, e2 = izrez(s, dict(e, cx=20.0), rub=1.0)            # uz rub slike: izrez se odsiječe
    assert rez.shape[1] == 170 and e2["cx"] == 20.0
